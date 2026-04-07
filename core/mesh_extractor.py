"""
UnityPy mesh data extraction via typetree.

Reads Mesh objects (ClassID 43) from Unity Asset Bundles by parsing
the raw binary m_VertexData and m_IndexBuffer from the typetree dict.

This approach is required because UnityPy's high-level mesh.m_Vertices
often returns empty arrays for ZEPETO asset bundles — the data must be
extracted directly from the interleaved vertex buffer using channel layout info.
"""

import logging
import struct
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)

# Unity vertex format → byte size per component
FORMAT_BYTE_SIZE = {
    0: 4,   # Float32
    1: 2,   # Float16
    2: 1,   # UNorm8
    3: 1,   # SNorm8
    4: 2,   # UNorm16
    5: 2,   # SNorm16
    6: 1,   # UInt8
    7: 1,   # SInt8
    8: 2,   # UInt16
    9: 2,   # SInt16
    10: 4,  # UInt32
    11: 4,  # SInt32
}


def extract_mesh_data(obj) -> Optional[dict]:
    """
    Extract mesh geometry from a UnityPy object using typetree.

    Args:
        obj: A UnityPy ObjectReader with type.name == "Mesh".

    Returns:
        Dict with keys:
            - vertices: (N, 3) float32 — vertex positions
            - normals: (N, 3) float32 or None
            - uv0: (N, 2) float32 or None
            - faces: (M, 3) int32 — triangle face indices
            - mesh_name: str
            - vertex_count: int
            - triangle_count: int
        Returns None if mesh has no geometry or is compressed.
    """
    try:
        tree = obj.read_typetree()
    except Exception as e:
        logger.warning(f"Failed to read typetree: {e}")
        return None

    mesh_name = tree.get("m_Name", "unknown")

    # Skip compressed meshes
    compression = tree.get("m_MeshCompression", 0)
    if compression > 0:
        logger.info(
            f"Skipping compressed mesh '{mesh_name}' "
            f"(m_MeshCompression={compression})"
        )
        return None

    # Get vertex data
    vertex_data = tree.get("m_VertexData")
    if not vertex_data:
        logger.debug(f"Mesh '{mesh_name}' has no m_VertexData")
        return None

    vert_count = vertex_data.get("m_VertexCount", 0)
    if vert_count == 0:
        logger.debug(f"Mesh '{mesh_name}' has 0 vertices")
        return None

    channels = vertex_data.get("m_Channels", [])
    data_bytes = vertex_data.get("m_DataSize", b"")

    if not channels or not data_bytes:
        logger.debug(f"Mesh '{mesh_name}' has no channels or data")
        return None

    # Ensure data_bytes is bytes
    if isinstance(data_bytes, list):
        data_bytes = bytes(data_bytes)

    # Calculate stride and stream offsets
    stream_strides = _calc_stream_strides(channels)
    stream_offsets = _calc_stream_offsets(stream_strides, vert_count)

    # Extract positions (channel 0, always stream 0)
    vertices = _extract_channel_data(
        data_bytes, channels, 0, vert_count, stream_strides, stream_offsets
    )
    if vertices is None:
        logger.debug(f"Mesh '{mesh_name}' failed to extract positions")
        return None

    # Extract normals (channel 1)
    normals = _extract_channel_data(
        data_bytes, channels, 1, vert_count, stream_strides, stream_offsets
    )

    # Extract UV0 (channel 4 in standard Unity layout)
    uv0 = _extract_channel_data(
        data_bytes, channels, 4, vert_count, stream_strides, stream_offsets
    )

    # Extract indices
    faces = _extract_indices(tree, vert_count)
    if faces is None or faces.shape[0] == 0:
        logger.debug(f"Mesh '{mesh_name}' has no triangles")
        return None

    triangle_count = faces.shape[0]
    logger.info(
        f"Mesh '{mesh_name}': {vert_count} vertices, "
        f"{triangle_count} triangles"
    )

    return {
        "vertices": vertices,
        "normals": normals,
        "uv0": uv0,
        "faces": faces,
        "mesh_name": mesh_name,
        "vertex_count": vert_count,
        "triangle_count": triangle_count,
    }


def _calc_stream_strides(channels: list) -> dict[int, int]:
    """Calculate byte stride for each vertex stream from channel layout."""
    strides: dict[int, int] = {}
    for ch in channels:
        stream = ch.get("stream", 0)
        dim = ch.get("dimension", 0)
        if dim == 0:
            continue
        fmt = ch.get("format", 0)
        offset = ch.get("offset", 0)
        byte_size = FORMAT_BYTE_SIZE.get(fmt, 4)
        end = offset + dim * byte_size
        strides[stream] = max(strides.get(stream, 0), end)

    # Align each stride to 4 bytes
    for s in strides:
        strides[s] = (strides[s] + 3) & ~3

    return strides


def _calc_stream_offsets(
    stream_strides: dict[int, int], vert_count: int
) -> dict[int, int]:
    """Calculate byte offset of each stream within the concatenated data buffer."""
    offsets: dict[int, int] = {}
    current = 0
    for s in sorted(stream_strides.keys()):
        offsets[s] = current
        current += vert_count * stream_strides[s]
    return offsets


def _extract_channel_data(
    data_bytes: bytes,
    channels: list,
    ch_index: int,
    vert_count: int,
    stream_strides: dict[int, int],
    stream_offsets: dict[int, int],
) -> Optional[np.ndarray]:
    """
    Extract a single channel's data from the interleaved vertex buffer.

    Returns (vert_count, dimension) float32 array, or None if channel
    doesn't exist or has 0 dimensions.
    """
    if ch_index >= len(channels):
        return None

    ch = channels[ch_index]
    dim = ch.get("dimension", 0)
    if dim == 0:
        return None

    stream = ch.get("stream", 0)
    offset = ch.get("offset", 0)
    fmt = ch.get("format", 0)

    if stream not in stream_strides or stream not in stream_offsets:
        return None

    stride = stream_strides[stream]
    base_offset = stream_offsets[stream]
    byte_size = FORMAT_BYTE_SIZE.get(fmt, 4)

    # Select struct format character
    if fmt == 0:
        fmt_char = "f"  # float32
    elif fmt == 1:
        fmt_char = "e"  # float16
    else:
        # For non-float formats, read as bytes and convert
        fmt_char = None

    result = np.zeros((vert_count, dim), dtype=np.float32)

    if fmt_char:
        pack_fmt = f"<{dim}{fmt_char}"
        pack_size = struct.calcsize(pack_fmt)

        for i in range(vert_count):
            pos = base_offset + i * stride + offset
            if pos + pack_size > len(data_bytes):
                break
            values = struct.unpack_from(pack_fmt, data_bytes, pos)
            result[i] = values
    else:
        # Handle integer formats — normalize to [0,1] or [-1,1]
        for i in range(vert_count):
            pos = base_offset + i * stride + offset
            for d in range(dim):
                p = pos + d * byte_size
                if p + byte_size > len(data_bytes):
                    break
                if fmt in (2, 6):  # UNorm8, UInt8
                    result[i, d] = data_bytes[p] / 255.0
                elif fmt in (3, 7):  # SNorm8, SInt8
                    val = data_bytes[p]
                    if val > 127:
                        val -= 256
                    result[i, d] = val / 127.0
                elif fmt == 10:  # UInt32
                    val = struct.unpack_from("<I", data_bytes, p)[0]
                    result[i, d] = float(val)
                elif fmt == 11:  # SInt32
                    val = struct.unpack_from("<i", data_bytes, p)[0]
                    result[i, d] = float(val)

    return result


def _extract_indices(tree: dict, vert_count: int) -> Optional[np.ndarray]:
    """
    Extract triangle face indices from typetree.

    m_IndexBuffer in typetree is raw bytes stored as a list of int (0-255).
    Must be converted to bytes, then parsed as uint16 or uint32.
    """
    idx_raw = tree.get("m_IndexBuffer", [])
    if not idx_raw:
        return None

    # Convert to bytes
    if isinstance(idx_raw, list):
        idx_bytes = bytes(idx_raw)
    elif isinstance(idx_raw, (bytes, bytearray)):
        idx_bytes = bytes(idx_raw)
    else:
        return None

    if len(idx_bytes) == 0:
        return None

    # Determine index format
    idx_format = tree.get("m_IndexFormat", 0)
    if idx_format == 0:
        indices = np.frombuffer(idx_bytes, dtype=np.uint16).astype(np.int32)
    else:
        indices = np.frombuffer(idx_bytes, dtype=np.uint32).astype(np.int32)

    # Use submesh info to get the actual number of indices
    submeshes = tree.get("m_SubMeshes", [])
    if submeshes:
        total_idx = sum(sm.get("indexCount", 0) for sm in submeshes)
        if 0 < total_idx <= len(indices):
            indices = indices[:total_idx]

    # Validate
    if len(indices) < 3:
        return None

    # Trim to multiple of 3
    trim = len(indices) - len(indices) % 3
    indices = indices[:trim]

    # Validate index range
    max_idx = indices.max()
    if max_idx >= vert_count:
        logger.warning(
            f"Index {max_idx} >= vertex count {vert_count}, clamping"
        )
        indices = np.clip(indices, 0, vert_count - 1)

    return indices.reshape(-1, 3)
