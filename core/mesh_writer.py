"""
Binary mesh reconstruction for UnityPy save_typetree().

Rebuilds m_VertexData and m_IndexBuffer from decimated numpy arrays,
preserving the original channel layout so that GUID/PathID references
remain intact.

Uses numpy bulk operations instead of per-vertex Python loops for speed.
"""

import logging
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)

FORMAT_BYTE_SIZE = {
    0: 4, 1: 2, 2: 1, 3: 1, 4: 2, 5: 2,
    6: 1, 7: 1, 8: 2, 9: 2, 10: 4, 11: 4,
}

# numpy dtype for each Unity vertex format
FORMAT_NUMPY_DTYPE = {
    0: np.float32,   # Float32
    1: np.float16,   # Float16
    2: np.uint8,     # UNorm8
    3: np.int8,      # SNorm8
    10: np.uint32,   # UInt32
    11: np.int32,    # SInt32
}

CHANNEL_POSITION = 0
CHANNEL_NORMAL = 1
CHANNEL_TANGENT = 2
CHANNEL_COLOR = 3
CHANNEL_UV0 = 4


def rebuild_mesh_typetree(
    mesh_dict: dict,
    new_vertices: np.ndarray,
    new_faces: np.ndarray,
    new_normals: Optional[np.ndarray] = None,
    new_uvs: Optional[np.ndarray] = None,
) -> dict:
    """
    Rebuild binary m_VertexData and m_IndexBuffer from decimated arrays.
    Uses numpy bulk operations for speed.
    """
    new_vertex_count = len(new_vertices)
    new_face_count = len(new_faces)

    vertex_data = mesh_dict.get("m_VertexData", {})
    channels = vertex_data.get("m_Channels", [])

    if not channels:
        logger.warning("No m_Channels found — cannot rebuild")
        return mesh_dict

    # ── Build vertex buffer per stream using numpy ───────────────────────────

    stream_strides = _calc_stream_strides(channels)
    stream_buffers = {}

    for stream_id in sorted(stream_strides.keys()):
        stride = stream_strides[stream_id]
        # Allocate buffer as numpy uint8 array for fast slicing
        buf = np.zeros(stride * new_vertex_count, dtype=np.uint8)

        for ch_idx, ch in enumerate(channels):
            if ch.get("stream", 0) != stream_id:
                continue
            ch_dim = ch.get("dimension", 0)
            if ch_dim == 0:
                continue

            data = _get_channel_data(
                ch_idx, ch_dim, new_vertex_count,
                new_vertices, new_normals, new_uvs,
            )

            _pack_channel_numpy(
                buf, data, stride,
                ch.get("offset", 0), ch.get("format", 0),
                ch_dim, new_vertex_count,
            )

        stream_buffers[stream_id] = buf.tobytes()

    # Concatenate streams
    all_data = b"".join(stream_buffers[s] for s in sorted(stream_buffers.keys()))

    vertex_data["m_VertexCount"] = new_vertex_count
    vertex_data["m_DataSize"] = all_data
    mesh_dict["m_VertexData"] = vertex_data

    # ── Rebuild index buffer ─────────────────────────────────────────────────

    use_16bit = new_vertex_count <= 65535
    idx_dtype = np.uint16 if use_16bit else np.uint32

    flat_indices = new_faces.flatten().astype(idx_dtype)
    index_bytes = flat_indices.tobytes()

    # Align to 4 bytes
    pad = (4 - len(index_bytes) % 4) % 4
    if pad:
        index_bytes += b"\x00" * pad

    # Typetree stores m_IndexBuffer as list of byte values
    mesh_dict["m_IndexBuffer"] = list(index_bytes)

    if "m_IndexFormat" in mesh_dict:
        mesh_dict["m_IndexFormat"] = 0 if use_16bit else 1
    if "m_Use16BitIndices" in mesh_dict:
        mesh_dict["m_Use16BitIndices"] = 1 if use_16bit else 0

    # ── Update submeshes ─────────────────────────────────────────────────────

    aabb = _compute_aabb(new_vertices)

    if "m_SubMeshes" in mesh_dict and mesh_dict["m_SubMeshes"]:
        first_sub = mesh_dict["m_SubMeshes"][0]
        first_sub["firstByte"] = 0
        first_sub["indexCount"] = new_face_count * 3
        first_sub["topology"] = 0
        first_sub["baseVertex"] = 0
        first_sub["firstVertex"] = 0
        first_sub["vertexCount"] = new_vertex_count
        if "localAABB" in first_sub:
            first_sub["localAABB"] = aabb
        mesh_dict["m_SubMeshes"] = [first_sub]

    if "m_LocalAABB" in mesh_dict:
        mesh_dict["m_LocalAABB"] = aabb

    # ── Clear invalidated data ───────────────────────────────────────────────

    if "m_Skin" in mesh_dict:
        mesh_dict["m_Skin"] = []
    if "m_Shapes" in mesh_dict:
        shapes = mesh_dict["m_Shapes"]
        if isinstance(shapes, dict):
            for key in ("vertices", "shapes", "channels", "fullWeights"):
                if key in shapes:
                    shapes[key] = []
    if "m_BindPose" in mesh_dict:
        mesh_dict["m_BindPose"] = []
    if "m_BoneNameHashes" in mesh_dict:
        mesh_dict["m_BoneNameHashes"] = []
    if "m_RootBoneNameHash" in mesh_dict:
        mesh_dict["m_RootBoneNameHash"] = 0

    logger.info(
        f"Mesh rebuilt: {new_vertex_count} verts, "
        f"{new_face_count} tris, "
        f"{'16-bit' if use_16bit else '32-bit'} idx"
    )

    return mesh_dict


def _calc_stream_strides(channels: list) -> dict[int, int]:
    """Calculate byte stride for each stream, aligned to 4 bytes."""
    strides: dict[int, int] = {}
    for ch in channels:
        stream = ch.get("stream", 0)
        dim = ch.get("dimension", 0)
        if dim == 0:
            continue
        fmt = ch.get("format", 0)
        offset = ch.get("offset", 0)
        end = offset + dim * FORMAT_BYTE_SIZE.get(fmt, 4)
        strides[stream] = max(strides.get(stream, 0), end)
    for s in strides:
        strides[s] = (strides[s] + 3) & ~3
    return strides


def _get_channel_data(
    ch_idx: int,
    ch_dim: int,
    vertex_count: int,
    vertices: np.ndarray,
    normals: Optional[np.ndarray],
    uvs: Optional[np.ndarray],
) -> np.ndarray:
    """Get data source for a channel. Returns (vertex_count, ch_dim) float32."""
    if ch_idx == CHANNEL_POSITION:
        data = vertices
    elif ch_idx == CHANNEL_NORMAL:
        data = normals if normals is not None else np.zeros(
            (vertex_count, 3), dtype=np.float32
        )
    elif ch_idx == CHANNEL_TANGENT:
        data = np.zeros((vertex_count, ch_dim), dtype=np.float32)
        if ch_dim >= 4:
            data[:, 3] = 1.0
    elif ch_idx == CHANNEL_COLOR:
        data = np.ones((vertex_count, ch_dim), dtype=np.float32)
    elif ch_idx == CHANNEL_UV0:
        data = uvs if uvs is not None else np.zeros(
            (vertex_count, ch_dim), dtype=np.float32
        )
    else:
        data = np.zeros((vertex_count, ch_dim), dtype=np.float32)

    data = np.asarray(data, dtype=np.float32)
    if data.ndim == 1:
        data = data.reshape(-1, 1)

    if data.shape[1] < ch_dim:
        pad = np.zeros((vertex_count, ch_dim - data.shape[1]), dtype=np.float32)
        data = np.concatenate([data, pad], axis=1)
    elif data.shape[1] > ch_dim:
        data = data[:, :ch_dim]

    if len(data) < vertex_count:
        extra = np.zeros((vertex_count - len(data), ch_dim), dtype=np.float32)
        data = np.concatenate([data, extra], axis=0)
    elif len(data) > vertex_count:
        data = data[:vertex_count]

    return data


def _pack_channel_numpy(
    buffer: np.ndarray,
    data: np.ndarray,
    stride: int,
    offset: int,
    fmt: int,
    dim: int,
    vertex_count: int,
) -> None:
    """
    Pack channel data into interleaved buffer using numpy views.

    Instead of per-vertex Python loops, converts the entire channel
    to bytes and copies into the buffer at computed offsets.
    """
    byte_size = FORMAT_BYTE_SIZE.get(fmt, 4)
    channel_bytes_per_vertex = dim * byte_size

    # Convert data to the target dtype
    if fmt == 0:  # Float32
        typed = data.astype(np.float32)
    elif fmt == 1:  # Float16
        typed = data.astype(np.float16)
    elif fmt == 2:  # UNorm8 [0,1] → [0,255]
        typed = np.clip(data * 255.0, 0, 255).astype(np.uint8)
    elif fmt == 3:  # SNorm8 [-1,1] → [-128,127]
        typed = np.clip(data * 127.0, -128, 127).astype(np.int8)
    elif fmt == 10:  # UInt32
        typed = data.astype(np.uint32)
    elif fmt == 11:  # SInt32
        typed = data.astype(np.int32)
    else:
        typed = data.astype(np.float32)

    # Get raw bytes per vertex (contiguous, little-endian)
    if typed.dtype.byteorder not in ("<", "=", "|"):
        typed = typed.astype(typed.dtype.newbyteorder("<"))
    raw = np.ascontiguousarray(typed).view(np.uint8).reshape(vertex_count, -1)
    raw = raw[:, :channel_bytes_per_vertex]  # trim to actual channel width

    # Build index array for all vertices at once (no Python loop)
    # For each vertex v, we need to write to buffer[v*stride+offset : v*stride+offset+channel_bytes_per_vertex]
    starts = np.arange(vertex_count, dtype=np.intp) * stride + offset
    # Expand to per-byte indices: starts[:, None] + [0, 1, ..., channel_bytes_per_vertex-1]
    byte_offsets = np.arange(channel_bytes_per_vertex, dtype=np.intp)
    all_indices = (starts[:, np.newaxis] + byte_offsets[np.newaxis, :]).ravel()
    buffer[all_indices] = raw.ravel()


def _compute_aabb(vertices: np.ndarray) -> dict:
    """Compute AABB in Unity typetree format."""
    if len(vertices) == 0:
        return {
            "m_Center": {"x": 0.0, "y": 0.0, "z": 0.0},
            "m_Extent": {"x": 0.0, "y": 0.0, "z": 0.0},
        }
    v_min = vertices.min(axis=0)
    v_max = vertices.max(axis=0)
    center = (v_min + v_max) / 2.0
    extent = (v_max - v_min) / 2.0
    return {
        "m_Center": {"x": float(center[0]), "y": float(center[1]), "z": float(center[2])},
        "m_Extent": {"x": float(extent[0]), "y": float(extent[1]), "z": float(extent[2])},
    }
