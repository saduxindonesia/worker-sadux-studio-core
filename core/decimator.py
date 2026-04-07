"""
Mesh decimation module.

Primary: pyfqmr (Fast Quadric Mesh Reduction) — high quality, ~900KB wheel.
Fallback: Numpy vertex clustering — zero extra deps, lower quality.
"""

import logging
import numpy as np
from scipy.spatial import cKDTree

logger = logging.getLogger(__name__)

# Try importing pyfqmr, fall back to numpy if unavailable
try:
    import pyfqmr

    HAS_PYFQMR = True
    logger.info("pyfqmr available — using quadric mesh reduction")
except ImportError:
    HAS_PYFQMR = False
    logger.warning("pyfqmr not available — falling back to vertex clustering")


def decimate_mesh(
    vertices: np.ndarray,
    faces: np.ndarray,
    target_triangles: int = 10000,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Decimate mesh to target triangle count.

    Args:
        vertices: (N, 3) float32 array of vertex positions.
        faces: (M, 3) int32 array of triangle face indices.
        target_triangles: Maximum number of triangles in output.

    Returns:
        (new_vertices, new_faces) tuple of numpy arrays.
    """
    current_count = faces.shape[0]
    if current_count <= target_triangles:
        return vertices, faces

    if HAS_PYFQMR:
        return _decimate_pyfqmr(vertices, faces, target_triangles)
    else:
        return _decimate_vertex_clustering(vertices, faces, target_triangles)


def _decimate_pyfqmr(
    vertices: np.ndarray,
    faces: np.ndarray,
    target_triangles: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Quadric mesh simplification via pyfqmr."""
    # Use 85% of target as safety margin — pyfqmr doesn't always hit exact target
    safe_target = max(int(target_triangles * 0.85), 100)

    simplifier = pyfqmr.Simplify()
    simplifier.setMesh(vertices.astype(np.float64), faces.astype(np.int32))
    simplifier.simplify_mesh(
        target_count=safe_target,
        aggressiveness=7,
        preserve_border=True,
        verbose=0,
    )
    new_verts, new_faces, _ = simplifier.getMesh()
    return (
        np.array(new_verts, dtype=np.float32),
        np.array(new_faces, dtype=np.int32),
    )


def _decimate_vertex_clustering(
    vertices: np.ndarray,
    faces: np.ndarray,
    target_triangles: int,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Grid-based vertex clustering fallback.

    Assigns each vertex to a 3D grid cell, merges vertices in the same cell
    (averaged position), remaps faces, and removes degenerate triangles.
    """
    ratio = target_triangles / faces.shape[0]
    grid_res = max(int(np.cbrt(len(vertices) * ratio)), 8)

    v_min = vertices.min(axis=0)
    v_max = vertices.max(axis=0)
    v_range = np.maximum(v_max - v_min, 1e-8)
    normalized = ((vertices - v_min) / v_range * (grid_res - 1)).astype(np.int32)
    np.clip(normalized, 0, grid_res - 1, out=normalized)

    cell_ids = (
        normalized[:, 0] * grid_res * grid_res
        + normalized[:, 1] * grid_res
        + normalized[:, 2]
    )

    unique_cells, inverse = np.unique(cell_ids, return_inverse=True)

    # Compute centroid of each cluster
    new_vertices = np.zeros((len(unique_cells), 3), dtype=np.float64)
    counts = np.zeros(len(unique_cells), dtype=np.float64)
    np.add.at(new_vertices, inverse, vertices.astype(np.float64))
    np.add.at(counts, inverse, 1.0)
    new_vertices /= counts[:, None]
    new_vertices = new_vertices.astype(np.float32)

    # Remap face indices
    new_faces = inverse[faces]

    # Remove degenerate faces (two or more vertices collapsed to same cluster)
    valid = (
        (new_faces[:, 0] != new_faces[:, 1])
        & (new_faces[:, 1] != new_faces[:, 2])
        & (new_faces[:, 0] != new_faces[:, 2])
    )
    new_faces = new_faces[valid].astype(np.int32)

    # Remove duplicate faces
    sorted_faces = np.sort(new_faces, axis=1)
    _, unique_idx = np.unique(sorted_faces, axis=0, return_index=True)
    new_faces = new_faces[unique_idx]

    # Remove unreferenced vertices
    used = np.unique(new_faces)
    remap = np.full(len(new_vertices), -1, dtype=np.int32)
    remap[used] = np.arange(len(used), dtype=np.int32)
    new_vertices = new_vertices[used]
    new_faces = remap[new_faces]

    return new_vertices, new_faces


def transfer_uvs(
    original_vertices: np.ndarray,
    original_uvs: np.ndarray,
    new_vertices: np.ndarray,
) -> np.ndarray:
    """
    Transfer UVs from original mesh to decimated mesh via nearest-neighbor.

    Uses scipy KD-tree for O(M*logN) lookup instead of brute-force O(N*M).
    """
    if original_uvs is None or len(original_uvs) == 0:
        return np.zeros((len(new_vertices), 2), dtype=np.float32)

    tree = cKDTree(original_vertices)
    _, indices = tree.query(new_vertices)
    return original_uvs[indices].astype(np.float32)


def compute_vertex_normals(
    vertices: np.ndarray, faces: np.ndarray
) -> np.ndarray:
    """
    Compute smooth vertex normals by averaging incident face normals.
    """
    normals = np.zeros_like(vertices, dtype=np.float64)

    v0 = vertices[faces[:, 0]]
    v1 = vertices[faces[:, 1]]
    v2 = vertices[faces[:, 2]]

    face_normals = np.cross(v1 - v0, v2 - v0)

    # Accumulate face normals to each vertex
    np.add.at(normals, faces[:, 0], face_normals)
    np.add.at(normals, faces[:, 1], face_normals)
    np.add.at(normals, faces[:, 2], face_normals)

    # Normalize
    lengths = np.linalg.norm(normals, axis=1, keepdims=True)
    lengths = np.maximum(lengths, 1e-8)
    normals /= lengths

    return normals.astype(np.float32)
