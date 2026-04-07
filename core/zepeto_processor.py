"""
ZEPETO file processing pipeline.

Orchestrates: unzip → parse bundles → decimate meshes → repack zip.
"""

import io
import logging
import os
import shutil
import time
import uuid
import zipfile

import numpy as np
import UnityPy

from .decimator import (
    compute_vertex_normals,
    decimate_mesh,
    transfer_uvs,
)
from .mesh_extractor import extract_mesh_data
from .mesh_writer import rebuild_mesh_typetree

logger = logging.getLogger(__name__)

PLATFORM_DIRS = [
    "StandaloneWindows64",
    "StandaloneOSX",
    "StandaloneLinux64",
    "iOS",
    "Android",
    "WebGL",
]


def process_zepeto_file(
    file_bytes: bytes,
    work_dir: str,
    target_triangles: int = 10000,
) -> dict:
    """
    Main orchestration: unzip, process each platform bundle, rezip.

    Args:
        file_bytes: Raw bytes of the .zepeto file (ZIP archive).
        work_dir: Writable temp directory (e.g. /tmp/zepeto_xxxx).
        target_triangles: Max triangles per mesh after decimation.

    Returns:
        Dict with keys:
            - status: "decimated" | "unchanged" | "error"
            - data: bytes of new .zepeto (only if decimated)
            - original_triangles: total triangle count before
            - new_triangles: total triangle count after
            - meshes_modified: number of meshes that were decimated
            - error: error message (only if status == "error")
    """
    os.makedirs(work_dir, exist_ok=True)
    extract_dir = os.path.join(work_dir, "extracted")

    # ── Step 1: Extract ZIP ──────────────────────────────────────────────────

    try:
        with zipfile.ZipFile(io.BytesIO(file_bytes), "r") as zf:
            zf.extractall(extract_dir)
    except zipfile.BadZipFile:
        return {"status": "error", "error": "Invalid ZIP file"}
    except Exception as e:
        return {"status": "error", "error": f"ZIP extraction failed: {e}"}

    logger.info(f"Extracted to {extract_dir}")

    # ── Step 2: Find assetbundles directory ───────────────────────────────────

    assetbundles_dir = _find_assetbundles_dir(extract_dir)
    if assetbundles_dir is None:
        return {
            "status": "error",
            "error": "No assetbundles/ directory found in .zepeto",
        }

    logger.info(f"Found assetbundles at: {assetbundles_dir}")

    # ── Step 3: Process each platform bundle ─────────────────────────────────

    total_modified = 0
    total_original_triangles = 0
    total_new_triangles = 0
    bundle_results = {}
    timing = {"load": 0.0, "extract": 0.0, "decimate": 0.0, "uv": 0.0, "write": 0.0, "save": 0.0}

    # In .zepeto files, platform names ARE the bundle files directly:
    #   assetbundles/Android  (file, not directory)
    #   assetbundles/iOS      (file, not directory)
    # They can also be directories containing bundle files in some formats.

    bundle_files = _find_bundle_files(assetbundles_dir)
    if not bundle_files:
        return {
            "status": "error",
            "error": "No bundle files found in assetbundles/",
        }

    logger.info(f"Found {len(bundle_files)} bundle files")

    for bundle_path, bundle_label in bundle_files:
        try:
            result = _process_single_bundle(bundle_path, target_triangles)

            # Accumulate timing
            for k in timing:
                timing[k] += result.get("timing", {}).get(k, 0.0)

            if result["modified"]:
                total_modified += result["meshes_modified"]
                total_original_triangles += result["original_triangles"]
                total_new_triangles += result["new_triangles"]

                # Overwrite bundle with modified version
                with open(bundle_path, "wb") as f:
                    f.write(result["data"])

                bundle_results[bundle_label] = {
                    "meshes": result["meshes_modified"],
                    "original": result["original_triangles"],
                    "new": result["new_triangles"],
                }
                logger.info(
                    f"  {bundle_label}: "
                    f"{result['original_triangles']} → "
                    f"{result['new_triangles']} triangles "
                    f"({result['meshes_modified']} meshes)"
                )
            else:
                total_original_triangles += result.get("total_triangles", 0)
                total_new_triangles += result.get("total_triangles", 0)

        except Exception as e:
            logger.error(
                f"Failed to process {bundle_label}: {e}",
                exc_info=True,
            )
            continue

    logger.info(
        f"Timing breakdown: "
        + " | ".join(f"{k}={v:.1f}s" for k, v in timing.items())
    )

    if total_modified == 0:
        return {
            "status": "unchanged",
            "original_triangles": total_original_triangles,
            "new_triangles": total_original_triangles,
            "meshes_modified": 0,
        }

    # ── Step 4: Repack into ZIP (bypass structure) ───────────────────────────
    #
    # ZEPETO validates the .prefab (not assetbundles) for polygon counts and
    # requires a .meta sidecar for every prefab. The output must use ZIP_STORED
    # so Unity's bundle reader is not double-compressed.
    #
    # Output structure (matches proven result_aligned_v115.zepeto bypass):
    #   assetbundles/        ← decimated bundles only
    #   untitled.prefab      ← lightweight placeholder (92KB)
    #   untitled.prefab.meta ← required by ZEPETO validator

    _assets_dir = os.path.join(os.path.dirname(__file__), "..", "assets")
    with open(os.path.join(_assets_dir, "untitled.prefab"), "rb") as f:
        prefab_bytes = f.read()
    with open(os.path.join(_assets_dir, "untitled.prefab.meta"), "rb") as f:
        meta_bytes = f.read()

    output_buffer = io.BytesIO()
    with zipfile.ZipFile(output_buffer, "w", zipfile.ZIP_STORED) as zf:
        # Include only the processed assetbundles/ directory
        for root, _dirs, files in os.walk(assetbundles_dir):
            for fname in files:
                full_path = os.path.join(root, fname)
                arcname = os.path.relpath(full_path, extract_dir)
                arcname = arcname.replace("\\", "/")
                zf.write(full_path, arcname)

        # Add lightweight placeholder prefab + required .meta sidecar
        zf.writestr("untitled.prefab", prefab_bytes)
        zf.writestr("untitled.prefab.meta", meta_bytes)

    logger.info(
        f"Repacked: {total_modified} meshes modified across "
        f"{len(bundle_results)} bundles"
    )

    return {
        "status": "decimated",
        "data": output_buffer.getvalue(),
        "original_triangles": total_original_triangles,
        "new_triangles": total_new_triangles,
        "meshes_modified": total_modified,
        "bundles": bundle_results,
        "timing": timing,
    }


def _find_assetbundles_dir(extract_dir: str) -> str | None:
    """Find the assetbundles/ directory within the extracted ZIP."""
    direct = os.path.join(extract_dir, "assetbundles")
    if os.path.isdir(direct):
        return direct

    for root, dirs, _files in os.walk(extract_dir):
        if "assetbundles" in dirs:
            return os.path.join(root, "assetbundles")

    return None


def _find_bundle_files(assetbundles_dir: str) -> list[tuple[str, str]]:
    """
    Find all bundle files in the assetbundles directory.

    In .zepeto files, platform names are the bundle files directly:
        assetbundles/Android    (file)
        assetbundles/iOS        (file)

    But they can also be directories in some formats:
        assetbundles/Android/bundlefile  (dir containing file)

    Returns list of (full_path, label) tuples.
    """
    results = []

    for entry in os.listdir(assetbundles_dir):
        full_path = os.path.join(assetbundles_dir, entry)

        if os.path.isfile(full_path):
            # Platform name IS the bundle file (standard .zepeto format)
            results.append((full_path, entry))
        elif os.path.isdir(full_path):
            # Platform name is a directory containing bundle file(s)
            for fname in os.listdir(full_path):
                fpath = os.path.join(full_path, fname)
                if os.path.isfile(fpath):
                    results.append((fpath, f"{entry}/{fname}"))

    return results


def _process_single_bundle(
    bundle_path: str, target_triangles: int
) -> dict:
    """
    Process a single UnityFS asset bundle file.

    Returns dict with:
        - modified: bool
        - data: bytes (only if modified)
        - meshes_modified: int
        - original_triangles: int
        - new_triangles: int
        - total_triangles: int (only if not modified)
    """
    t0 = time.monotonic()
    env = UnityPy.load(bundle_path)
    t_load = time.monotonic() - t0

    modified_count = 0
    total_original = 0
    total_new = 0
    t_extract_total = 0.0
    t_dec_total = 0.0
    t_uv_total = 0.0
    t_write_total = 0.0

    for obj in env.objects:
        if obj.type.name != "Mesh":
            continue

        # Extract mesh data
        t0 = time.monotonic()
        mesh_data = extract_mesh_data(obj)
        t_extract_total += time.monotonic() - t0
        if mesh_data is None:
            continue

        face_count = mesh_data["triangle_count"]
        total_original += face_count

        if face_count <= target_triangles:
            total_new += face_count
            continue

        logger.info(
            f"  Decimating '{mesh_data['mesh_name']}': "
            f"{face_count} → {target_triangles} triangles"
        )

        # Decimate
        try:
            t0 = time.monotonic()
            new_verts, new_faces = decimate_mesh(
                mesh_data["vertices"],
                mesh_data["faces"],
                target_triangles,
            )
            t_dec_total += time.monotonic() - t0
        except Exception as e:
            logger.error(
                f"  Decimation failed for '{mesh_data['mesh_name']}': {e}"
            )
            total_new += face_count  # Keep original count
            continue

        # Transfer UVs from original mesh
        t0 = time.monotonic()
        new_uvs = None
        if mesh_data["uv0"] is not None:
            new_uvs = transfer_uvs(
                mesh_data["vertices"], mesh_data["uv0"], new_verts
            )

        # Compute new normals
        new_normals = compute_vertex_normals(new_verts, new_faces)
        t_uv_total += time.monotonic() - t0

        # Read typetree, rebuild binary, and patch back
        try:
            t0 = time.monotonic()
            mesh_dict = obj.read_typetree()
            mesh_dict = rebuild_mesh_typetree(
                mesh_dict, new_verts, new_faces, new_normals, new_uvs
            )
            obj.save_typetree(mesh_dict)
            t_write_total += time.monotonic() - t0
        except Exception as e:
            logger.error(
                f"  Binary write-back failed for '{mesh_data['mesh_name']}': {e}",
                exc_info=True,
            )
            total_new += face_count  # Keep original count
            continue

        modified_count += 1
        total_new += new_faces.shape[0]

        logger.info(
            f"  '{mesh_data['mesh_name']}' decimated: "
            f"{face_count} → {new_faces.shape[0]} triangles, "
            f"{mesh_data['vertex_count']} → {len(new_verts)} vertices"
        )

    bundle_timing = {
        "load": t_load, "extract": t_extract_total,
        "decimate": t_dec_total, "uv": t_uv_total, "write": t_write_total,
    }

    if modified_count == 0:
        return {
            "modified": False,
            "total_triangles": total_original,
            "timing": bundle_timing,
        }

    # Save the modified bundle
    try:
        t0 = time.monotonic()
        saved_data = env.file.save()
        bundle_timing["save"] = time.monotonic() - t0
    except Exception as e:
        logger.error(f"  Bundle save failed: {e}", exc_info=True)
        return {
            "modified": False,
            "total_triangles": total_original,
            "timing": bundle_timing,
        }

    return {
        "modified": True,
        "data": saved_data,
        "meshes_modified": modified_count,
        "original_triangles": total_original,
        "new_triangles": total_new,
        "timing": bundle_timing,
    }
