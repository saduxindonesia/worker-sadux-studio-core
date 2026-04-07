"""
FastAPI entry point for the ZEPETO Mesh Decimation Worker.

Endpoints:
    GET  /health          — Health check
    POST /process-bundle  — Accept .zepeto file, decimate meshes, return result
"""

import io
import logging
import os
import shutil
import tempfile
import time
import uuid

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import JSONResponse, StreamingResponse

from core.zepeto_processor import process_zepeto_file

# ── Logging ──────────────────────────────────────────────────────────────────

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("worker")

# ── App ──────────────────────────────────────────────────────────────────────

app = FastAPI(
    title="ZEPETO Mesh Decimation Worker",
    description="Processes .zepeto files to reduce polygon count via mesh decimation.",
    version="1.0.0",
)

WORKER_SECRET = os.environ.get("WORKER_SECRET", "")
MAX_FILE_SIZE = 50 * 1024 * 1024  # 50 MB


# ── Endpoints ────────────────────────────────────────────────────────────────


@app.get("/health")
async def health():
    """Health check endpoint."""
    return {"status": "ok", "timestamp": time.time()}


@app.post("/process-bundle")
async def process_bundle(
    file: UploadFile = File(...),
    target_triangles: int = Form(default=10000),
    secret: str = Form(default=""),
):
    """
    Accept a .zepeto file (multipart/form-data), decimate meshes to
    target_triangles, return the modified .zepeto file.

    Response headers:
        X-Decimation-Status: "decimated" | "unchanged"
        X-Original-Triangles: total triangle count before
        X-New-Triangles: total triangle count after
        X-Meshes-Modified: number of meshes that were decimated
    """
    start_time = time.time()

    # Auth check
    if WORKER_SECRET and secret != WORKER_SECRET:
        raise HTTPException(status_code=403, detail="Invalid worker secret")

    # Validate file extension
    filename = file.filename or "unknown.zepeto"
    if not filename.lower().endswith(".zepeto"):
        raise HTTPException(
            status_code=400,
            detail="Only .zepeto files are accepted",
        )

    # Read file into memory
    file_bytes = await file.read()
    if len(file_bytes) > MAX_FILE_SIZE:
        raise HTTPException(
            status_code=400,
            detail=f"File too large: {len(file_bytes)} bytes (max {MAX_FILE_SIZE})",
        )

    if len(file_bytes) == 0:
        raise HTTPException(status_code=400, detail="Empty file")

    logger.info(
        f"Processing '{filename}': {len(file_bytes)} bytes, "
        f"target={target_triangles} triangles"
    )

    # Create temp working directory
    work_dir = os.path.join(
        tempfile.gettempdir(), f"zepeto_{uuid.uuid4().hex[:8]}"
    )

    try:
        result = process_zepeto_file(file_bytes, work_dir, target_triangles)
        elapsed = time.time() - start_time

        if result["status"] == "error":
            logger.error(f"Processing failed: {result['error']}")
            raise HTTPException(
                status_code=500,
                detail=result["error"],
            )

        if result["status"] == "unchanged":
            logger.info(
                f"No decimation needed ({result.get('original_triangles', 0)} "
                f"triangles, all under {target_triangles}). "
                f"Elapsed: {elapsed:.1f}s"
            )
            return StreamingResponse(
                io.BytesIO(file_bytes),
                media_type="application/octet-stream",
                headers={
                    "Content-Disposition": (
                        f'attachment; filename="{filename}"'
                    ),
                    "X-Decimation-Status": "unchanged",
                    "X-Original-Triangles": str(
                        result.get("original_triangles", 0)
                    ),
                    "X-New-Triangles": str(
                        result.get("new_triangles", 0)
                    ),
                    "X-Meshes-Modified": "0",
                    "X-Processing-Time": f"{elapsed:.1f}s",
                },
            )

        # status == "decimated"
        output_data = result["data"]
        logger.info(
            f"Decimation complete: "
            f"{result.get('original_triangles', 0)} → "
            f"{result.get('new_triangles', 0)} triangles, "
            f"{result.get('meshes_modified', 0)} meshes modified. "
            f"Output: {len(output_data)} bytes. "
            f"Elapsed: {elapsed:.1f}s"
        )

        headers = {
            "Content-Disposition": f'attachment; filename="{filename}"',
            "X-Decimation-Status": "decimated",
            "X-Original-Triangles": str(
                result.get("original_triangles", 0)
            ),
            "X-New-Triangles": str(result.get("new_triangles", 0)),
            "X-Meshes-Modified": str(
                result.get("meshes_modified", 0)
            ),
            "X-Processing-Time": f"{elapsed:.1f}s",
        }
        # Add timing breakdown if available
        timing = result.get("timing")
        if timing:
            parts = [f"{k}={v:.1f}s" for k, v in timing.items()]
            headers["X-Timing-Breakdown"] = " | ".join(parts)

        return StreamingResponse(
            io.BytesIO(output_data),
            media_type="application/octet-stream",
            headers=headers,
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Unexpected error: {e}", exc_info=True)
        raise HTTPException(
            status_code=500,
            detail=f"Internal processing error: {str(e)}",
        )
    finally:
        # Cleanup temp directory
        if os.path.exists(work_dir):
            shutil.rmtree(work_dir, ignore_errors=True)
