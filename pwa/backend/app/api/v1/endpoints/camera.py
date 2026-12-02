"""
IP Camera proxy endpoints: streams an external IP camera (e.g. phone IP Webcam app)
as MJPEG and provides single-frame JPEG snapshots to the PWA frontend.

Why proxy through the backend?
1. Phone IP Camera apps often use self-signed HTTPS certificates and lack CORS
   headers, so browsers block direct <img> / <canvas> access.
2. OpenCV's VideoCapture + our existing CameraStream helper handle HTTP/HTTPS/RTSP
   streams reliably and drop stale frames to avoid multi-second buffering lag.
"""
import asyncio
import secrets
import threading
from typing import Optional
from urllib.parse import urlparse

import cv2
from fastapi import APIRouter, Depends, HTTPException, Query, Response, status
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import StreamingResponse

from app.core import qr_shield_engine  # noqa: F401 - ensures src/ is on sys.path
from app.core.config import get_settings
from app.core.logger import get_logger
from app.core.security import verify_api_key
from src.live_camera.camera_stream import CameraStream

router = APIRouter()
logger = get_logger(__name__)
settings = get_settings()

_ALLOWED_SCHEMES = ("http", "https", "rtsp", "rtsps")
_stream_lock = threading.Lock()
_active_stream: Optional[CameraStream] = None
_active_url: Optional[str] = None


def _normalize_camera_url(raw_url: str) -> str:
    """Validate and normalize an IP camera URL (e.g. append /video for bare host:port)."""
    url = raw_url.strip()
    parsed = urlparse(url)
    if parsed.scheme.lower() not in _ALLOWED_SCHEMES or not parsed.netloc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid camera URL. Use http://, https://, or rtsp://.",
        )
    # IP Webcam app serves its MJPEG feed at /video when only host:port is given.
    if parsed.path in ("", "/"):
        url = url.rstrip("/") + "/video"
    return url


def _verify_query_or_header_api_key(api_key: Optional[str]) -> None:
    """Validate API key passed as query param (needed for <img> MJPEG src tags)."""
    if settings.AUTH_DISABLED:
        return
    if settings.API_KEY == "change-me-in-production":
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Server API key is not configured",
        )
    if not api_key or not secrets.compare_digest(api_key, settings.API_KEY):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing API key",
        )


def _get_or_start_stream(url: str) -> CameraStream:
    """Return the active CameraStream for `url`, starting or switching if needed."""
    global _active_stream, _active_url
    with _stream_lock:
        if _active_stream is not None and _active_url == url and _active_stream.is_running:
            return _active_stream

        if _active_stream is not None:
            _active_stream.stop()
            _active_stream = None
            _active_url = None

        stream = CameraStream(source=url, reconnect_delay=1.0)
        stream.start()
        _active_stream = stream
        _active_url = url
        logger.info("Started IP camera stream for %s", url)
        return stream


def _stop_active_stream() -> None:
    global _active_stream, _active_url
    with _stream_lock:
        if _active_stream is not None:
            _active_stream.stop()
            _active_stream = None
            _active_url = None
            logger.info("Stopped active IP camera stream")


def _encode_jpeg(frame) -> Optional[bytes]:
    ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
    return buf.tobytes() if ok else None


@router.get("/stream", summary="Proxy an IP camera as an MJPEG stream")
async def stream_ip_camera(
    url: str = Query(..., description="IP camera URL, e.g. https://10.115.70.100:8080"),
    api_key: Optional[str] = Query(default=None, description="API key for <img> tag auth"),
):
    _verify_query_or_header_api_key(api_key)
    normalized_url = _normalize_camera_url(url)
    stream = await run_in_threadpool(_get_or_start_stream, normalized_url)

    async def mjpeg_generator():
        try:
            while stream.is_running:
                frame = stream.get_latest_frame()
                if frame is not None:
                    jpg = await run_in_threadpool(_encode_jpeg, frame)
                    if jpg is not None:
                        yield (
                            b"--frame\r\n"
                            b"Content-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n"
                        )
                await asyncio.sleep(0.05)
        except asyncio.CancelledError:
            pass

    return StreamingResponse(
        mjpeg_generator(),
        media_type="multipart/x-mixed-replace; boundary=frame",
    )


@router.get("/snapshot", summary="Grab the latest JPEG frame from the IP camera")
async def snapshot_ip_camera(
    url: str = Query(..., description="IP camera URL, e.g. https://10.115.70.100:8080"),
    _api_key: str = Depends(verify_api_key),
):
    normalized_url = _normalize_camera_url(url)
    stream = await run_in_threadpool(_get_or_start_stream, normalized_url)

    # Wait briefly for the first frame if the stream just started.
    frame = stream.get_latest_frame()
    if frame is None:
        for _ in range(20):
            await asyncio.sleep(0.1)
            frame = stream.get_latest_frame()
            if frame is not None:
                break

    if frame is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="IP camera connected, but no frame has been received yet.",
        )

    jpg = await run_in_threadpool(_encode_jpeg, frame)
    if jpg is None:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to encode camera snapshot.",
        )

    return Response(content=jpg, media_type="image/jpeg")


@router.post("/stop", summary="Stop the active IP camera stream")
async def stop_ip_camera(_api_key: str = Depends(verify_api_key)):
    await run_in_threadpool(_stop_active_stream)
    return {"status": "stopped"}
