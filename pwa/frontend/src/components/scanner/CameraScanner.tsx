import { useEffect, useRef, useState } from "react";

import api from "../../services/api";

interface Props {
  /** Called with a captured video frame as a File, ready for scanImage(). */
  onCapture: (file: File) => void;
  /** Pause capturing while a scan request is in flight or already succeeded. */
  paused: boolean;
  /** Ms between automatic captures. */
  intervalMs?: number;
}

type CameraMode = "webcam" | "ipcam";

const STORAGE_KEY_URL = "qrshield_ip_camera_url";
const STORAGE_KEY_MODE = "qrshield_camera_mode";
const DEFAULT_IP_CAM_URL = "https://10.115.70.100:8080";

/**
 * Live camera preview that periodically captures the current video frame
 * and hands it up as a File via onCapture. Supports both the device's
 * built-in webcam (getUserMedia) and a phone IP Camera stream proxied
 * through the backend (/api/v1/camera/stream & /snapshot).
 */
export default function CameraScanner({
  onCapture,
  paused,
  intervalMs = 1800,
}: Props) {
  const videoRef = useRef<HTMLVideoElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const streamRef = useRef<MediaStream | null>(null);

  const [mode, setMode] = useState<CameraMode>(() => {
    const saved = localStorage.getItem(STORAGE_KEY_MODE);
    return saved === "ipcam" ? "ipcam" : "webcam";
  });
  const [ipInput, setIpInput] = useState<string>(
    () => localStorage.getItem(STORAGE_KEY_URL) || DEFAULT_IP_CAM_URL
  );
  const [connectedUrl, setConnectedUrl] = useState<string>(
    () => localStorage.getItem(STORAGE_KEY_URL) || DEFAULT_IP_CAM_URL
  );
  const [streamError, setStreamError] = useState<string | null>(null);

  const apiBase = (import.meta.env.VITE_API_URL || "").replace(/\/$/, "");
  const apiKey = import.meta.env.VITE_API_KEY || "";

  // Manage local webcam lifecycle when mode === "webcam"
  useEffect(() => {
    if (mode !== "webcam") {
      streamRef.current?.getTracks().forEach((track) => track.stop());
      streamRef.current = null;
      return;
    }

    let cancelled = false;
    setStreamError(null);

    async function startCamera() {
      try {
        const stream = await navigator.mediaDevices.getUserMedia({
          video: {
            facingMode: "environment",
            width: { ideal: 1280 },
            height: { ideal: 720 },
          },
          audio: false,
        });

        if (cancelled) {
          stream.getTracks().forEach((track) => track.stop());
          return;
        }

        streamRef.current = stream;
        if (videoRef.current) {
          videoRef.current.srcObject = stream;
          await videoRef.current.play();
        }
      } catch (err) {
        console.error("Unable to access camera:", err);
        if (!cancelled) {
          setStreamError("Unable to access laptop webcam. Check browser permissions.");
        }
      }
    }

    startCamera();

    return () => {
      cancelled = true;
      streamRef.current?.getTracks().forEach((track) => track.stop());
      streamRef.current = null;
    };
  }, [mode]);

  // Stop backend IP camera stream when switching away or unmounting
  useEffect(() => {
    if (mode !== "ipcam") {
      api.post("/camera/stop").catch(() => {});
    }
    return () => {
      api.post("/camera/stop").catch(() => {});
    };
  }, [mode]);

  // Periodic frame capture for QR scanning
  useEffect(() => {
    if (paused) return;

    const interval = setInterval(() => {
      if (mode === "webcam") {
        captureWebcamFrame();
      } else if (connectedUrl) {
        void captureIpCamFrame(connectedUrl);
      }
    }, intervalMs);

    return () => clearInterval(interval);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [paused, intervalMs, mode, connectedUrl]);

  function captureWebcamFrame() {
    const video = videoRef.current;
    const canvas = canvasRef.current;
    if (!video || !canvas || video.readyState < video.HAVE_CURRENT_DATA) {
      return;
    }

    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;

    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    ctx.drawImage(video, 0, 0, canvas.width, canvas.height);

    canvas.toBlob(
      (blob) => {
        if (!blob) return;
        const file = new File([blob], `capture-${Date.now()}.jpg`, {
          type: "image/jpeg",
        });
        onCapture(file);
      },
      "image/jpeg",
      0.9
    );
  }

  async function captureIpCamFrame(url: string) {
    try {
      const res = await api.get<Blob>("/camera/snapshot", {
        params: { url },
        responseType: "blob",
        timeout: 10000,
      });
      const file = new File([res.data], `ipcam-${Date.now()}.jpg`, {
        type: "image/jpeg",
      });
      onCapture(file);
    } catch {
      // Stream may still be connecting; ignore transient snapshot misses.
    }
  }

  function handleModeChange(nextMode: CameraMode) {
    setMode(nextMode);
    setStreamError(null);
    localStorage.setItem(STORAGE_KEY_MODE, nextMode);
  }

  function handleConnectIpCam(e: React.FormEvent) {
    e.preventDefault();
    const trimmed = ipInput.trim().replace(/^hhtp(s?):\/\//i, "http$1://");
    if (!trimmed) return;
    setIpInput(trimmed);
    setStreamError(null);
    localStorage.setItem(STORAGE_KEY_URL, trimmed);
    setConnectedUrl(trimmed);
  }

  const mjpegSrc =
    mode === "ipcam" && connectedUrl
      ? `${apiBase}/camera/stream?url=${encodeURIComponent(connectedUrl)}&api_key=${encodeURIComponent(apiKey)}`
      : "";

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="inline-flex rounded-xl bg-gray-100 p-1">
          <button
            type="button"
            onClick={() => handleModeChange("webcam")}
            className={`px-4 py-2 rounded-lg text-sm font-medium transition ${
              mode === "webcam"
                ? "bg-blue-600 text-white shadow-sm"
                : "text-gray-700 hover:text-gray-900"
            }`}
          >
            Laptop Webcam
          </button>
          <button
            type="button"
            onClick={() => handleModeChange("ipcam")}
            className={`px-4 py-2 rounded-lg text-sm font-medium transition ${
              mode === "ipcam"
                ? "bg-blue-600 text-white shadow-sm"
                : "text-gray-700 hover:text-gray-900"
            }`}
          >
            Phone IP Camera
          </button>
        </div>

        {mode === "ipcam" && (
          <form
            onSubmit={handleConnectIpCam}
            className="flex flex-1 min-w-[260px] items-center gap-2"
          >
            <input
              type="text"
              value={ipInput}
              onChange={(e) => setIpInput(e.target.value)}
              placeholder="https://10.115.70.100:8080"
              className="flex-1 rounded-lg border border-gray-300 px-3 py-2 text-sm focus:border-blue-500 focus:outline-none"
            />
            <button
              type="submit"
              className="rounded-lg bg-blue-600 px-4 py-2 text-sm font-medium text-white hover:bg-blue-700 transition"
            >
              Connect
            </button>
          </form>
        )}
      </div>

      {streamError && (
        <div className="rounded-lg bg-red-50 px-4 py-2 text-sm text-red-700">
          {streamError}
        </div>
      )}

      <div className="rounded-xl overflow-hidden shadow-lg bg-black">
        {mode === "webcam" ? (
          <>
            <video
              ref={videoRef}
              className="w-full h-auto"
              muted
              playsInline
            />
            <canvas ref={canvasRef} className="hidden" />
          </>
        ) : (
          <img
            key={mjpegSrc}
            src={mjpegSrc}
            alt="Phone IP Camera stream"
            className="w-full h-auto min-h-[280px] object-contain"
            onError={() =>
              setStreamError(
                `Could not load stream from ${connectedUrl}. Ensure the IP Camera app is running on the same network.`
              )
            }
          />
        )}
      </div>
    </div>
  );
}
