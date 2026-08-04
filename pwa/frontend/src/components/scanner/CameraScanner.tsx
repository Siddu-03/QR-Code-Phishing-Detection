import { useEffect, useRef } from "react";

interface Props {
  /** Called with a captured video frame as a File, ready for scanImage(). */
  onCapture: (file: File) => void;
  /** Pause capturing while a scan request is in flight or already succeeded. */
  paused: boolean;
  /** Ms between automatic captures. */
  intervalMs?: number;
}

/**
 * Live camera preview that periodically captures the current video frame
 * and hands it up as a File via onCapture. This component does NOT decode
 * QR codes itself - the backend's /api/v1/scan endpoint does all QR
 * detection, tamper analysis, URL analysis, and risk assessment. Keeping
 * decoding server-side means the live scanner and the upload flow share
 * the exact same pipeline, with zero duplicate logic on the client.
 */
export default function CameraScanner({
  onCapture,
  paused,
  intervalMs = 1800,
}: Props) {
  const videoRef = useRef<HTMLVideoElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const streamRef = useRef<MediaStream | null>(null);

  useEffect(() => {
    let cancelled = false;

    async function startCamera() {
      try {
        const stream = await navigator.mediaDevices.getUserMedia({
          video: { facingMode: "environment" },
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
      }
    }

    startCamera();

    return () => {
      cancelled = true;
      streamRef.current?.getTracks().forEach((track) => track.stop());
      streamRef.current = null;
    };
  }, []);

  useEffect(() => {
    if (paused) return;

    const interval = setInterval(() => {
      captureFrame();
    }, intervalMs);

    return () => clearInterval(interval);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [paused, intervalMs]);

  function captureFrame() {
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

  return (
    <div className="rounded-xl overflow-hidden shadow-lg bg-black">
      <video
        ref={videoRef}
        className="w-full h-auto"
        muted
        playsInline
      />
      <canvas ref={canvasRef} className="hidden" />
    </div>
  );
}