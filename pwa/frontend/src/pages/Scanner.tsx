import { useEffect, useRef, useState } from "react";
import { useNavigate } from "react-router-dom";

import CameraScanner from "../components/scanner/CameraScanner";
import ErrorCard from "../components/common/ErrorCard";
import { useScanner } from "../hooks/useScanner";

const NO_QR_TIMEOUT_MS = 60_000;

export default function Scanner() {
  const { loading, error, scan } = useScanner();
  const navigate = useNavigate();

  const scanStartRef = useRef<number>(Date.now());
  const hasNavigatedRef = useRef<boolean>(false);
  const [secondsRemaining, setSecondsRemaining] = useState<number>(
    Math.ceil(NO_QR_TIMEOUT_MS / 1000)
  );

  useEffect(() => {
    scanStartRef.current = Date.now();
    hasNavigatedRef.current = false;

    const timer = setInterval(() => {
      const elapsed = Date.now() - scanStartRef.current;
      const remaining = Math.max(
        0,
        Math.ceil((NO_QR_TIMEOUT_MS - elapsed) / 1000)
      );
      setSecondsRemaining(remaining);
    }, 500);

    return () => clearInterval(timer);
  }, []);

  const handleCapture = async (file: File) => {
    if (hasNavigatedRef.current) return;

    const result = await scan(file);
    if (!result || hasNavigatedRef.current) return;

    const elapsed = Date.now() - scanStartRef.current;

    // Show the report immediately as soon as a QR code is detected.
    if (result.verdict !== "no_qr_found") {
      hasNavigatedRef.current = true;
      navigate("/results", { state: { result } });
      return;
    }

    // Only report "no QR detected" after waiting at least 60 seconds.
    if (elapsed >= NO_QR_TIMEOUT_MS) {
      hasNavigatedRef.current = true;
      navigate("/results", { state: { result } });
    }
  };

  return (
    <div className="min-h-screen bg-gray-100 py-10 px-6">
      <div className="max-w-5xl mx-auto">
        <h1 className="text-4xl font-bold text-center mb-3">
          QR Code Scanner
        </h1>

        <p className="text-center text-gray-500 mb-10">
          Point your camera at a QR code to check if it is safe.
        </p>

        <div className="bg-white rounded-3xl shadow-xl p-8">
          <div className="border-4 border-dashed border-blue-500 rounded-3xl p-5">
            <CameraScanner
              onCapture={handleCapture}
              paused={loading || hasNavigatedRef.current}
            />
          </div>

          <div className="mt-4 flex items-center justify-center gap-2 text-sm text-gray-600">
            <span className="inline-block h-2.5 w-2.5 rounded-full bg-blue-500 animate-pulse" />
            <span>
              {loading ? "Analyzing frame..." : "Scanning for QR code..."} (
              {secondsRemaining}s remaining before timeout)
            </span>
          </div>

          {error && <ErrorCard message={error} />}
        </div>
      </div>
    </div>
  );
}
