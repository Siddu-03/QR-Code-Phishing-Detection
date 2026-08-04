import { useCallback, useState } from "react";
import { scanImage } from "../services/scanner";
import type { ScanResponse } from "../types/api";

interface UseScannerResult {
  loading: boolean;
  error: string | null;
  scan: (file: File) => Promise<ScanResponse | null>;
}

/**
 * Thin state wrapper around scanImage(). Owns loading/error state only -
 * it does not navigate anywhere and does not know about routes. Pages
 * (Upload.tsx, Scanner.tsx) decide what to do with the ScanResponse.
 */
export function useScanner(): UseScannerResult {
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const scan = useCallback(async (file: File) => {
    setLoading(true);
    setError(null);

    try {
      const result = await scanImage(file);
      return result;
    } catch (err) {
      setError(extractErrorMessage(err));
      return null;
    } finally {
      setLoading(false);
    }
  }, []);

  return { loading, error, scan };
}

function extractErrorMessage(err: unknown): string {
  if (typeof err === "object" && err !== null && "response" in err) {
    const response = (err as { response?: { data?: { detail?: string } } })
      .response;
    if (response?.data?.detail) {
      return response.data.detail;
    }
  }
  if (err instanceof Error) {
    return err.message;
  }
  return "Unable to scan QR code. Please try again.";
}