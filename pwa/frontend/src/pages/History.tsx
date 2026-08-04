import { useEffect, useState } from "react";

import RiskBadge from "../components/common/RiskBadge";
import { getHistory } from "../services/scanner";
import type { ScanHistoryItem, Verdict } from "../types/api";

function verdictToRisk(verdict: Verdict): "Safe" | "Suspicious" | "Danger" {
  switch (verdict) {
    case "safe":
      return "Safe";
    case "tampered":
      return "Danger";
    case "suspicious":
    case "no_qr_found":
    default:
      return "Suspicious";
  }
}

export default function History() {
  const [items, setItems] = useState<ScanHistoryItem[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let cancelled = false;

    async function fetchHistory() {
      setLoading(true);
      setError(null);
      try {
        const response = await getHistory();
        if (!cancelled) {
          setItems(response.items);
        }
      } catch (err) {
        if (!cancelled) {
          setError("Unable to load scan history. Please try again.");
          console.error(err);
        }
      } finally {
        if (!cancelled) {
          setLoading(false);
        }
      }
    }

    fetchHistory();

    return () => {
      cancelled = true;
    };
  }, []);

  return (
    <div className="max-w-5xl mx-auto py-10 px-6">
      <h1 className="text-4xl font-bold mb-8">Scan History</h1>

      {loading && <p className="text-gray-500">Loading scan history...</p>}

      {error && <p className="text-red-600">{error}</p>}

      {!loading && !error && items.length === 0 && (
        <p className="text-gray-500">No scan history available.</p>
      )}

      {!loading && !error && items.length > 0 && (
        <div className="space-y-4">
          {items.map((item) => (
            <div
              key={item.scan_id}
              className="bg-white shadow rounded-xl p-5 flex justify-between items-center"
            >
              <div>
                <p className="font-semibold break-all">{item.filename}</p>
                <p className="text-gray-500 text-sm">
                  {new Date(item.scanned_at).toLocaleString()}
                </p>
                <p className="text-gray-500 text-sm">
                  Confidence: {(item.confidence * 100).toFixed(1)}%
                </p>
              </div>

              <RiskBadge risk={verdictToRisk(item.verdict)} />
            </div>
          ))}
        </div>
      )}
    </div>
  );
}