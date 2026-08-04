import { useState } from "react";
import { useLocation, useNavigate, Link } from "react-router-dom";
import {
  FaCheckCircle,
  FaExclamationTriangle,
  FaTimesCircle,
  FaQuestionCircle,
  FaFilePdf,
  FaFileCode,
  FaHome,
} from "react-icons/fa";

import type { ScanResponse, Verdict } from "../types/api";
import { downloadReport, generateReport } from "../services/scanner";
import Loader from "../components/common/Loader";
import ErrorCard from "../components/common/ErrorCard";

interface LocationState {
  result?: ScanResponse;
}

export default function Results() {
  const location = useLocation();
  const navigate = useNavigate();
  const result = (location.state as LocationState | null)?.result;

  const [downloading, setDownloading] = useState<"pdf" | "json" | null>(null);
  const [downloadError, setDownloadError] = useState<string | null>(null);

  if (!result) {
    return (
      <div className="min-h-screen bg-gray-100 flex items-center justify-center px-6">
        <div className="bg-white rounded-3xl shadow-xl p-10 max-w-lg text-center">
          <h1 className="text-2xl font-bold mb-3">No scan result to show</h1>
          <p className="text-gray-500 mb-6">
            Scan results only appear here right after a scan. Upload an
            image or use the live scanner to get started.
          </p>
          <Link
            to="/"
            className="inline-flex items-center gap-2 bg-blue-600 hover:bg-blue-700 text-white px-6 py-3 rounded-xl"
          >
            <FaHome /> Back to Home
          </Link>
        </div>
      </div>
    );
  }

  const handleDownloadPdf = async () => {
    setDownloadError(null);
    setDownloading("pdf");
    try {
      await generateReport(result.scan_id, "pdf");
      const blob = await downloadReport(result.scan_id, "pdf");
      triggerBlobDownload(blob, `qr_shield_report_${result.scan_id}.pdf`);
    } catch (err) {
      setDownloadError("Unable to generate or download the PDF report.");
      console.error(err);
    } finally {
      setDownloading(null);
    }
  };

  const handleDownloadJson = () => {
    // The full ScanResponse is already available client-side from the
    // /scan call - no need to hit the network again for this one.
    const blob = new Blob([JSON.stringify(result, null, 2)], {
      type: "application/json",
    });
    triggerBlobDownload(blob, `qr_shield_report_${result.scan_id}.json`);
  };

  return (
    <div className="min-h-screen bg-gray-100 py-10 px-6">
      <div className="max-w-4xl mx-auto space-y-6">
        <VerdictBanner result={result} />

        <Section title="QR Information">
          <Row label="Decoded" value={result.qr.decoded ? "Yes" : "No"} />
          <Row label="Data" value={result.qr.data ?? "—"} mono />
          <Row label="QR Type" value={result.qr.qr_type ?? "—"} />
          <Row
            label="Bounding Box"
            value={
              result.qr.bounding_box
                ? JSON.stringify(result.qr.bounding_box)
                : "—"
            }
            mono
          />
        </Section>

        <Section title="Tamper Analysis">
          <Row
            label="Tampered"
            value={result.tamper.is_tampered ? "Yes" : "No"}
          />
          <Row
            label="Confidence"
            value={formatPercent(result.tamper.confidence)}
          />
          <Row label="Threshold" value={formatPercent(result.tamper.threshold)} />
          <Row
            label="Detectors"
            value={
              result.tamper.detectors.length
                ? result.tamper.detectors
                    .map(
                      (d) =>
                        `${d.name} (raw ${d.raw_score.toFixed(2)}, weight ${d.weight.toFixed(2)}, weighted ${d.weighted_score.toFixed(2)})`
                    )
                    .join("; ")
                : "—"
            }
          />
          <Row
            label="Reasons"
            value={
              result.tamper.reasons.length
                ? result.tamper.reasons.join("; ")
                : "None"
            }
          />
        </Section>

        <Section title="URL Analysis">
          <Row label="Analyzed" value={result.url_analysis.analyzed ? "Yes" : "No"} />
          <Row label="URL" value={result.url_analysis.url ?? "—"} mono />
          <Row
            label="Suspicious"
            value={
              result.url_analysis.is_suspicious === null
                ? "—"
                : result.url_analysis.is_suspicious
                ? "Yes"
                : "No"
            }
          />
          <Row
            label="Reasons"
            value={
              result.url_analysis.reasons.length
                ? result.url_analysis.reasons.join("; ")
                : "None"
            }
          />
        </Section>

        <Section title="Risk Assessment">
          <Row
            label="Risk Level"
            value={result.risk_assessment.risk_level ?? "—"}
          />
          <Row
            label="Score"
            value={
              result.risk_assessment.score !== null
                ? formatPercent(result.risk_assessment.score)
                : "—"
            }
          />
          <Row
            label="Recommendation"
            value={result.risk_assessment.recommendation ?? "—"}
          />
        </Section>

        <Section title="Final Verdict">
          <Row label="Verdict" value={formatVerdict(result.verdict)} />
          <Row label="Confidence" value={formatPercent(result.confidence)} />
          <Row label="Recommendation" value={result.recommendation ?? "—"} />
        </Section>

        <Section title="Processing Times">
          <Row
            label="QR Detection"
            value={formatMs(result.processing_times.qr_detection_ms)}
          />
          <Row
            label="Tamper"
            value={formatMs(result.processing_times.tamper_analysis_ms)}
          />
          <Row
            label="URL"
            value={formatMs(result.processing_times.url_analysis_ms)}
          />
          <Row
            label="Risk"
            value={formatMs(result.processing_times.risk_assessment_ms)}
          />
          <Row
            label="Total"
            value={formatMs(result.processing_times.total_ms)}
          />
        </Section>

        {downloadError && <ErrorCard message={downloadError} />}
        {downloading && <Loader />}

        <div className="flex flex-wrap gap-4 justify-center pt-2 pb-10">
          <button
            onClick={handleDownloadPdf}
            disabled={downloading !== null}
            className="inline-flex items-center gap-2 bg-red-600 hover:bg-red-700 disabled:opacity-50 text-white px-6 py-3 rounded-xl transition"
          >
            <FaFilePdf /> Download PDF
          </button>

          <button
            onClick={handleDownloadJson}
            disabled={downloading !== null}
            className="inline-flex items-center gap-2 bg-slate-700 hover:bg-slate-800 disabled:opacity-50 text-white px-6 py-3 rounded-xl transition"
          >
            <FaFileCode /> Download JSON
          </button>

          <button
            onClick={() => navigate("/")}
            className="inline-flex items-center gap-2 bg-blue-600 hover:bg-blue-700 text-white px-6 py-3 rounded-xl transition"
          >
            <FaHome /> Back to Home
          </button>
        </div>
      </div>
    </div>
  );
}

// ---------------------------------------------------------------------------
// Presentational helpers (kept local to Results - promote to
// components/common only if another page needs the same layout).
// ---------------------------------------------------------------------------

function VerdictBanner({ result }: { result: ScanResponse }) {
  const { icon, bg, text } = verdictStyle(result.verdict);

  return (
    <div className={`rounded-3xl shadow-xl p-8 flex items-center gap-4 ${bg}`}>
      <div className="text-4xl">{icon}</div>
      <div>
        <h1 className={`text-3xl font-bold ${text}`}>
          {formatVerdict(result.verdict)}
        </h1>
        <p className="text-gray-600 mt-1">
          {result.filename} · {new Date(result.scanned_at).toLocaleString()}
        </p>
      </div>
    </div>
  );
}

function Section({
  title,
  children,
}: {
  title: string;
  children: React.ReactNode;
}) {
  return (
    <div className="bg-white rounded-2xl shadow-lg p-6">
      <h2 className="text-xl font-semibold mb-4 pb-2 border-b">{title}</h2>
      <div className="space-y-2">{children}</div>
    </div>
  );
}

function Row({
  label,
  value,
  mono = false,
}: {
  label: string;
  value: string;
  mono?: boolean;
}) {
  return (
    <div className="flex flex-col sm:flex-row sm:justify-between sm:items-start gap-1 py-1">
      <span className="text-gray-500 font-medium shrink-0 sm:w-48">
        {label}
      </span>
      <span
        className={`text-gray-800 break-all text-right sm:text-left ${
          mono ? "font-mono text-sm" : ""
        }`}
      >
        {value}
      </span>
    </div>
  );
}

// ---------------------------------------------------------------------------
// Formatting utilities
// ---------------------------------------------------------------------------

function formatPercent(value: number): string {
  return `${(value * 100).toFixed(1)}%`;
}

function formatMs(value: number | null): string {
  if (value === null) return "—";
  return `${value.toFixed(1)} ms`;
}

function formatVerdict(verdict: Verdict): string {
  return verdict
    .split("_")
    .map((w) => w.charAt(0).toUpperCase() + w.slice(1))
    .join(" ");
}

function verdictStyle(verdict: Verdict) {
  switch (verdict) {
    case "safe":
      return {
        icon: <FaCheckCircle className="text-green-600" />,
        bg: "bg-green-50",
        text: "text-green-700",
      };
    case "suspicious":
      return {
        icon: <FaExclamationTriangle className="text-yellow-600" />,
        bg: "bg-yellow-50",
        text: "text-yellow-700",
      };
    case "tampered":
      return {
        icon: <FaTimesCircle className="text-red-600" />,
        bg: "bg-red-50",
        text: "text-red-700",
      };
    default:
      return {
        icon: <FaQuestionCircle className="text-gray-500" />,
        bg: "bg-gray-50",
        text: "text-gray-700",
      };
  }
}

function triggerBlobDownload(blob: Blob, filename: string) {
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = filename;
  document.body.appendChild(link);
  link.click();
  document.body.removeChild(link);
  URL.revokeObjectURL(url);
}