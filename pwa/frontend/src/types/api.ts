/**
 * TypeScript mirror of the backend's Pydantic response schemas
 * (app/schemas/response.py). Keep this file in 1:1 sync with the
 * backend - do not add, rename, or remove fields speculatively.
 */

// ---------------------------------------------------------------------------
// Shared primitives
// ---------------------------------------------------------------------------

/** ScanResponse.verdict is one of these four values. */
export type Verdict = "safe" | "suspicious" | "tampered" | "no_qr_found";

/** RiskAssessmentResult.risk_level, e.g. "low" | "medium" | "high" | "critical". */
export type RiskLevel = string;

// ---------------------------------------------------------------------------
// GET /api/v1/health
// ---------------------------------------------------------------------------

export interface HealthResponse {
  status: string;
  app_name: string;
  version: string;
  environment: string;
  timestamp: string;
}

// ---------------------------------------------------------------------------
// POST /api/v1/scan
// ---------------------------------------------------------------------------

export interface QRDecodeResult {
  decoded: boolean;
  data: string | null;
  qr_type: string | null;
  bounding_box: number[][] | null;
}

export interface DetectorScore {
  name: string;
  raw_score: number;
  weight: number;
  weighted_score: number;
}

export interface TamperResult {
  is_tampered: boolean;
  confidence: number;
  threshold: number;
  detectors: DetectorScore[];
  reasons: string[];
  engine: string;
}

export interface URLAnalysisResult {
  analyzed: boolean;
  url: string | null;
  is_suspicious: boolean | null;
  reasons: string[];
}

export interface RiskAssessmentResult {
  assessed: boolean;
  risk_level: RiskLevel | null;
  score: number | null;
  recommendation: string | null;
}

export interface ProcessingTimes {
  qr_detection_ms: number | null;
  tamper_analysis_ms: number | null;
  url_analysis_ms: number | null;
  risk_assessment_ms: number | null;
  report_generation_ms: number | null;
  total_ms: number | null;
}

export interface ScanResponse {
  scan_id: string;
  filename: string;
  scanned_at: string;
  qr: QRDecodeResult;
  tamper: TamperResult;
  url_analysis: URLAnalysisResult;
  risk_assessment: RiskAssessmentResult;
  verdict: Verdict;
  recommendation: string | null;
  confidence: number;
  processing_times: ProcessingTimes;
}

// ---------------------------------------------------------------------------
// GET /api/v1/history
// ---------------------------------------------------------------------------

export interface ScanHistoryItem {
  scan_id: string;
  filename: string;
  scanned_at: string;
  verdict: Verdict;
  confidence: number;
}

export interface HistoryResponse {
  total: number;
  limit: number;
  offset: number;
  items: ScanHistoryItem[];
}

// ---------------------------------------------------------------------------
// POST /api/v1/report, GET /api/v1/report/{scan_id}/download
// ---------------------------------------------------------------------------

export type ReportFormat = "pdf" | "json";

export interface ReportRequest {
  scan_id: string;
  format: ReportFormat;
}

export interface ReportResponse {
  scan_id: string;
  report_url: string;
  generated_at: string;
}

// ---------------------------------------------------------------------------
// Errors
// ---------------------------------------------------------------------------

export interface ErrorResponse {
  detail: string;
  error_code: string | null;
}