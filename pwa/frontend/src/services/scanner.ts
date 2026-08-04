import api from "./api";
import type {
  HealthResponse,
  HistoryResponse,
  ReportFormat,
  ReportResponse,
  ScanResponse,
} from "../types/api";

/**
 * The ONE function that talks to POST /api/v1/scan.
 *
 * Both the Upload page and the live Camera Scanner call this exact
 * function with a File - there is no second/alternate scan path and
 * no JSON qr_data request anywhere in the app. Always multipart.
 */
export async function scanImage(file: File): Promise<ScanResponse> {
  const formData = new FormData();
  formData.append("file", file, file.name || "upload.png");

  const { data } = await api.post<ScanResponse>("/scan", formData);
  return data;
}

/** GET /api/v1/history */
export async function getHistory(params?: {
  limit?: number;
  offset?: number;
  tamperedOnly?: boolean;
}): Promise<HistoryResponse> {
  const { data } = await api.get<HistoryResponse>("/history", {
    params: {
      limit: params?.limit,
      offset: params?.offset,
      tampered_only: params?.tamperedOnly,
    },
  });
  return data;
}

/** POST /api/v1/report - kicks off report generation for a completed scan. */
export async function generateReport(
  scanId: string,
  format: ReportFormat = "pdf"
): Promise<ReportResponse> {
  const { data } = await api.post<ReportResponse>("/report", {
    scan_id: scanId,
    format,
  });
  return data;
}

/**
 * GET /api/v1/report/{scan_id}/download - fetches the generated file as
 * a Blob so the caller can trigger a browser download.
 */
export async function downloadReport(
  scanId: string,
  format: ReportFormat = "pdf"
): Promise<Blob> {
  const { data } = await api.get(`/report/${scanId}/download`, {
    params: { format },
    responseType: "blob",
  });
  return data;
}

/** GET /api/v1/health */
export async function getHealth(): Promise<HealthResponse> {
  const { data } = await api.get<HealthResponse>("/health");
  return data;
}