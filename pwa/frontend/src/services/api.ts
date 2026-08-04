import axios from "axios";

const baseURL = import.meta.env.VITE_API_URL;
const apiKey = import.meta.env.VITE_API_KEY;

if (!baseURL) {
  // Fail loudly in dev rather than silently hitting the wrong host.
  // eslint-disable-next-line no-console
  console.error(
    "VITE_API_URL is not set. Create a .env file with VITE_API_URL and VITE_API_KEY."
  );
}

/**
 * Single Axios instance for the whole app. Every request to the QR
 * Shield backend must go through this instance so the base URL and
 * X-API-Key header are applied consistently.
 *
 * Deliberately NOT setting a default "Content-Type" header here:
 * - JSON requests (e.g. POST /report) get it automatically from Axios.
 * - multipart/form-data requests (POST /scan) need Axios to set the
 *   Content-Type itself, including the multipart boundary. A hardcoded
 *   "application/json" default would break file uploads.
 */
const api = axios.create({
  baseURL,
  timeout: 30000,
});

api.interceptors.request.use((config) => {
  if (apiKey) {
    config.headers["X-API-Key"] = apiKey;
  }
  return config;
});

export default api;