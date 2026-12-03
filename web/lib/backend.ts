// The FastAPI service is private: only these route handlers reach it, through
// the Vercel Services binding (DRISE_API_URL). Locally, point it at uvicorn.
export function backendUrl(path: string): URL {
  const base = process.env.DRISE_API_URL ?? "http://127.0.0.1:8000";
  return new URL(path, base.endsWith("/") ? base : `${base}/`);
}

// Vercel caps a function's request body at 4.5 MB.
export const MAX_UPLOAD_BYTES = 4 * 1024 * 1024;
export const ACCEPTED_TYPES = ["image/png", "image/jpeg", "image/tiff", "application/pdf"];
