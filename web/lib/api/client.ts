import { useAuthSession } from "@/lib/auth/session";

export class ApiError extends Error {
  constructor(
    message: string,
    readonly status?: number,
  ) {
    super(message);
    this.name = "ApiError";
  }
}

export const API_BASE_URL =
  process.env.NEXT_PUBLIC_API_URL?.replace(/\/$/, "") ??
  "http://localhost:8000";

/** Fetch with the access key attached; a non-2xx answer becomes an ApiError with the server's message. */
export async function apiResponse(
  path: string,
  init?: RequestInit,
): Promise<Response> {
  let response: Response;
  const headers = new Headers(init?.headers);
  const isFormData =
    typeof FormData !== "undefined" && init?.body instanceof FormData;
  if (!isFormData && !headers.has("Content-Type")) {
    headers.set("Content-Type", "application/json");
  }
  const apiKey = useAuthSession.getState().apiKey;
  if (apiKey) headers.set("Authorization", `Bearer ${apiKey}`);

  try {
    response = await fetch(`${API_BASE_URL}${path}`, {
      ...init,
      headers,
    });
  } catch {
    throw new ApiError(
      "Không thể kết nối tới backend. Hãy kiểm tra FastAPI đang chạy.",
    );
  }

  if (!response.ok) {
    let message = `Yêu cầu thất bại (${response.status}).`;
    try {
      const body = (await response.json()) as { detail?: string };
      if (body.detail) message = body.detail;
    } catch {
      // Keep the normalized fallback message.
    }
    if (response.status === 401) useAuthSession.getState().reject();
    throw new ApiError(message, response.status);
  }

  return response;
}

export async function apiRequest<T>(
  path: string,
  init?: RequestInit,
): Promise<T> {
  const response = await apiResponse(path, init);
  return (await response.json()) as T;
}
