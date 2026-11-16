import { apiRequest } from "@/lib/api/client";

export interface HealthResponse {
  status: string;
  // Only administrators (or a backend without keys) receive the index details.
  service?: string;
  chunks_indexed?: number;
}

export function getHealth() {
  return apiRequest<HealthResponse>("/health");
}
