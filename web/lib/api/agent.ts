import { apiRequest } from "./client";
import type { ChatSource } from "./chat";
export type AgentStatus = "planned" | "running" | "interrupted" | "awaiting_confirmation" | "completed" | "blocked" | "failed" | "cancelled";
export interface AgentRequest { question: string; idempotency_key: string; max_steps?: number; max_tool_calls?: number; max_context_tokens?: number }
export interface AgentResponse {
  answer: string; sources: ChatSource[]; safety_warning: string | null; verification_method: string;
  trace: { trace_id: string; version: number; status: AgentStatus; plan: { goal: string; steps: { id: string; tool: string; purpose: string; depends_on: string[] }[] } | null; tool_results: { step_id: string; tool_name: string | null; ok: boolean; source_ids: string[]; error_code: string | null; duration_ms: number }[]; evidence_ids: string[]; budget: Record<string, number>; errors: string[]; step_count: number; tool_call_count: number; completed_step_ids?: string[]; current_step_id?: string | null; expires_at?: number };
  pending_action?: { action_id: string; kind: "ingest_url"; url: string; reason: string; scope: string; plan_hash: string; expires_at: number; confirmation_token: string; enabled: boolean } | null;
}
const path = (id: string) => `/agent/${encodeURIComponent(id)}`;
const post = <T,>(url: string, body?: unknown) => apiRequest<T>(url, { method: "POST", ...(body === undefined ? {} : { body: JSON.stringify(body) }) });
export const agentApi = {
  run: (request: AgentRequest) => post<AgentResponse>("/agent/run", request),
  get: (id: string) => apiRequest<AgentResponse>(path(id)),
  resume: (id: string) => post<AgentResponse>(`${path(id)}/resume`),
  cancel: (id: string) => post<AgentResponse>(`${path(id)}/cancel`),
  propose: (url: string, request: AgentRequest) => post<AgentResponse>("/agent/source-proposals", { url, request }),
  confirm: (id: string, body: { token: string; plan_hash: string; approve: boolean }) => post<AgentResponse>(`${path(id)}/confirm`, body),
};
