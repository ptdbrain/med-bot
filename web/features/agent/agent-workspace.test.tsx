import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, expect, it, vi } from "vitest";
import { AgentWorkspace } from "./agent-workspace";
import { agentApi, type AgentResponse } from "@/lib/api/agent";
vi.mock("@/lib/api/agent", () => ({ agentApi: { get: vi.fn(), run: vi.fn(), propose: vi.fn(), confirm: vi.fn(), resume: vi.fn(), cancel: vi.fn() } }));
afterEach(() => { cleanup(); sessionStorage.clear(); vi.clearAllMocks(); });
const response = { answer: "Verified educational answer", sources: [], verification_method: "exact-span", trace: { trace_id: "trace-1", version: 1, status: "completed", plan: null, tool_results: [], evidence_ids: [], budget: {}, errors: [], step_count: 0, tool_call_count: 0 } } as unknown as AgentResponse;
it("renders the verified answer and persists only its trace ID", async () => {
  vi.mocked(agentApi.run).mockResolvedValue(response);
  render(<AgentWorkspace />);
  fireEvent.change(screen.getByLabelText("Nhiệm vụ học tập"), { target: { value: "Explain evidence" } });
  fireEvent.click(screen.getByRole("button", { name: "Chạy agent" }));
  expect(await screen.findByText("Verified educational answer")).toBeInTheDocument();
  expect(sessionStorage.getItem("medtutor-agent-trace")).toBe("trace-1");
});
it("shows disabled external execution and sends explicit denial without persisting tokens", async () => {
  vi.mocked(agentApi.get).mockResolvedValue({ ...response, trace: { ...response.trace, status: "awaiting_confirmation" }, pending_action: { action_id: "a", kind: "ingest_url", url: "https://example.org", reason: "New source", scope: "library", expires_at: 2000000000, enabled: false, plan_hash: "hash", confirmation_token: "secret" } });
  vi.mocked(agentApi.confirm).mockResolvedValue(response);
  sessionStorage.setItem("medtutor-agent-trace", "trace-1");
  render(<AgentWorkspace />);
  expect(await screen.findByText(/Thực thi nguồn ngoài đang tắt/)).toBeInTheDocument();
  expect(screen.getByRole("button", { name: "Xác nhận nhập nguồn" })).toBeDisabled();
  fireEvent.click(screen.getByRole("button", { name: "Từ chối" }));
  await waitFor(() => expect(agentApi.confirm).toHaveBeenCalledWith("trace-1", { token: "secret", plan_hash: "hash", approve: false }));
  expect(JSON.stringify(sessionStorage)).not.toContain("secret");
});
it("retries a failed run with the same idempotency key", async () => {
  vi.mocked(agentApi.run).mockRejectedValueOnce(new Error("offline")).mockResolvedValueOnce(response);
  render(<AgentWorkspace />);
  fireEvent.change(screen.getByLabelText("Nhiệm vụ học tập"), { target: { value: "Study" } });
  fireEvent.click(screen.getByRole("button", { name: "Chạy agent" }));
  fireEvent.click(await screen.findByRole("button", { name: "Thử lại cùng yêu cầu" }));
  await screen.findByText("Verified educational answer");
  expect(vi.mocked(agentApi.run).mock.calls[0][0].idempotency_key).toBe(vi.mocked(agentApi.run).mock.calls[1][0].idempotency_key);
});
it("loads and resumes an interrupted trace without displaying tool observation drafts", async () => {
  vi.mocked(agentApi.get).mockResolvedValue({ ...response, trace: { ...response.trace, status: "interrupted", tool_results: [{ step_id: "s", tool_name: "retrieve", ok: true, source_ids: ["proof-1"], error_code: null, duration_ms: 2, observation: { draft: "PRIVATE DRAFT" } } as AgentResponse["trace"]["tool_results"][number]] } });
  vi.mocked(agentApi.resume).mockResolvedValue(response);
  render(<AgentWorkspace />);
  fireEvent.change(screen.getByLabelText("Trace ID"), { target: { value: "trace-1" } });
  fireEvent.click(screen.getByRole("button", { name: "Tải trace" }));
  fireEvent.click(await screen.findByRole("button", { name: "Tiếp tục" }));
  await waitFor(() => expect(agentApi.resume).toHaveBeenCalledWith("trace-1"));
  expect(screen.queryByText("PRIVATE DRAFT")).not.toBeInTheDocument();
});
it("reports an expired trace and removes its stored identifier", async () => {
  const { ApiError } = await import("@/lib/api/client");
  vi.mocked(agentApi.get).mockRejectedValue(new ApiError("expired", 404));
  sessionStorage.setItem("medtutor-agent-trace", "expired-trace");
  render(<AgentWorkspace />);
  expect(await screen.findByRole("alert")).toHaveTextContent("Trace không tồn tại hoặc đã hết hạn");
  expect(sessionStorage.getItem("medtutor-agent-trace")).toBeNull();
});
it("requires reloading on a conflicting resume", async () => {
  const { ApiError } = await import("@/lib/api/client");
  vi.mocked(agentApi.get).mockResolvedValue({ ...response, trace: { ...response.trace, status: "interrupted" } });
  vi.mocked(agentApi.resume).mockRejectedValue(new ApiError("leased", 409));
  sessionStorage.setItem("medtutor-agent-trace", "trace-1");
  render(<AgentWorkspace />);
  fireEvent.click(await screen.findByRole("button", { name: "Tiếp tục" }));
  expect(await screen.findByRole("alert")).toHaveTextContent("Tải lại trace");
  expect(screen.queryByRole("button", { name: "Thử lại cùng yêu cầu" })).not.toBeInTheDocument();
});
it("polls a running trace and stops on completion", async () => {
  vi.mocked(agentApi.get).mockResolvedValueOnce({ ...response, answer: "", trace: { ...response.trace, status: "running" } }).mockResolvedValueOnce(response);
  sessionStorage.setItem("medtutor-agent-trace", "trace-1");
  render(<AgentWorkspace />);
  expect(await screen.findByText("Trạng thái: running")).toBeInTheDocument();
  expect(await screen.findByText("Trạng thái: completed", {}, { timeout: 4000 })).toBeInTheDocument();
  expect(agentApi.get).toHaveBeenCalledTimes(2);
});
it("cancels an interrupted task explicitly", async () => {
  vi.mocked(agentApi.get).mockResolvedValue({ ...response, trace: { ...response.trace, status: "interrupted" } });
  vi.mocked(agentApi.cancel).mockResolvedValue({ ...response, trace: { ...response.trace, status: "cancelled" } });
  sessionStorage.setItem("medtutor-agent-trace", "trace-1");
  render(<AgentWorkspace />);
  fireEvent.click(await screen.findByRole("button", { name: "Hủy nhiệm vụ" }));
  expect(await screen.findByText("Trạng thái: cancelled")).toBeInTheDocument();
  expect(agentApi.cancel).toHaveBeenCalledWith("trace-1");
});
