"use client";
import { useCallback, useEffect, useRef, useState, type FormEvent } from "react";
import { agentApi, type AgentRequest, type AgentResponse } from "@/lib/api/agent";
import { ApiError } from "@/lib/api/client";
const STORAGE_KEY = "medtutor-agent-trace";
const DISCLAIMER = "Thông tin chỉ phục vụ học tập/tham khảo, không thay thế tư vấn của bác sĩ.";
export function AgentWorkspace() {
  const [now, setNow] = useState(() => Date.now());
  const [question, setQuestion] = useState("");
  const [url, setUrl] = useState("");
  const [traceId, setTraceId] = useState("");
  const [response, setResponse] = useState<AgentResponse | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [retry, setRetry] = useState<(() => Promise<AgentResponse>) | null>(null);
  const sequence = useRef(0);
  const accept = useCallback((next: AgentResponse) => {
    setResponse(current => current?.trace.trace_id === next.trace.trace_id && current.trace.version > next.trace.version ? current : next);
    setTraceId(next.trace.trace_id);
    try { sessionStorage.setItem(STORAGE_KEY, next.trace.trace_id); } catch { /* Storage may be unavailable. */ }
  }, []);
  const execute = useCallback(async (action: () => Promise<AgentResponse>, retryable = false) => {
    const requestSequence = ++sequence.current;
    setBusy(true); setError(""); setRetry(null);
    try { const next = await action(); if (requestSequence === sequence.current) accept(next); }
    catch (err) {
      if (requestSequence !== sequence.current) return;
      const status = err instanceof ApiError ? err.status : undefined;
      setError(status === 404 ? "Trace không tồn tại hoặc đã hết hạn. Hãy bắt đầu nhiệm vụ mới." : status === 409 ? "Trạng thái đã thay đổi hoặc agent đang chạy. Tải lại trace trước khi thao tác tiếp." : err instanceof Error ? err.message : "Yêu cầu thất bại.");
      if (status === 404) { setResponse(null); try { sessionStorage.removeItem(STORAGE_KEY); } catch {} }
      if (retryable && (status === undefined || status >= 500)) setRetry(() => action);
    } finally { if (requestSequence === sequence.current) setBusy(false); }
  }, [accept]);
  useEffect(() => {
    let saved: string | null = null;
    try { saved = sessionStorage.getItem(STORAGE_KEY); } catch {}
    const timer = setTimeout(() => { if (saved) void execute(() => agentApi.get(saved!)); }, 0);
    return () => clearTimeout(timer);
  }, [execute]);
  const status = response?.trace.status;
  useEffect(() => {
    if (!response || !["planned", "running"].includes(response.trace.status) || busy || error) return;
    const id = response.trace.trace_id;
    const timer = setTimeout(() => void execute(() => agentApi.get(id)), 2000);
    return () => clearTimeout(timer);
  }, [response, busy, error, execute]);
  function submit(event: FormEvent, proposal: boolean) {
    event.preventDefault();
    if (!question.trim()) return;
    const request: AgentRequest = { question: question.trim(), idempotency_key: crypto.randomUUID(), max_steps: 4, max_tool_calls: 8, max_context_tokens: 6000 };
    const sourceUrl = url.trim();
    void execute(() => proposal ? agentApi.propose(sourceUrl, request) : agentApi.run(request), true);
  }
  const pending = response?.pending_action;
  useEffect(() => {
    if (!pending) return;
    const timer = setInterval(() => setNow(Date.now()), 1000);
    return () => clearInterval(timer);
  }, [pending]);
  const expired = pending ? pending.expires_at * 1000 <= now : false;
  return <main className="workspace-page">
    <header className="page-header"><div><div className="eyebrow">Study agent</div><h1>Không gian agent</h1><p>Nhiệm vụ học tập, kế hoạch và bằng chứng có thể kiểm tra.</p></div></header>
    <p>{DISCLAIMER}</p>
    <section className="source-picker"><h2>Nhiệm vụ mới</h2><form className="ingest-form" onSubmit={event => submit(event, false)}>
      <label className="field">Nhiệm vụ học tập<textarea required maxLength={20000} value={question} onChange={event => { setQuestion(event.target.value); setRetry(null); }} /></label>
      <p>Giới hạn: 4 bước · 8 lần gọi công cụ · 6000 đơn vị ngữ cảnh. Ngữ cảnh được tính bảo thủ theo byte UTF-8, không phải số token chính xác của nhà cung cấp.</p>
      <button className="button button--primary" disabled={busy || !question.trim()}>Chạy agent</button>
    </form></section>
    <section className="source-picker"><h2>Đề xuất nguồn ngoài</h2><p>Đề xuất chỉ tạo yêu cầu xem xét. Chỉ nhập nguồn sau khi bạn xác nhận rõ ràng và máy chủ cho phép.</p>
      <form className="ingest-form" onSubmit={event => submit(event, true)}><label className="field">URL nguồn<input type="url" required value={url} onChange={event => { setUrl(event.target.value); setRetry(null); }} /></label><button className="button" disabled={busy || !question.trim()}>Tạo đề xuất nguồn</button></form>
    </section>
    <form className="ingest-form" onSubmit={event => { event.preventDefault(); const id = traceId.trim(); if (id) void execute(() => agentApi.get(id)); }}><label className="field">Trace ID<input required value={traceId} onChange={event => setTraceId(event.target.value)} /></label><button className="button" disabled={busy}>Tải trace</button></form>
    {busy && <p role="status">Đang xử lý…</p>}
    {error && <div className="inline-error" role="alert">{error}</div>}
    {retry && <button className="button" disabled={busy} onClick={() => void execute(retry, true)}>Thử lại cùng yêu cầu</button>}
    {response && <>
      <section className="source-picker" aria-label="Trạng thái agent"><h2>Trạng thái: {status}</h2><p>Trace: {response.trace.trace_id} · Phiên bản {response.trace.version}</p>
        {response.safety_warning && <p role="alert">Cảnh báo: {response.safety_warning}</p>}
        {response.trace.errors.map((item, i) => <p role="alert" key={i}>{item}</p>)}
        {status === "interrupted" && <button className="button" disabled={busy} onClick={() => void execute(() => agentApi.resume(response.trace.trace_id))}>Tiếp tục</button>}
        {status && ["planned", "running", "awaiting_confirmation", "interrupted"].includes(status) && <button className="button" disabled={busy} onClick={() => void execute(() => agentApi.cancel(response.trace.trace_id))}>Hủy nhiệm vụ</button>}
      </section>
      {pending && status === "awaiting_confirmation" && <section className="source-picker" aria-label="Xác nhận nguồn ngoài"><h2>Xem xét nguồn ngoài</h2><dl><dt>URL</dt><dd>{pending.url}</dd><dt>Lý do</dt><dd>{pending.reason}</dd><dt>Phạm vi</dt><dd>{pending.scope}</dd><dt>Hết hạn</dt><dd>{new Date(pending.expires_at * 1000).toLocaleString()}</dd></dl>
        {!pending.enabled && <p>Thực thi nguồn ngoài đang tắt trên máy chủ. Bạn vẫn có thể từ chối đề xuất.</p>}{expired && <p>Đề xuất đã hết hạn; hãy tạo đề xuất mới.</p>}
        <button className="button button--primary" disabled={busy || !pending.enabled || expired} onClick={() => void execute(() => agentApi.confirm(response.trace.trace_id, { token: pending.confirmation_token, plan_hash: pending.plan_hash, approve: true }))}>Xác nhận nhập nguồn</button>
        <button className="button" disabled={busy || expired} onClick={() => void execute(() => agentApi.confirm(response.trace.trace_id, { token: pending.confirmation_token, plan_hash: pending.plan_hash, approve: false }))}>Từ chối</button>
      </section>}
      <section className="source-picker"><h2>Kế hoạch</h2>{response.trace.plan ? <ol>{response.trace.plan.steps.map(step => <li key={step.id}><strong>{step.tool}</strong>: {step.purpose} · {response.trace.completed_step_ids?.includes(step.id) ? "hoàn thành" : response.trace.current_step_id === step.id ? "đang chạy" : "chờ"}{step.depends_on.length > 0 && ` · phụ thuộc ${step.depends_on.join(", ")}`}</li>)}</ol> : <p>Chưa có kế hoạch.</p>}</section>
      <section className="source-picker"><h2>Công cụ và bằng chứng</h2><ul>{response.trace.tool_results.map((tool, index) => <li key={`${tool.step_id}-${index}`}>{tool.tool_name} · {tool.ok ? "thành công" : "thất bại"} · {tool.duration_ms} ms{tool.error_code && ` · ${tool.error_code}`} · nguồn: {tool.source_ids.join(", ") || "không có"}</li>)}</ul><p>ID bằng chứng: {response.trace.evidence_ids.join(", ") || "không có"}</p><ul>{response.sources.map(source => <li key={source.chunk_id}>{source.title} · {source.source_path}{source.page_number != null && ` · trang ${source.page_number}`} · {source.chunk_id}</li>)}</ul></section>
      <section className="source-picker"><h2>Ngân sách</h2><p>Đã thực hiện {response.trace.step_count} bước · {response.trace.tool_call_count} lần gọi công cụ.</p><dl>{Object.entries(response.trace.budget).map(([key, value]) => <div key={key}><dt>{key}</dt><dd>{value}</dd></div>)}</dl></section>
      {response.answer && <section className="source-picker"><h2>Câu trả lời đã kiểm tra</h2><p style={{ whiteSpace: "pre-wrap" }}>{response.answer}</p><p>Phương pháp kiểm tra: {response.verification_method}. Không bảo đảm suy diễn ngữ nghĩa.</p>{!response.answer.includes(DISCLAIMER) && <p>{DISCLAIMER}</p>}</section>}
    </>}
  </main>;
}
