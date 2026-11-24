import { ApiError, apiRequest, apiResponse } from "@/lib/api/client";

export type RagMode =
  | "naive"
  | "hybrid"
  | "rerank"
  | "parent_child"
  | "multi_query"
  | "corrective"
  | "agentic";

export interface ChatSource {
  chunk_id: string;
  title: string;
  source_path: string;
  source_type: string;
  score: number;
  page_number: number | null;
  section_title: string | null;
  excerpt?: string;
  /** Added with versioned ingest; older backends omit them. */
  doc_id?: string | null;
  page_label?: string | null;
  /** The [n] this source has in the answer (packed id; cited sources only). */
  source_id?: number | null;
  revision_id?: string | null;
  quote?: string | null;
}

interface RetrievedChunk {
  chunk: {
    chunk_id: string;
    text: string;
  };
  score: number;
}

export interface ChatResponse {
  answer: string;
  sources: ChatSource[];
  retrieved_chunks: RetrievedChunk[];
  mode_used: RagMode;
  safety_warning: "emergency" | "blocked_medical_advice" | null;
}

export interface ChatRequest {
  question: string;
  rag_mode: RagMode;
  top_k: number;
}

export function enrichSources(response: ChatResponse): ChatResponse {
  const excerpts = new Map(
    response.retrieved_chunks.map((item) => [
      item.chunk.chunk_id,
      item.chunk.text,
    ]),
  );

  return {
    ...response,
    sources: response.sources.map((source) => ({
      ...source,
      excerpt: excerpts.get(source.chunk_id),
    })),
  };
}

export async function sendChat(payload: ChatRequest) {
  const response = await apiRequest<ChatResponse>("/chat", {
    method: "POST",
    body: JSON.stringify(payload),
  });
  return enrichSources(response);
}

export interface SseEvent {
  event: string;
  data: unknown;
}

/** Incremental parser for server-sent events; a network chunk may end anywhere, even inside a line. */
export class SseParser {
  private buffer = "";

  push(chunk: string): SseEvent[] {
    this.buffer += chunk.replace(/\r\n/g, "\n");
    const events: SseEvent[] = [];
    let boundary = this.buffer.indexOf("\n\n");
    while (boundary !== -1) {
      const block = this.buffer.slice(0, boundary);
      this.buffer = this.buffer.slice(boundary + 2);
      let name = "message";
      const data: string[] = [];
      for (const line of block.split("\n")) {
        if (line.startsWith(":")) continue;
        if (line.startsWith("event:")) name = line.slice(6).trim();
        else if (line.startsWith("data:")) data.push(line.slice(5).trimStart());
      }
      if (data.length) {
        try {
          events.push({ event: name, data: JSON.parse(data.join("\n")) });
        } catch {
          // A malformed event is skipped; the final result or error decides the outcome.
        }
      }
      boundary = this.buffer.indexOf("\n\n");
    }
    return events;
  }
}

export interface StageEvent {
  stage?: string;
  llm?: string;
  phase?: string;
  outcome?: string;
  attempt?: number;
  candidates?: number;
  claims?: number;
}

const STAGE_LABELS: Record<string, string> = {
  guardrails: "Đang kiểm tra an toàn câu hỏi",
  "retrieve.dense": "Đang tìm trong tài liệu",
  "retrieve.sparse": "Đang tìm trong tài liệu",
  "retrieve.fuse": "Đang gộp kết quả tìm kiếm",
  relevance: "Đang lọc đoạn liên quan",
  pack: "Đang chuẩn bị ngữ cảnh",
  validate: "Đang kiểm tra định dạng và trích dẫn",
  render: "Đang hoàn tất câu trả lời",
};

/** Turns stage events into one short label; returns null when the label should not change. */
export class ProgressTracker {
  private claims = 0;
  private judged = 0;
  private last: string | null = null;

  update(event: StageEvent): string | null {
    let label: string | null = null;
    if (event.llm === "judge" && event.phase === "end" && this.claims > 0) {
      this.judged += 1;
      label = `Đang kiểm chứng ý ${Math.min(this.judged, this.claims)}/${this.claims}`;
    } else if (event.stage && event.phase === "start") {
      if (event.stage === "rerank") {
        label = event.candidates
          ? `Đang xếp hạng lại ${event.candidates} đoạn`
          : "Đang xếp hạng lại kết quả";
      } else if (event.stage === "generate") {
        label =
          (event.attempt ?? 1) > 1
            ? "Đang viết lại câu trả lời"
            : "Đang viết câu trả lời";
      } else if (event.stage === "verify") {
        this.claims = event.claims ?? 0;
        this.judged = 0;
        label = this.claims
          ? `Đang kiểm chứng ${this.claims} ý với nguồn`
          : "Đang kiểm chứng với nguồn";
      } else {
        label = STAGE_LABELS[event.stage] ?? null;
      }
    }
    if (label === null || label === this.last) return null;
    this.last = label;
    return label;
  }
}

/**
 * POST /chat/stream: shows progress while the answer is prepared, then resolves with the same validated answer
 * /chat returns (the answer text is never streamed before validation). Falls back to /chat on an older backend.
 */
export async function streamChat(
  payload: ChatRequest,
  onProgress: (label: string) => void,
  signal?: AbortSignal,
): Promise<ChatResponse> {
  let response: Response;
  try {
    response = await apiResponse("/chat/stream", {
      method: "POST",
      body: JSON.stringify(payload),
      headers: { Accept: "text/event-stream" },
      signal,
    });
  } catch (error) {
    if (
      error instanceof ApiError &&
      (error.status === 404 || error.status === 405)
    ) {
      return sendChat(payload);
    }
    throw error;
  }
  if (!response.body) return sendChat(payload);

  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  const parser = new SseParser();
  const tracker = new ProgressTracker();
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    for (const item of parser.push(decoder.decode(value, { stream: true }))) {
      if (item.event === "stage") {
        const label = tracker.update(item.data as StageEvent);
        if (label) onProgress(label);
      } else if (item.event === "result") {
        await reader.cancel().catch(() => undefined);
        return enrichSources(item.data as ChatResponse);
      } else if (item.event === "error") {
        const failure = item.data as { status?: number; detail?: string };
        throw new ApiError(
          failure.detail ?? "Không thể trả lời câu hỏi lúc này.",
          failure.status,
        );
      }
    }
  }
  throw new ApiError("Kết nối bị ngắt trước khi có câu trả lời.");
}
