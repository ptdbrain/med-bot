import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import {
  ProgressTracker,
  SseParser,
  streamChat,
  type ChatResponse,
} from "@/lib/api/chat";
import { ApiError } from "@/lib/api/client";
import { useAuthSession } from "@/lib/auth/session";

const answer: ChatResponse = {
  answer: "FAST gồm méo miệng [1]",
  mode_used: "hybrid",
  safety_warning: null,
  sources: [
    {
      chunk_id: "c1",
      title: "Đột quỵ",
      source_path: "stroke.md",
      source_type: "md",
      score: 0.9,
      page_number: 1,
      section_title: null,
    },
  ],
  retrieved_chunks: [
    { chunk: { chunk_id: "c1", text: "FAST gồm méo miệng." }, score: 0.9 },
  ],
};

function sse(kind: string, data: unknown) {
  return `event: ${kind}\ndata: ${JSON.stringify(data)}\n\n`;
}

function streamResponse(chunks: string[], status = 200) {
  const encoder = new TextEncoder();
  const body = new ReadableStream<Uint8Array>({
    start(controller) {
      for (const chunk of chunks) controller.enqueue(encoder.encode(chunk));
      controller.close();
    },
  });
  return new Response(body, {
    status,
    headers: { "Content-Type": "text/event-stream" },
  });
}

describe("SseParser", () => {
  it("joins events split across network chunks and skips comments", () => {
    const parser = new SseParser();
    const first = parser.push(
      ': stream open\n\nevent: stage\ndata: {"stage":"retr',
    );
    const second = parser.push(
      'ieve.dense","phase":"start"}\n\n: keep-alive\n\nevent: result\ndata: {"a":1}\n\n',
    );

    expect(first).toEqual([]);
    expect(second).toEqual([
      { event: "stage", data: { stage: "retrieve.dense", phase: "start" } },
      { event: "result", data: { a: 1 } },
    ]);
  });
});

describe("ProgressTracker", () => {
  it("turns stage events into short Vietnamese progress labels", () => {
    const tracker = new ProgressTracker();

    expect(tracker.update({ stage: "retrieve.dense", phase: "start" })).toBe(
      "Đang tìm trong tài liệu",
    );
    expect(
      tracker.update({ stage: "rerank", phase: "start", candidates: 12 }),
    ).toBe("Đang xếp hạng lại 12 đoạn");
    expect(
      tracker.update({ stage: "generate", phase: "start", attempt: 1 }),
    ).toBe("Đang viết câu trả lời");
    expect(
      tracker.update({ stage: "generate", phase: "start", attempt: 2 }),
    ).toBe("Đang viết lại câu trả lời");
    expect(tracker.update({ stage: "verify", phase: "start", claims: 3 })).toBe(
      "Đang kiểm chứng 3 ý với nguồn",
    );
    expect(tracker.update({ llm: "judge", phase: "end", outcome: "ok" })).toBe(
      "Đang kiểm chứng ý 1/3",
    );
    expect(tracker.update({ stage: "verify", phase: "end" })).toBeNull();
  });
});

describe("streamChat", () => {
  beforeEach(() => {
    useAuthSession.setState({ apiKey: null, me: null });
  });
  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it("reports progress, then resolves with the validated answer", async () => {
    const fetchMock = vi
      .fn()
      .mockResolvedValue(
        streamResponse([
          ": stream open\n\n",
          sse("stage", { stage: "guardrails", phase: "start" }),
          sse("stage", { stage: "retrieve.dense", phase: "start", k: 40 }),
          sse("stage", { stage: "generate", phase: "start", attempt: 1 }),
          sse("result", answer),
        ]),
      );
    vi.stubGlobal("fetch", fetchMock);
    useAuthSession.getState().setApiKey("mt_key");
    const labels: string[] = [];

    const result = await streamChat(
      { question: "FAST?", rag_mode: "hybrid", top_k: 5 },
      (label) => labels.push(label),
    );

    expect(fetchMock.mock.calls[0][0]).toMatch(/\/chat\/stream$/);
    const headers = fetchMock.mock.calls[0][1].headers as Headers;
    expect(headers.get("Authorization")).toBe("Bearer mt_key");
    expect(headers.get("Accept")).toBe("text/event-stream");
    expect(labels).toEqual([
      "Đang kiểm tra an toàn câu hỏi",
      "Đang tìm trong tài liệu",
      "Đang viết câu trả lời",
    ]);
    expect(result.sources[0].excerpt).toBe("FAST gồm méo miệng.");
  });

  it("raises the server's error event as an ApiError with its status", async () => {
    vi.stubGlobal(
      "fetch",
      vi
        .fn()
        .mockResolvedValue(
          streamResponse([
            sse("error", { status: 503, detail: "Mô hình không phản hồi" }),
          ]),
        ),
    );

    const failure = streamChat(
      { question: "Q", rag_mode: "hybrid", top_k: 5 },
      () => {},
    );

    await expect(failure).rejects.toBeInstanceOf(ApiError);
    await expect(failure).rejects.toMatchObject({
      status: 503,
      message: "Mô hình không phản hồi",
    });
  });

  it("falls back to /chat when the backend has no stream endpoint", async () => {
    const fetchMock = vi
      .fn()
      .mockResolvedValueOnce(
        new Response(JSON.stringify({ detail: "Not Found" }), { status: 404 }),
      )
      .mockResolvedValueOnce(
        new Response(JSON.stringify(answer), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        }),
      );
    vi.stubGlobal("fetch", fetchMock);

    const result = await streamChat(
      { question: "Q", rag_mode: "hybrid", top_k: 5 },
      () => {},
    );

    expect(fetchMock.mock.calls[1][0]).toMatch(/\/chat$/);
    expect(result.answer).toBe(answer.answer);
  });

  it("fails clearly when the stream ends without an answer", async () => {
    vi.stubGlobal(
      "fetch",
      vi
        .fn()
        .mockResolvedValue(
          streamResponse([
            sse("stage", { stage: "guardrails", phase: "start" }),
          ]),
        ),
    );

    await expect(
      streamChat({ question: "Q", rag_mode: "hybrid", top_k: 5 }, () => {}),
    ).rejects.toThrow("Kết nối bị ngắt trước khi có câu trả lời.");
  });
});
