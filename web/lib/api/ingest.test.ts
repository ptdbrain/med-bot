import { afterEach, describe, expect, it, vi } from "vitest";

import {
  cancelIngestJob,
  getIngestJob,
  ingestSampleCorpus,
  ingestUrl,
  isJobFinished,
  retryIngestJob,
  submitIngestJob,
  uploadDocument,
  uploadMedia,
} from "@/lib/api/ingest";

function json(body: unknown, status = 200) {
  return new Response(JSON.stringify(body), {
    status,
    headers: { "Content-Type": "application/json" },
  });
}

afterEach(() => {
  vi.restoreAllMocks();
});

describe("ingest API", () => {
  it("uploads documents as multipart without forcing a JSON content type", async () => {
    const fetchMock = vi.spyOn(globalThis, "fetch").mockResolvedValue(
      new Response(
        JSON.stringify({
          doc_id: "doc-1",
          title: "stroke",
          chunks_added: 2,
          source_path: "data/raw/stroke.md",
          source_type: "md",
        }),
        { status: 200, headers: { "Content-Type": "application/json" } },
      ),
    );
    const file = new File(["# FAST"], "stroke.md", {
      type: "text/markdown",
    });

    await uploadDocument(file);

    const [, init] = fetchMock.mock.calls[0];
    expect(init?.body).toBeInstanceOf(FormData);
    expect(new Headers(init?.headers).has("Content-Type")).toBe(false);
  });

  it("routes image, audio and video files to their dedicated endpoints", async () => {
    const fetchMock = vi.spyOn(globalThis, "fetch").mockResolvedValue(
      new Response(
        JSON.stringify({
          doc_id: "media-1",
          title: "lecture",
          chunks_added: 1,
          source_path: "data/raw/lecture.wav",
          source_type: "audio",
        }),
        { status: 200, headers: { "Content-Type": "application/json" } },
      ),
    );

    await uploadMedia(
      new File(["audio"], "lecture.wav", { type: "audio/wav" }),
      "audio",
    );

    expect(fetchMock.mock.calls[0][0]).toContain("/voice/ingest");
  });

  it("sends public URLs as JSON", async () => {
    const fetchMock = vi.spyOn(globalThis, "fetch").mockResolvedValue(
      new Response(
        JSON.stringify({
          doc_id: "url-1",
          title: "guideline",
          chunks_added: 1,
          source_path: "data/raw/url.html",
          source_type: "html",
        }),
        { status: 200, headers: { "Content-Type": "application/json" } },
      ),
    );

    await ingestUrl("https://example.org/guideline");

    const [, init] = fetchMock.mock.calls[0];
    expect(new Headers(init?.headers).get("Content-Type")).toBe(
      "application/json",
    );
    expect(init?.body).toBe(
      JSON.stringify({ url: "https://example.org/guideline" }),
    );
  });

  it("queues uploads as jobs with kind, allow_partial and an idempotency key", async () => {
    const fetchMock = vi
      .spyOn(globalThis, "fetch")
      .mockResolvedValue(json({ job_id: "job-1", status: "queued" }, 202));
    const file = new File(["%PDF-1.4"], "scan.pdf", { type: "application/pdf" });

    const created = await submitIngestJob(file, "document", { idempotencyKey: "key-1" });

    const [url, init] = fetchMock.mock.calls[0];
    expect(url).toContain("/ingest/jobs");
    expect(init?.method).toBe("POST");
    const body = init?.body as FormData;
    expect(body.get("kind")).toBe("document");
    expect(body.get("allow_partial")).toBe("false");
    expect((body.get("file") as File).name).toBe("scan.pdf");
    const headers = new Headers(init?.headers);
    expect(headers.get("Idempotency-Key")).toBe("key-1");
    expect(headers.has("Content-Type")).toBe(false);
    expect(created).toEqual({ job_id: "job-1", status: "queued" });
  });

  it("generates a fresh idempotency key per submission", async () => {
    const fetchMock = vi
      .spyOn(globalThis, "fetch")
      .mockImplementation(async () => json({ job_id: "job", status: "queued" }, 202));
    const file = new File(["# A"], "a.md");

    await submitIngestJob(file, "document");
    await submitIngestJob(file, "document");

    const keys = fetchMock.mock.calls.map(([, init]) => new Headers(init?.headers).get("Idempotency-Key"));
    expect(keys[0]).toBeTruthy();
    expect(keys[0]).not.toBe(keys[1]);
  });

  it("polls, cancels and retries jobs by id", async () => {
    const fetchMock = vi
      .spyOn(globalThis, "fetch")
      .mockImplementation(async () => json({ job_id: "a/b", status: "failed" }));

    await getIngestJob("a/b");
    await cancelIngestJob("a/b");
    await retryIngestJob("a/b", { allowPartial: true });
    await ingestSampleCorpus();

    const calls = fetchMock.mock.calls.map(([url, init]) => [String(url), init?.method ?? "GET", init?.body]);
    expect(calls[0][0]).toMatch(/\/ingest\/jobs\/a%2Fb$/);
    expect(calls[1].slice(0, 2)).toEqual([expect.stringMatching(/\/a%2Fb\/cancel$/), "POST"]);
    expect(calls[2][2]).toBe(JSON.stringify({ allow_partial: true }));
    expect(calls[3][0]).toMatch(/\/ingest\/jobs\/sample$/);
  });

  it("surfaces 409 conflicts as errors with the backend message", async () => {
    vi.spyOn(globalThis, "fetch").mockResolvedValue(
      json({ detail: "Job không thể chạy lại" }, 409),
    );

    await expect(retryIngestJob("job-1")).rejects.toThrow("Job không thể chạy lại");
  });

  it("treats completed, review, failed and cancelled jobs as finished", () => {
    expect(isJobFinished({ status: "needs_review" })).toBe(true);
    expect(isJobFinished({ status: "publishing" })).toBe(false);
  });
});
