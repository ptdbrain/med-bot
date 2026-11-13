import { afterEach, expect, it, vi } from "vitest";
import { agentApi } from "./agent";

afterEach(() => vi.unstubAllGlobals());
it("preserves a supplied idempotency key across retries and encodes trace IDs", async () => {
  const fetcher = vi.fn().mockResolvedValue({ ok: true, json: async () => ({}) });
  vi.stubGlobal("fetch", fetcher);
  const request = { question: "Study", idempotency_key: "same-key" };
  await agentApi.run(request);
  await agentApi.run(request);
  expect(JSON.parse(fetcher.mock.calls[0][1].body)).toEqual(request);
  expect(fetcher.mock.calls[1][1].body).toBe(fetcher.mock.calls[0][1].body);
  await agentApi.get("trace/a");
  expect(fetcher.mock.calls[2][0]).toContain("/agent/trace%2Fa");
});
it("submits explicit denial with the server plan hash", async () => {
  const fetcher = vi.fn().mockResolvedValue({ ok: true, json: async () => ({}) });
  vi.stubGlobal("fetch", fetcher);
  await agentApi.confirm("t", { token: "secret", plan_hash: "hash", approve: false });
  expect(JSON.parse(fetcher.mock.calls[0][1].body)).toEqual({ token: "secret", plan_hash: "hash", approve: false });
});
