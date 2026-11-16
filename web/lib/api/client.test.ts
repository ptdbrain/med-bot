import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { ApiError, apiRequest } from "@/lib/api/client";
import { useAuthSession } from "@/lib/auth/session";

function jsonResponse(body: unknown, status = 200) {
  return new Response(JSON.stringify(body), {
    status,
    headers: { "Content-Type": "application/json" },
  });
}

describe("apiRequest authorization", () => {
  beforeEach(() => {
    useAuthSession.setState({ apiKey: null, me: null });
  });
  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it("sends the stored key as a bearer token", async () => {
    const fetchMock = vi.fn().mockResolvedValue(jsonResponse({ ok: true }));
    vi.stubGlobal("fetch", fetchMock);
    useAuthSession.getState().setApiKey("mt_secret-key");

    await apiRequest("/documents");

    const headers = fetchMock.mock.calls[0][1].headers as Headers;
    expect(headers.get("Authorization")).toBe("Bearer mt_secret-key");
  });

  it("sends no Authorization header when there is no key", async () => {
    const fetchMock = vi.fn().mockResolvedValue(jsonResponse({ ok: true }));
    vi.stubGlobal("fetch", fetchMock);

    await apiRequest("/health");

    const headers = fetchMock.mock.calls[0][1].headers as Headers;
    expect(headers.has("Authorization")).toBe(false);
  });

  it("forgets a key the server rejects, so the access form shows again", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn().mockResolvedValue(jsonResponse({ detail: "Cần khóa." }, 401)),
    );
    useAuthSession.getState().setApiKey("mt_revoked");

    await expect(apiRequest("/chat")).rejects.toMatchObject({
      status: 401,
      message: "Cần khóa.",
    });
    expect(useAuthSession.getState().apiKey).toBeNull();
    expect(ApiError).toBeDefined();
  });

  it("keeps the key on errors that are not about access", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn().mockResolvedValue(jsonResponse({ detail: "Quá nhiều yêu cầu." }, 429)),
    );
    useAuthSession.getState().setApiKey("mt_good");

    await expect(apiRequest("/chat")).rejects.toMatchObject({ status: 429 });
    expect(useAuthSession.getState().apiKey).toBe("mt_good");
  });
});
