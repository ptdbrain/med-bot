import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import {
  deleteDocument,
  getDocuments,
  openRawDocument,
} from "@/lib/api/documents";
import { useAuthSession } from "@/lib/auth/session";

afterEach(() => {
  vi.restoreAllMocks();
});

describe("documents API", () => {
  it("loads the document library", async () => {
    const fetchMock = vi.spyOn(globalThis, "fetch").mockResolvedValue(
      new Response(JSON.stringify({ documents: [], total: 0 }), {
        status: 200,
        headers: { "Content-Type": "application/json" },
      }),
    );

    await getDocuments();

    expect(fetchMock.mock.calls[0][0]).toContain("/documents");
    expect(fetchMock.mock.calls[0][1]?.method).toBeUndefined();
  });

  it("deletes an encoded document id", async () => {
    const fetchMock = vi.spyOn(globalThis, "fetch").mockResolvedValue(
      new Response(JSON.stringify({ doc_id: "doc/1", deleted: true }), {
        status: 200,
        headers: { "Content-Type": "application/json" },
      }),
    );

    await deleteDocument("doc/1");

    expect(fetchMock.mock.calls[0][0]).toContain("/documents/doc%2F1");
    expect(fetchMock.mock.calls[0][1]?.method).toBe("DELETE");
  });
});

describe("openRawDocument", () => {
  beforeEach(() => {
    useAuthSession.setState({ apiKey: "mt_key", me: null });
  });
  afterEach(() => {
    useAuthSession.setState({ apiKey: null, me: null });
  });

  it("fetches the file with the key and opens it at the cited page", async () => {
    const fetchMock = vi.spyOn(globalThis, "fetch").mockResolvedValue(
      new Response("%PDF-1.4", {
        status: 200,
        headers: { "Content-Type": "application/pdf" },
      }),
    );
    const tab = { location: { href: "" }, close: vi.fn() };
    vi.spyOn(window, "open").mockReturnValue(tab as unknown as Window);
    URL.createObjectURL = vi.fn().mockReturnValue("blob:http://localhost/abc");

    await openRawDocument("doc 1", 7);

    const [url, init] = fetchMock.mock.calls[0];
    expect(String(url)).toMatch(/\/documents\/doc%201\/raw$/);
    expect((init?.headers as Headers).get("Authorization")).toBe("Bearer mt_key");
    expect(tab.location.href).toBe("blob:http://localhost/abc#page=7");
  });

  it("closes the blank tab and reports the failure when the server refuses", async () => {
    vi.spyOn(globalThis, "fetch").mockResolvedValue(
      new Response(
        JSON.stringify({ detail: "Khóa này không đủ quyền cho thao tác này." }),
        { status: 403, headers: { "Content-Type": "application/json" } },
      ),
    );
    const tab = { location: { href: "" }, close: vi.fn() };
    vi.spyOn(window, "open").mockReturnValue(tab as unknown as Window);

    await expect(openRawDocument("doc-1")).rejects.toMatchObject({
      status: 403,
      message: "Khóa này không đủ quyền cho thao tác này.",
    });
    expect(tab.close).toHaveBeenCalled();
  });
});

describe("document groups", () => {
  it("parses a comma-separated list into unique lower-case names", async () => {
    const { parseGroups } = await import("@/lib/api/documents");
    expect(parseGroups(" K64, lop-2 ,,k64")).toEqual(["k64", "lop-2"]);
  });

  it("sends the groups with PUT to the access endpoint", async () => {
    const { setDocumentGroups } = await import("@/lib/api/documents");
    const fetchMock = vi.fn().mockResolvedValue(
      new Response(JSON.stringify({ doc_id: "d1", groups: ["k64"] }), {
        status: 200,
        headers: { "Content-Type": "application/json" },
      }),
    );
    vi.stubGlobal("fetch", fetchMock);

    const result = await setDocumentGroups("d 1", ["k64"]);

    expect(fetchMock.mock.calls[0][0]).toMatch(/\/documents\/d%201\/access$/);
    expect(fetchMock.mock.calls[0][1].method).toBe("PUT");
    expect(JSON.parse(fetchMock.mock.calls[0][1].body)).toEqual({ groups: ["k64"] });
    expect(result.groups).toEqual(["k64"]);
    vi.unstubAllGlobals();
  });
});
