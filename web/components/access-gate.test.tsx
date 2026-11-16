import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { AccessGate } from "@/components/access-gate";
import { useAuthSession } from "@/lib/auth/session";

const ME = {
  key_id: "alice",
  role: "user",
  auth: "api_key",
  can_download_original: false,
};

function respond(body: unknown, status = 200) {
  return new Response(JSON.stringify(body), {
    status,
    headers: { "Content-Type": "application/json" },
  });
}

function renderGate() {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  return render(
    <QueryClientProvider client={client}>
      <AccessGate>
        <p>Nội dung ứng dụng</p>
      </AccessGate>
    </QueryClientProvider>,
  );
}

describe("AccessGate", () => {
  beforeEach(() => {
    useAuthSession.setState({ apiKey: null, me: null });
  });
  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it("shows the app straight away when the backend needs no key", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn().mockResolvedValue(respond({ ...ME, role: "admin", auth: "off" })),
    );

    renderGate();

    expect(await screen.findByText("Nội dung ứng dụng")).toBeInTheDocument();
    expect(screen.queryByLabelText("Khóa truy cập")).not.toBeInTheDocument();
  });

  it("asks for a key on 401 and opens the app once the key is accepted", async () => {
    const fetchMock = vi
      .fn()
      .mockResolvedValueOnce(respond({ detail: "Cần khóa truy cập hợp lệ." }, 401))
      .mockResolvedValue(respond(ME));
    vi.stubGlobal("fetch", fetchMock);

    renderGate();
    const input = await screen.findByLabelText("Khóa truy cập");
    expect(screen.queryByText("Nội dung ứng dụng")).not.toBeInTheDocument();
    fireEvent.change(input, { target: { value: "  mt_abc  " } });
    fireEvent.click(screen.getByRole("button", { name: "Vào hệ thống" }));

    expect(await screen.findByText("Nội dung ứng dụng")).toBeInTheDocument();
    expect(useAuthSession.getState().apiKey).toBe("mt_abc");
    expect(useAuthSession.getState().me?.role).toBe("user");
  });

  it("says when the key is wrong and keeps the form", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn().mockResolvedValue(respond({ detail: "Cần khóa truy cập hợp lệ." }, 401)),
    );

    renderGate();
    fireEvent.change(await screen.findByLabelText("Khóa truy cập"), {
      target: { value: "mt_wrong" },
    });
    fireEvent.click(screen.getByRole("button", { name: "Vào hệ thống" }));

    expect(await screen.findByRole("alert")).toHaveTextContent("Khóa không hợp lệ");
    expect(screen.queryByText("Nội dung ứng dụng")).not.toBeInTheDocument();
  });

  it("reports an unreachable backend instead of asking for a key", async () => {
    vi.stubGlobal("fetch", vi.fn().mockRejectedValue(new TypeError("offline")));

    renderGate();

    await waitFor(() =>
      expect(screen.getByRole("alert")).toHaveTextContent("Không thể kết nối"),
    );
    expect(screen.queryByLabelText("Khóa truy cập")).not.toBeInTheDocument();
  });
});
