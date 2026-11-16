import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { render, screen } from "@testing-library/react";
import type { ReactNode } from "react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { AppShell } from "@/components/app-shell";
import { useAuthSession } from "@/lib/auth/session";

vi.mock("next/navigation", () => ({ usePathname: () => "/chat" }));
vi.mock("next/link", () => ({
  default: ({ href, children, ...rest }: { href: string; children: ReactNode }) => (
    <a href={href} {...rest}>
      {children}
    </a>
  ),
}));

function renderShell() {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  vi.stubGlobal(
    "fetch",
    vi.fn().mockResolvedValue(
      new Response(JSON.stringify({ status: "ok" }), {
        status: 200,
        headers: { "Content-Type": "application/json" },
      }),
    ),
  );
  return render(
    <QueryClientProvider client={client}>
      <AppShell>
        <p>nội dung</p>
      </AppShell>
    </QueryClientProvider>,
  );
}

describe("AppShell navigation by role", () => {
  beforeEach(() => {
    useAuthSession.setState({ apiKey: null, me: null });
  });
  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it("hides the administration pages from a learner", () => {
    useAuthSession.setState({
      apiKey: "mt_x",
      me: { key_id: "alice", role: "user", auth: "api_key", can_download_original: false },
    });

    renderShell();

    expect(screen.getByRole("link", { name: /Chat/ })).toBeInTheDocument();
    expect(screen.getByRole("link", { name: /Kho tài liệu/ })).toBeInTheDocument();
    expect(screen.queryByRole("link", { name: /Ingest dữ liệu/ })).not.toBeInTheDocument();
    expect(screen.queryByRole("link", { name: /Đánh giá RAG/ })).not.toBeInTheDocument();
  });

  it("shows every page to an administrator and a sign-out control when keys are in use", () => {
    useAuthSession.setState({
      apiKey: "mt_x",
      me: { key_id: "root", role: "admin", auth: "api_key", can_download_original: true },
    });

    renderShell();

    expect(screen.getByRole("link", { name: /Ingest dữ liệu/ })).toBeInTheDocument();
    expect(screen.getByRole("link", { name: /Đánh giá RAG/ })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Đăng xuất" })).toBeInTheDocument();
  });

  it("offers no sign-out when the backend runs without keys", () => {
    useAuthSession.setState({
      apiKey: null,
      me: { key_id: "anonymous", role: "admin", auth: "off", can_download_original: true },
    });

    renderShell();

    expect(screen.queryByRole("button", { name: "Đăng xuất" })).not.toBeInTheDocument();
  });
});
