import { describe, expect, it } from "vitest";

import { contentSecurityPolicy, securityHeaders } from "@/lib/security-headers";

function directive(policy: string, name: string) {
  return policy
    .split(";")
    .map((part) => part.trim())
    .find((part) => part.startsWith(`${name} `));
}

describe("content security policy", () => {
  it("lets the page call a separately hosted API origin and nothing else", () => {
    const policy = contentSecurityPolicy("https://api.example.org/");

    expect(directive(policy, "connect-src")).toBe(
      "connect-src 'self' https://api.example.org",
    );
  });

  it("keeps connections same-origin when the API is reached under the site's own /api path", () => {
    expect(directive(contentSecurityPolicy("/api"), "connect-src")).toBe(
      "connect-src 'self'",
    );
    expect(directive(contentSecurityPolicy(undefined), "connect-src")).toBe(
      "connect-src 'self'",
    );
  });

  it("ignores a value that is not an http(s) origin instead of widening the policy", () => {
    expect(
      directive(contentSecurityPolicy("javascript:alert(1)"), "connect-src"),
    ).toBe("connect-src 'self'");
    expect(directive(contentSecurityPolicy("*"), "connect-src")).toBe(
      "connect-src 'self'",
    );
  });

  it("forbids framing and foreign bases or forms, and allows blob: for opened PDFs", () => {
    const policy = contentSecurityPolicy("https://api.example.org");

    expect(directive(policy, "frame-ancestors")).toBe("frame-ancestors 'none'");
    expect(directive(policy, "base-uri")).toBe("base-uri 'self'");
    expect(directive(policy, "form-action")).toBe("form-action 'self'");
    expect(directive(policy, "object-src")).toContain("blob:");
    expect(directive(policy, "default-src")).toBe("default-src 'self'");
  });
});

describe("security headers", () => {
  it("returns the policy together with the standard hardening headers", () => {
    const headers = Object.fromEntries(
      securityHeaders("https://api.example.org").map((h) => [h.key, h.value]),
    );

    expect(headers["Content-Security-Policy"]).toContain("https://api.example.org");
    expect(headers["X-Content-Type-Options"]).toBe("nosniff");
    expect(headers["X-Frame-Options"]).toBe("DENY");
    expect(headers["Referrer-Policy"]).toBe("no-referrer");
    expect(headers["Permissions-Policy"]).toContain("microphone=()");
  });
});
