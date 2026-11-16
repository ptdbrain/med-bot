/**
 * Security headers for the web app. On a self-hosted stack the reverse proxy sets the same headers; on Vercel
 * nothing else does, so the app sends them itself (see next.config.ts).
 */

/** The origin of an absolute http(s) API URL, or null for a same-origin path such as "/api" (or anything else). */
function apiOrigin(apiUrl: string | undefined): string | null {
  if (!apiUrl) return null;
  try {
    const url = new URL(apiUrl);
    return url.protocol === "https:" || url.protocol === "http:"
      ? url.origin
      : null;
  } catch {
    return null;
  }
}

export function contentSecurityPolicy(apiUrl: string | undefined): string {
  const api = apiOrigin(apiUrl);
  return [
    "default-src 'self'",
    "script-src 'self' 'unsafe-inline'",
    "style-src 'self' 'unsafe-inline'",
    "img-src 'self' data: blob:",
    "font-src 'self' data:",
    `connect-src 'self'${api ? ` ${api}` : ""}`,
    // blob: lets the app open an original PDF it fetched with the access key.
    "object-src 'self' blob:",
    "frame-src 'self' blob:",
    "frame-ancestors 'none'",
    "base-uri 'self'",
    "form-action 'self'",
  ].join("; ");
}

export function securityHeaders(apiUrl: string | undefined) {
  return [
    { key: "Content-Security-Policy", value: contentSecurityPolicy(apiUrl) },
    { key: "X-Content-Type-Options", value: "nosniff" },
    { key: "X-Frame-Options", value: "DENY" },
    { key: "Referrer-Policy", value: "no-referrer" },
    {
      key: "Permissions-Policy",
      value: "camera=(), microphone=(), geolocation=(), payment=()",
    },
  ];
}
