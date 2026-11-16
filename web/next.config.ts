import type { NextConfig } from "next";
import path from "node:path";
import { fileURLToPath } from "node:url";

import { securityHeaders } from "./lib/security-headers";

const projectRoot = path.dirname(fileURLToPath(import.meta.url));
const onVercel = Boolean(process.env.VERCEL);

const nextConfig: NextConfig = {
  reactStrictMode: true,
  // A self-contained server for the Docker image; Vercel builds and serves the app itself.
  output: onVercel ? undefined : "standalone",
  turbopack: {
    root: projectRoot,
  },
  async headers() {
    // The development server needs eval for hot reload, so the strict policy is for production builds only.
    if (process.env.NODE_ENV !== "production") return [];
    return [
      {
        source: "/:path*",
        headers: securityHeaders(process.env.NEXT_PUBLIC_API_URL),
      },
    ];
  },
};

export default nextConfig;
