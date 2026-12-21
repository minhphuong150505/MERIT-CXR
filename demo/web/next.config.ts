import type { NextConfig } from "next";

// The browser only ever talks to this origin: `/api/*` is rewritten to the demo API (Railway), so the
// invite session cookie is first-party, `SameSite=Strict` and `HttpOnly`. Read at build time.
const apiOrigin = (process.env.MERIT_API_ORIGIN ?? "http://localhost:8000").replace(/\/+$/, "");

const nextConfig: NextConfig = {
  async rewrites() {
    // afterFiles (the default): local route handlers such as /api/ops are matched first.
    return [{ source: "/api/:path*", destination: `${apiOrigin}/api/:path*` }];
  },
  /* config options here */
  cacheComponents: true,
  partialPrefetching: true,
  turbopack: {
    rules: {
      "*.css": {
        loaders: ["@tailwindcss/turbopack"],
        as: "*.css",
      },
    },
  },
};

export default nextConfig;
