import type { NextConfig } from "next";

const nextConfig: NextConfig = {
  // The landing page is a static file in public/ built on the design kit's CSS and scripts;
  // Next.js serves it and the two API routes that proxy to the parser.
  async rewrites() {
    return { beforeFiles: [{ source: "/", destination: "/index.html" }], afterFiles: [], fallback: [] };
  },
};

export default nextConfig;
