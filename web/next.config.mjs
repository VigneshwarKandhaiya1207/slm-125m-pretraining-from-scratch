/** @type {import('next').NextConfig} */
const nextConfig = {
  reactStrictMode: true,
  // The SWC minifier fails to parse onnxruntime-web's bundled (flatbuffers /
  // protobuf, "Google LLC") code. Fall back to Terser, which handles it.
  swcMinify: false,
  experimental: {
    // Don't try to bundle transformers.js into the server build; it's used
    // client-side only (dynamic import in the Playground component).
    serverComponentsExternalPackages: ["@huggingface/transformers"],
  },
  webpack: (config) => {
    // Stub node-only deps so the browser bundle builds cleanly.
    config.resolve.alias = {
      ...config.resolve.alias,
      "onnxruntime-node$": false,
      sharp$: false,
    };
    return config;
  },
};

export default nextConfig;
