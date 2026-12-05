import path from "node:path";

/** @type {import('next').NextConfig} */
const nextConfig = {
  output: "export",
  images: {
    unoptimized: true,
  },
  webpack: (config, { isServer }) => {
    if (!isServer) {
      config.resolve.alias = {
        ...config.resolve.alias,
        // Use external-WASM build so Webpack does not embed a 14.8 MB .wasm copy in _next/static/media/
        "onnxruntime-web/wasm$": path.resolve(
          process.cwd(),
          "node_modules/onnxruntime-web/dist/ort.wasm.min.mjs"
        ),
        "onnxruntime-node$": false,
        sharp$: false,
      };
    }
    return config;
  },
};

export default nextConfig;
