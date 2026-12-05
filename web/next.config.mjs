import path from "node:path";

/** @type {import('next').NextConfig} */
const nextConfig = {
  images: {
    unoptimized: true,
  },
  webpack: (config, { isServer }) => {
    if (!isServer) {
      config.resolve.alias = {
        ...config.resolve.alias,
        // External-WASM build avoids bundling a 14.8 MB .wasm copy into _next/static/media/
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
