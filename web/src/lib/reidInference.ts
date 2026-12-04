import * as ort from "onnxruntime-web/wasm";

export const MODEL_IMG_WIDTH = 60;
export const MODEL_IMG_HEIGHT = 160;
export const MODEL_URL = "/models/reid_ahmed2015.onnx";

let sessionPromise: Promise<ort.InferenceSession> | null = null;

export interface PreprocessedImage {
  tensorData: Float32Array;
  previewDataUrl: string;
}

export interface ReIDPrediction {
  probDifferent: number;
  probSame: number;
  isSamePerson: boolean;
  inferenceMs: number;
}

export async function getReIDSession(): Promise<ort.InferenceSession> {
  if (!sessionPromise) {
    const wasmBase =
      typeof window !== "undefined" ? `${window.location.origin}/wasm/` : "/wasm/";
    ort.env.wasm.wasmPaths = wasmBase;
    // Single-threaded WASM avoids COOP/COEP SharedArrayBuffer restrictions on static hosts & iOS Safari
    ort.env.wasm.numThreads = 1;
    sessionPromise = (async () => {
      const resp = await fetch(MODEL_URL);
      if (!resp.ok) {
        throw new Error(`Model fetch failed: HTTP ${resp.status}`);
      }
      const modelBytes = new Uint8Array(await resp.arrayBuffer());
      return ort.InferenceSession.create(modelBytes, {
        executionProviders: ["wasm"],
        graphOptimizationLevel: "all",
      });
    })().catch((err) => {
      sessionPromise = null;
      throw err;
    });
  }
  return sessionPromise;
}

/**
 * Resizes any image source to 60x160 RGB and normalizes pixels via (v / 127.5 - 1.0)
 * in NCHW (1, 3, 160, 60) layout — matching ml/dataset.py exactly.
 */
export async function preprocessImageSource(srcUrl: string): Promise<PreprocessedImage> {
  const img = await new Promise<HTMLImageElement>((resolve, reject) => {
    const el = new Image();
    el.crossOrigin = "anonymous";
    el.onload = () => resolve(el);
    el.onerror = () => reject(new Error("Could not decode image"));
    el.src = srcUrl;
  });

  const canvas = document.createElement("canvas");
  canvas.width = MODEL_IMG_WIDTH;
  canvas.height = MODEL_IMG_HEIGHT;
  const ctx = canvas.getContext("2d");
  if (!ctx) throw new Error("2D canvas context unavailable");

  ctx.drawImage(img, 0, 0, MODEL_IMG_WIDTH, MODEL_IMG_HEIGHT);
  const { data } = ctx.getImageData(0, 0, MODEL_IMG_WIDTH, MODEL_IMG_HEIGHT);

  const area = MODEL_IMG_WIDTH * MODEL_IMG_HEIGHT;
  const tensorData = new Float32Array(3 * area);

  for (let i = 0; i < area; i++) {
    const r = data[i * 4];
    const g = data[i * 4 + 1];
    const b = data[i * 4 + 2];
    tensorData[i] = r / 127.5 - 1.0;
    tensorData[area + i] = g / 127.5 - 1.0;
    tensorData[2 * area + i] = b / 127.5 - 1.0;
  }

  return {
    tensorData,
    previewDataUrl: canvas.toDataURL("image/png"),
  };
}

export async function runPairInference(
  img1Data: Float32Array,
  img2Data: Float32Array
): Promise<ReIDPrediction> {
  const session = await getReIDSession();
  const t1 = new ort.Tensor("float32", img1Data, [1, 3, MODEL_IMG_HEIGHT, MODEL_IMG_WIDTH]);
  const t2 = new ort.Tensor("float32", img2Data, [1, 3, MODEL_IMG_HEIGHT, MODEL_IMG_WIDTH]);

  const start = performance.now();
  const outputs = await session.run({ img1: t1, img2: t2 });
  const inferenceMs = performance.now() - start;

  const probs = outputs.probs.data as Float32Array;
  const probDifferent = Number(probs[0]);
  const probSame = Number(probs[1]);

  return {
    probDifferent,
    probSame,
    isSamePerson: probSame >= 0.5,
    inferenceMs,
  };
}

/**
 * Generates clean synthetic pedestrian-silhouette images (no real CUHK03 student photos)
 * so anyone can test the ONNX pipeline in 1 click without privacy concerns.
 */
export function createSyntheticTestPair(kind: "same" | "different"): {
  viewA: string;
  viewB: string;
} {
  const renderSilhouette = (shirt: string, pants: string, bg: string, shiftX: number) => {
    const c = document.createElement("canvas");
    c.width = 120;
    c.height = 320;
    const ctx = c.getContext("2d")!;
    ctx.fillStyle = bg;
    ctx.fillRect(0, 0, c.width, c.height);

    // Subtle ground shadow
    ctx.fillStyle = "rgba(0,0,0,0.22)";
    ctx.beginPath();
    ctx.ellipse(60 + shiftX, 294, 28, 8, 0, 0, Math.PI * 2);
    ctx.fill();

    // Head
    ctx.fillStyle = "#e2c4a8";
    ctx.beginPath();
    ctx.arc(60 + shiftX, 46, 18, 0, Math.PI * 2);
    ctx.fill();

    // Torso / shirt
    ctx.fillStyle = shirt;
    ctx.fillRect(34 + shiftX, 68, 52, 92);

    // Arms
    ctx.fillRect(22 + shiftX, 72, 10, 72);
    ctx.fillRect(88 + shiftX, 72, 10, 72);

    // Pants / legs
    ctx.fillStyle = pants;
    ctx.fillRect(36 + shiftX, 162, 21, 122);
    ctx.fillRect(63 + shiftX, 162, 21, 122);

    return c.toDataURL("image/png");
  };

  if (kind === "same") {
    return {
      viewA: renderSilhouette("#2563eb", "#1e293b", "#cbd5e1", -4),
      viewB: renderSilhouette("#2563eb", "#1e293b", "#94a3b8", 5),
    };
  }
  return {
    viewA: renderSilhouette("#dc2626", "#1e293b", "#cbd5e1", -3),
    viewB: renderSilhouette("#16a34a", "#d97706", "#94a3b8", 4),
  };
}
