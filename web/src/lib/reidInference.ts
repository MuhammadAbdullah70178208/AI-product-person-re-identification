import type * as OrtNS from "onnxruntime-web/wasm";

export const MODEL_IMG_WIDTH = 60;
export const MODEL_IMG_HEIGHT = 160;
export const MODEL_URL = "/models/reid_ahmed2015.onnx";
export const ORT_WASM_CDN = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/";

let ortPromise: Promise<typeof OrtNS> | null = null;
let sessionPromise: Promise<OrtNS.InferenceSession> | null = null;

async function getOrt(): Promise<typeof OrtNS> {
  if (!ortPromise) {
    ortPromise = import("onnxruntime-web/wasm");
  }
  return ortPromise;
}

export interface CropBox {
  x: number; // normalized [0..1]
  y: number;
  w: number;
  h: number;
  label?: string;
}

export type CropPreset = "full" | "center" | "left" | "right";

export interface PreprocessedFrame {
  tensorData: Float32Array;
  previewDataUrl: string;
}

export interface ReIDPrediction {
  probDifferent: number;
  probSame: number;
  isSamePerson: boolean;
  inferenceMs: number;
}

export interface VideoScanMatch {
  timeSec: number;
  probSame: number;
  cropLabel: string;
  previewDataUrl: string;
  snapshotDataUrl: string;
}

export const CROP_PRESETS: Record<CropPreset, CropBox> = {
  full: { x: 0, y: 0, w: 1, h: 1, label: "Full" },
  center: { x: 0.25, y: 0.04, w: 0.5, h: 0.92, label: "Center" },
  left: { x: 0.04, y: 0.04, w: 0.45, h: 0.92, label: "Left" },
  right: { x: 0.51, y: 0.04, w: 0.45, h: 0.92, label: "Right" },
};

export function formatSec(sec: number): string {
  const mins = Math.floor(sec / 60);
  const rem = (sec % 60).toFixed(1).padStart(4, "0");
  return `${String(mins).padStart(2, "0")}:${rem}`;
}

export async function getReIDSession(): Promise<OrtNS.InferenceSession> {
  if (!sessionPromise) {
    sessionPromise = (async () => {
      const ort = await getOrt();
      ort.env.wasm.wasmPaths = ORT_WASM_CDN;
      // Single-threaded WASM works everywhere (static Vercel, iOS Safari, Android Chrome) without COOP/COEP
      ort.env.wasm.numThreads = 1;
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
 * Extracts a normalized crop from an Image, Video, or Canvas element, resizes to 60x160 RGB,
 * and returns NCHW Float32Array normalized with (v / 127.5 - 1.0) matching ml/dataset.py.
 */
export function extractPreprocessedTensor(
  source: HTMLImageElement | HTMLVideoElement | HTMLCanvasElement,
  crop: CropBox = CROP_PRESETS.full
): PreprocessedFrame {
  const srcW =
    source instanceof HTMLVideoElement
      ? source.videoWidth
      : source instanceof HTMLImageElement
      ? source.naturalWidth
      : source.width;
  const srcH =
    source instanceof HTMLVideoElement
      ? source.videoHeight
      : source instanceof HTMLImageElement
      ? source.naturalHeight
      : source.height;

  if (!srcW || !srcH) {
    throw new Error("Source media has zero dimensions");
  }

  const sx = Math.max(0, Math.floor(crop.x * srcW));
  const sy = Math.max(0, Math.floor(crop.y * srcH));
  const sw = Math.max(1, Math.floor(crop.w * srcW));
  const sh = Math.max(1, Math.floor(crop.h * srcH));

  const canvas = document.createElement("canvas");
  canvas.width = MODEL_IMG_WIDTH;
  canvas.height = MODEL_IMG_HEIGHT;
  const ctx = canvas.getContext("2d");
  if (!ctx) throw new Error("2D canvas context unavailable");

  ctx.drawImage(source, sx, sy, sw, sh, 0, 0, MODEL_IMG_WIDTH, MODEL_IMG_HEIGHT);
  const { data } = ctx.getImageData(0, 0, MODEL_IMG_WIDTH, MODEL_IMG_HEIGHT);

  const area = MODEL_IMG_WIDTH * MODEL_IMG_HEIGHT;
  const tensorData = new Float32Array(3 * area);

  for (let i = 0; i < area; i++) {
    tensorData[i] = data[i * 4] / 127.5 - 1.0;
    tensorData[area + i] = data[i * 4 + 1] / 127.5 - 1.0;
    tensorData[2 * area + i] = data[i * 4 + 2] / 127.5 - 1.0;
  }

  return {
    tensorData,
    previewDataUrl: canvas.toDataURL("image/png"),
  };
}

export async function loadImageElement(srcUrl: string): Promise<HTMLImageElement> {
  return new Promise((resolve, reject) => {
    const el = new Image();
    el.crossOrigin = "anonymous";
    el.onload = () => resolve(el);
    el.onerror = () => reject(new Error("Could not decode image"));
    el.src = srcUrl;
  });
}

export async function preprocessImageSource(
  srcUrl: string,
  crop: CropBox = CROP_PRESETS.full
): Promise<PreprocessedFrame> {
  const img = await loadImageElement(srcUrl);
  return extractPreprocessedTensor(img, crop);
}

export async function runPairInference(
  img1Data: Float32Array,
  img2Data: Float32Array
): Promise<ReIDPrediction> {
  const [ort, session] = await Promise.all([getOrt(), getReIDSession()]);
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

function buildVideoCandidateCrops(videoW: number, videoH: number, smartMultiCrop: boolean): CropBox[] {
  if (!smartMultiCrop || videoW / Math.max(1, videoH) < 0.75) {
    return [CROP_PRESETS.full];
  }
  // Pedestrian 3:8 aspect windows across wide frames + full frame
  const cropW = Math.min(0.45, Math.max(0.24, (videoH * 0.375) / Math.max(1, videoW)));
  const positions = [0.05, 0.5 - cropW / 2, Math.max(0.05, 0.95 - cropW)];
  return [
    { x: positions[0], y: 0.04, w: cropW, h: 0.92, label: "Left" },
    { x: positions[1], y: 0.04, w: cropW, h: 0.92, label: "Center" },
    { x: positions[2], y: 0.04, w: cropW, h: 0.92, label: "Right" },
    CROP_PRESETS.full,
  ];
}

function seekVideo(video: HTMLVideoElement, timeSec: number): Promise<void> {
  return new Promise((resolve, reject) => {
    const onSeeked = () => {
      cleanup();
      resolve();
    };
    const onError = () => {
      cleanup();
      reject(new Error("Video seek failed"));
    };
    const cleanup = () => {
      video.removeEventListener("seeked", onSeeked);
      video.removeEventListener("error", onError);
    };
    video.addEventListener("seeked", onSeeked, { once: true });
    video.addEventListener("error", onError, { once: true });
    video.currentTime = timeSec;
  });
}

export async function scanVideoForPerson(opts: {
  videoUrl: string;
  targetTensor: Float32Array;
  stepSec: number;
  smartMultiCrop: boolean;
  onProgress: (done: number, total: number) => void;
  signal: AbortSignal;
}): Promise<{ duration: number; timeline: VideoScanMatch[] }> {
  const video = document.createElement("video");
  video.muted = true;
  video.playsInline = true;
  video.preload = "auto";
  video.src = opts.videoUrl;

  await new Promise<void>((resolve, reject) => {
    video.onloadeddata = () => resolve();
    video.onerror = () => reject(new Error("Could not load video file"));
  });

  const duration = Math.max(0.1, video.duration || 1);
  const timestamps: number[] = [];
  for (let t = 0; t < duration - 0.05; t += opts.stepSec) {
    timestamps.push(Number(t.toFixed(2)));
  }
  if (timestamps.length === 0) timestamps.push(0);

  const crops = buildVideoCandidateCrops(video.videoWidth, video.videoHeight, opts.smartMultiCrop);

  const snapCanvas = document.createElement("canvas");
  snapCanvas.width = 240;
  snapCanvas.height = Math.max(120, Math.round((240 * video.videoHeight) / Math.max(1, video.videoWidth)));
  const snapCtx = snapCanvas.getContext("2d")!;

  const timeline: VideoScanMatch[] = [];
  for (let i = 0; i < timestamps.length; i++) {
    if (opts.signal.aborted) break;
    const t = timestamps[i];
    await seekVideo(video, t);

    let best: VideoScanMatch | null = null;
    for (const crop of crops) {
      const frame = extractPreprocessedTensor(video, crop);
      const pred = await runPairInference(opts.targetTensor, frame.tensorData);
      if (!best || pred.probSame > best.probSame) {
        snapCtx.drawImage(video, 0, 0, snapCanvas.width, snapCanvas.height);
        best = {
          timeSec: t,
          probSame: pred.probSame,
          cropLabel: crop.label ?? "Full",
          previewDataUrl: frame.previewDataUrl,
          snapshotDataUrl: snapCanvas.toDataURL("image/jpeg", 0.72),
        };
      }
    }
    if (best) timeline.push(best);
    opts.onProgress(i + 1, timestamps.length);
  }

  video.src = "";
  return { duration, timeline };
}

function drawPedestrian(
  ctx: CanvasRenderingContext2D,
  cx: number,
  shirt: string,
  pants: string,
  h: number
) {
  const scale = h / 320;
  ctx.save();
  ctx.translate(cx, 0);
  ctx.scale(scale, scale);

  ctx.fillStyle = "rgba(0,0,0,0.2)";
  ctx.beginPath();
  ctx.ellipse(0, 294, 28, 8, 0, 0, Math.PI * 2);
  ctx.fill();

  ctx.fillStyle = "#e2c4a8";
  ctx.beginPath();
  ctx.arc(0, 46, 18, 0, Math.PI * 2);
  ctx.fill();

  ctx.fillStyle = shirt;
  ctx.fillRect(-26, 68, 52, 92);
  ctx.fillRect(-38, 72, 10, 72);
  ctx.fillRect(28, 72, 10, 72);

  ctx.fillStyle = pants;
  ctx.fillRect(-24, 162, 21, 122);
  ctx.fillRect(3, 162, 21, 122);
  ctx.restore();
}

function renderPedestrianCard(shirt: string, pants: string, bg: string, shiftX: number): string {
  const c = document.createElement("canvas");
  c.width = 120;
  c.height = 320;
  const ctx = c.getContext("2d")!;
  ctx.fillStyle = bg;
  ctx.fillRect(0, 0, c.width, c.height);
  drawPedestrian(ctx, 60 + shiftX, shirt, pants, c.height);
  return c.toDataURL("image/png");
}

export function createSyntheticTestPair(kind: "same" | "different"): {
  viewA: string;
  viewB: string;
} {
  if (kind === "same") {
    return {
      viewA: renderPedestrianCard("#2563eb", "#1e293b", "#cbd5e1", -4),
      viewB: renderPedestrianCard("#2563eb", "#1e293b", "#94a3b8", 5),
    };
  }
  return {
    viewA: renderPedestrianCard("#dc2626", "#1e293b", "#cbd5e1", -3),
    viewB: renderPedestrianCard("#16a34a", "#d97706", "#94a3b8", 4),
  };
}

export function createSyntheticGalleryProbes(): {
  queryUrl: string;
  candidates: Array<{ id: string; label: string; imageUrl: string }>;
} {
  return {
    queryUrl: renderPedestrianCard("#2563eb", "#1e293b", "#cbd5e1", -4),
    candidates: [
      {
        id: "cand_0412",
        label: "ID #0412",
        imageUrl: renderPedestrianCard("#2563eb", "#1e293b", "#94a3b8", 5),
      },
      {
        id: "cand_0189",
        label: "ID #0189",
        imageUrl: renderPedestrianCard("#2563eb", "#a16207", "#cbd5e1", 3),
      },
      {
        id: "cand_0724",
        label: "ID #0724",
        imageUrl: renderPedestrianCard("#0f766e", "#38bdf8", "#e2e8f0", -2),
      },
      {
        id: "cand_0951",
        label: "ID #0951",
        imageUrl: renderPedestrianCard("#9f1239", "#334155", "#94a3b8", 4),
      },
    ],
  };
}

/**
 * Generates an in-browser 4-second synthetic WebM demo video (blue person in first half,
 * red/amber person in second half) + matching blue target photo for 1-click Video Search demo.
 */
export async function createSyntheticDemoVideo(): Promise<{
  targetImageUrl: string;
  videoUrl: string;
}> {
  const targetCanvas = document.createElement("canvas");
  targetCanvas.width = 120;
  targetCanvas.height = 320;
  const tCtx = targetCanvas.getContext("2d")!;
  tCtx.fillStyle = "#cbd5e1";
  tCtx.fillRect(0, 0, 120, 320);
  drawPedestrian(tCtx, 60, "#2563eb", "#1e293b", 320);
  const targetImageUrl = targetCanvas.toDataURL("image/png");

  if (typeof MediaRecorder === "undefined") {
    throw new Error("This browser cannot synthesize demo WebM videos — please upload your own MP4/WebM video.");
  }

  const canvas = document.createElement("canvas");
  canvas.width = 480;
  canvas.height = 320;
  const ctx = canvas.getContext("2d")!;

  const stream = canvas.captureStream(15);
  const mimeType = MediaRecorder.isTypeSupported("video/webm;codecs=vp8")
    ? "video/webm;codecs=vp8"
    : "video/webm";
  const recorder = new MediaRecorder(stream, { mimeType });
  const chunks: BlobPart[] = [];
  recorder.ondataavailable = (e) => {
    if (e.data.size > 0) chunks.push(e.data);
  };

  const done = new Promise<string>((resolve) => {
    recorder.onstop = () => {
      const blob = new Blob(chunks, { type: "video/webm" });
      resolve(URL.createObjectURL(blob));
    };
  });

  recorder.start();
  const totalFrames = 60; // 4 seconds at 15fps
  for (let f = 0; f < totalFrames; f++) {
    ctx.fillStyle = "#94a3b8";
    ctx.fillRect(0, 0, 480, 320);
    ctx.fillStyle = "#475569";
    ctx.fillRect(0, 285, 480, 35);

    if (f < 30) {
      const x = 90 + (f / 30) * 180;
      drawPedestrian(ctx, x, "#2563eb", "#1e293b", 320);
    } else {
      const x = 180 + ((f - 30) / 30) * 200;
      drawPedestrian(ctx, x, "#dc2626", "#d97706", 320);
    }
    await new Promise((r) => setTimeout(r, 45));
  }
  recorder.stop();
  const videoUrl = await done;
  return { targetImageUrl, videoUrl };
}
