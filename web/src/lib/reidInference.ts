import type * as OrtNS from "onnxruntime-web/wasm";

export const MODEL_IMG_WIDTH = 60;
export const MODEL_IMG_HEIGHT = 160;
export const REID_ENCODER_URL = "/models/reid_encoder.onnx";
export const REID_PAIR_HEAD_URL = "/models/reid_pair_head.onnx";
export const CI_REID_ENCODER_URL = "/models/ci_reid_encoder.onnx";
export const CI_REID_PAIR_HEAD_URL = "/models/ci_reid_pair_head.onnx";
export const FACE_DET_URL = "/models/scrfd_500m.onnx";
export const FACE_REC_URL = "/models/edgeface_xxs.onnx";
export const MODEL_URL = REID_ENCODER_URL;
export const ORT_WASM_LOCAL = "/wasm/";
export const ORT_WASM_CDN = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/";

const FACE_DET_SIZE = 640;
const FACE_ALIGN_SIZE = 112;
const ARC_REF_112: ReadonlyArray<[number, number]> = [
  [38.2946, 51.6963],
  [73.5318, 51.5014],
  [56.0252, 71.7366],
  [41.5493, 92.3655],
  [70.7299, 92.2041],
];

interface InferenceBundle {
  ort: typeof OrtNS;
  encoder: OrtNS.InferenceSession;
  pairHead: OrtNS.InferenceSession;
  faceDet: OrtNS.InferenceSession | null;
  faceRec: OrtNS.InferenceSession | null;
}

interface CIModelBundle {
  ort: typeof OrtNS;
  encoder: OrtNS.InferenceSession;
  pairHead: OrtNS.InferenceSession;
}

interface EncodedBodyBatch {
  e: Float32Array;
  g: Float32Array;
  p: Float32Array;
  conf?: Float32Array;
  batchSize: number;
}

interface DetectedFace {
  normBox: CropBox;
  emb: Float32Array;
  score: number;
}

let ortPromise: Promise<typeof OrtNS> | null = null;
let bundlePromise: Promise<InferenceBundle> | null = null;
let ciBundlePromise: Promise<CIModelBundle> | null = null;

async function getOrt(): Promise<typeof OrtNS> {
  if (!ortPromise) {
    ortPromise = import("onnxruntime-web/wasm");
  }
  return ortPromise;
}

async function fetchModelSession(
  ort: typeof OrtNS,
  url: string
): Promise<OrtNS.InferenceSession> {
  const resp = await fetch(url);
  if (!resp.ok) {
    throw new Error(`Model fetch failed (${url}): HTTP ${resp.status}`);
  }
  const bytes = new Uint8Array(await resp.arrayBuffer());
  return ort.InferenceSession.create(bytes, {
    executionProviders: ["wasm"],
    graphOptimizationLevel: "all",
  });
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
  faceEmb?: Float32Array | null;
}

export interface ReIDPrediction {
  probDifferent: number;
  probSame: number;
  isSamePerson: boolean;
  inferenceMs: number;
  bodyCosine?: number;
  faceVerified?: boolean;
  ciMode?: boolean;
  ciProb?: number;
  matchedVia?: "baseline" | "dual_ci" | "face_body";
}

export interface VideoScanMatch {
  timeSec: number;
  probSame: number;
  cropLabel: string;
  previewDataUrl: string;
  snapshotDataUrl: string;
  bodyCosine?: number;
  headCosine?: number;
  faceVerified?: boolean;
  matchedVia?: "baseline" | "dual_ci" | "face_body";
  status?: "CONFIRMED" | "POTENTIAL" | "NO_MATCH";
}

export interface VideoTrackletEvent {
  startSec: number;
  endSec: number;
  peakSec: number;
  peakProb: number;
  frameCount: number;
  status: "CONFIRMED" | "POTENTIAL";
  cropLabel: string;
}

export const CALIBRATED_PAIR_THRESHOLD = 0.72;
export const CALIBRATED_PAIR_COSINE = 0.25;
export const CALIBRATED_VIDEO_THRESHOLD = 0.72;
export const CALIBRATED_VIDEO_COSINE = 0.32;
export const CALIBRATED_FACE_CONFIRM_PROB = 0.72;
export const CALIBRATED_CI_THRESHOLD = 0.72;
export const CALIBRATED_CI_COSINE = 0.28;
export const CALIBRATED_CI_HEAD_COSINE = 0.25;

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

async function getInferenceBundle(): Promise<InferenceBundle> {
  if (!bundlePromise) {
    bundlePromise = (async () => {
      const ort = await getOrt();
      // Prefer self-hosted /wasm/ assets so offline PWA and CDN-restricted networks succeed; fall back cleanly to CDN
      try {
        const probe = await fetch(`${ORT_WASM_LOCAL}ort-wasm-simd-threaded.wasm`, { method: "HEAD" });
        ort.env.wasm.wasmPaths = probe.ok ? ORT_WASM_LOCAL : ORT_WASM_CDN;
      } catch {
        ort.env.wasm.wasmPaths = ORT_WASM_CDN;
      }
      // Single-threaded WASM works everywhere (static Vercel, iOS Safari, Android Chrome) without COOP/COEP
      ort.env.wasm.numThreads = 1;
      const [encoder, pairHead, faceDet, faceRec] = await Promise.all([
        fetchModelSession(ort, REID_ENCODER_URL),
        fetchModelSession(ort, REID_PAIR_HEAD_URL),
        fetchModelSession(ort, FACE_DET_URL).catch(() => null),
        fetchModelSession(ort, FACE_REC_URL).catch(() => null),
      ]);
      return { ort, encoder, pairHead, faceDet, faceRec };
    })().catch((err) => {
      bundlePromise = null;
      throw err;
    });
  }
  return bundlePromise;
}

export async function getReIDSession(): Promise<OrtNS.InferenceSession> {
  const b = await getInferenceBundle();
  return b.encoder;
}

async function getCIBundle(): Promise<CIModelBundle> {
  if (!ciBundlePromise) {
    ciBundlePromise = (async () => {
      const base = await getInferenceBundle();
      const [encoder, pairHead] = await Promise.all([
        fetchModelSession(base.ort, CI_REID_ENCODER_URL),
        fetchModelSession(base.ort, CI_REID_PAIR_HEAD_URL),
      ]);
      return { ort: base.ort, encoder, pairHead };
    })().catch((err) => {
      ciBundlePromise = null;
      throw err;
    });
  }
  return ciBundlePromise;
}

export async function preloadExperimentalCIModels(): Promise<void> {
  await getCIBundle();
}

function getSourceDims(source: HTMLImageElement | HTMLVideoElement | HTMLCanvasElement): {
  srcW: number;
  srcH: number;
} {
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
  return { srcW, srcH };
}

function drawNormalizedTensor(
  source: HTMLImageElement | HTMLVideoElement | HTMLCanvasElement,
  crop: CropBox,
  canvas: HTMLCanvasElement,
  ctx: CanvasRenderingContext2D,
  outTensor?: Float32Array,
  outOffset = 0
): Float32Array {
  const { srcW, srcH } = getSourceDims(source);
  const sx = Math.max(0, Math.floor(crop.x * srcW));
  const sy = Math.max(0, Math.floor(crop.y * srcH));
  const sw = Math.max(1, Math.floor(crop.w * srcW));
  const sh = Math.max(1, Math.floor(crop.h * srcH));

  ctx.drawImage(source, sx, sy, sw, sh, 0, 0, MODEL_IMG_WIDTH, MODEL_IMG_HEIGHT);
  const { data } = ctx.getImageData(0, 0, MODEL_IMG_WIDTH, MODEL_IMG_HEIGHT);

  const area = MODEL_IMG_WIDTH * MODEL_IMG_HEIGHT;
  const tensorData = outTensor ?? new Float32Array(3 * area);

  for (let i = 0; i < area; i++) {
    tensorData[outOffset + i] = data[i * 4] / 127.5 - 1.0;
    tensorData[outOffset + area + i] = data[i * 4 + 1] / 127.5 - 1.0;
    tensorData[outOffset + 2 * area + i] = data[i * 4 + 2] / 127.5 - 1.0;
  }
  return tensorData;
}

/**
 * Extracts a normalized crop from an Image, Video, or Canvas element, resizes to 60x160 RGB,
 * and returns NCHW Float32Array normalized with (v / 127.5 - 1.0) matching ml/dataset.py.
 */
export function extractPreprocessedTensor(
  source: HTMLImageElement | HTMLVideoElement | HTMLCanvasElement,
  crop: CropBox = CROP_PRESETS.full
): PreprocessedFrame {
  const canvas = document.createElement("canvas");
  canvas.width = MODEL_IMG_WIDTH;
  canvas.height = MODEL_IMG_HEIGHT;
  const ctx = canvas.getContext("2d");
  if (!ctx) throw new Error("2D canvas context unavailable");

  const tensorData = drawNormalizedTensor(source, crop, canvas, ctx);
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
  const frame = extractPreprocessedTensor(img, crop);
  const faceEmb = await extractPrimaryFaceEmbedding(img, crop);
  return { ...frame, faceEmb };
}

async function encodeBodyBatch(
  bundle: Pick<InferenceBundle, "ort" | "encoder">,
  packedTensors: Float32Array,
  batchSize: number
): Promise<EncodedBodyBatch> {
  const tensor = new bundle.ort.Tensor("float32", packedTensors, [
    batchSize,
    3,
    MODEL_IMG_HEIGHT,
    MODEL_IMG_WIDTH,
  ]);
  const outs = await bundle.encoder.run({ img: tensor });
  return {
    e: new Float32Array(outs.e.data as Float32Array),
    g: new Float32Array(outs.g.data as Float32Array),
    p: new Float32Array(outs.p.data as Float32Array),
    conf: outs.conf ? new Float32Array(outs.conf.data as Float32Array) : undefined,
    batchSize,
  };
}

function computeTensorStdL(tensor: Float32Array, offset: number): number {
  const area = MODEL_IMG_WIDTH * MODEL_IMG_HEIGHT;
  let sumL = 0;
  let sumL2 = 0;
  for (let i = 0; i < area; i++) {
    const r = (tensor[offset + i] + 1.0) * 127.5;
    const g = (tensor[offset + area + i] + 1.0) * 127.5;
    const b = (tensor[offset + 2 * area + i] + 1.0) * 127.5;
    const lum = 0.299 * r + 0.587 * g + 0.114 * b;
    sumL += lum;
    sumL2 += lum * lum;
  }
  const meanL = sumL / area;
  return Math.sqrt(Math.max(0, sumL2 / area - meanL * meanL));
}

async function compareBodyBatch(
  bundle: Pick<InferenceBundle, "ort" | "pairHead">,
  target: EncodedBodyBatch,
  cands: EncodedBodyBatch
): Promise<{ probs: Float32Array; cosines: Float32Array; headCosines: Float32Array }> {
  const n = cands.batchSize;
  const e1 = new Float32Array(n * 576);
  const g1 = new Float32Array(n * 256);
  const p1 = new Float32Array(n * 320);
  const cosines = new Float32Array(n);
  const headCosines = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    e1.set(target.e.subarray(0, 576), i * 576);
    g1.set(target.g.subarray(0, 256), i * 256);
    p1.set(target.p.subarray(0, 320), i * 320);
    let dot = 0;
    const base = i * 576;
    for (let d = 0; d < 576; d++) dot += target.e[d] * cands.e[base + d];
    cosines[i] = dot;

    // p layout is row-major [B, 64, 5], so strip 0 (head) sits at c * 5 + 0
    let headDot = 0;
    const pBase = i * 320;
    for (let c = 0; c < 64; c++) {
      headDot += target.p[c * 5] * cands.p[pBase + c * 5];
    }
    headCosines[i] = headDot;
  }
  const feeds: Record<string, OrtNS.Tensor> = {
    e1: new bundle.ort.Tensor("float32", e1, [n, 576]),
    e2: new bundle.ort.Tensor("float32", cands.e, [n, 576]),
    g1: new bundle.ort.Tensor("float32", g1, [n, 256]),
    g2: new bundle.ort.Tensor("float32", cands.g, [n, 256]),
    p1: new bundle.ort.Tensor("float32", p1, [n, 64, 5]),
    p2: new bundle.ort.Tensor("float32", cands.p, [n, 64, 5]),
  };
  if (target.conf && cands.conf) {
    const c1 = new Float32Array(n * 5);
    for (let i = 0; i < n; i++) c1.set(target.conf.subarray(0, 5), i * 5);
    feeds.c1 = new bundle.ort.Tensor("float32", c1, [n, 5]);
    feeds.c2 = new bundle.ort.Tensor("float32", cands.conf, [n, 5]);
  }
  const outs = await bundle.pairHead.run(feeds);
  const rawProbs = outs.probs.data as Float32Array;
  const probs = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    probs[i] = Number(rawProbs[i * 2 + 1]);
  }
  return { probs, cosines, headCosines };
}

function l2Normalize(vec: Float32Array): Float32Array {
  let sq = 0;
  for (let i = 0; i < vec.length; i++) sq += vec[i] * vec[i];
  const inv = 1 / Math.sqrt(sq + 1e-12);
  const out = new Float32Array(vec.length);
  for (let i = 0; i < vec.length; i++) out[i] = vec[i] * inv;
  return out;
}

function cosineSimilarity(a: Float32Array, b: Float32Array): number {
  let dot = 0;
  for (let i = 0; i < a.length; i++) dot += a[i] * b[i];
  return dot;
}

function calibrateFaceCosine(cos: number): number {
  // Strict EdgeFace calibration (center=0.45): rejects 0.25-0.40 lookalikes well below 50%
  return 1 / (1 + Math.exp(-14.0 * (cos - 0.45)));
}

function fuseBodyAndFaceScore(probBody: number, probFace: number | null): number {
  if (probFace === null) return probBody;
  if (probFace >= 0.8) {
    return Math.max(probFace, 0.88 * probFace + 0.12 * probBody);
  }
  if (probFace >= 0.45) {
    return 0.6 * probFace + 0.4 * probBody;
  }
  return 0.85 * probFace + 0.15 * probBody;
}

function createReusableCanvas(w: number, h: number): {
  canvas: HTMLCanvasElement;
  ctx: CanvasRenderingContext2D;
} {
  const canvas = document.createElement("canvas");
  canvas.width = w;
  canvas.height = h;
  return { canvas, ctx: canvas.getContext("2d")! };
}

async function detectFacesSCRFD(
  source: HTMLImageElement | HTMLVideoElement | HTMLCanvasElement,
  crop: CropBox,
  bundle: InferenceBundle,
  detCanvasPair?: { canvas: HTMLCanvasElement; ctx: CanvasRenderingContext2D },
  alignCanvasPair?: { canvas: HTMLCanvasElement; ctx: CanvasRenderingContext2D },
  minScore = 0.5
): Promise<DetectedFace[]> {
  if (!bundle.faceDet || !bundle.faceRec) return [];
  const { srcW, srcH } = getSourceDims(source);
  const sx = Math.max(0, Math.floor(crop.x * srcW));
  const sy = Math.max(0, Math.floor(crop.y * srcH));
  const sw = Math.max(1, Math.floor(crop.w * srcW));
  const sh = Math.max(1, Math.floor(crop.h * srcH));
  if (sw <= 64 && sh <= 168) return [];

  const sc = FACE_DET_SIZE / Math.max(sw, sh);
  const nw = Math.max(1, Math.round(sw * sc));
  const nh = Math.max(1, Math.round(sh * sc));

  const detPair = detCanvasPair ?? createReusableCanvas(FACE_DET_SIZE, FACE_DET_SIZE);
  detPair.ctx.fillStyle = "#000000";
  detPair.ctx.fillRect(0, 0, FACE_DET_SIZE, FACE_DET_SIZE);
  detPair.ctx.drawImage(source, sx, sy, sw, sh, 0, 0, nw, nh);
  const { data } = detPair.ctx.getImageData(0, 0, FACE_DET_SIZE, FACE_DET_SIZE);

  const area = FACE_DET_SIZE * FACE_DET_SIZE;
  const detInput = new Float32Array(3 * area);
  for (let i = 0; i < area; i++) {
    detInput[i] = (data[i * 4] - 127.5) / 128.0;
    detInput[area + i] = (data[i * 4 + 1] - 127.5) / 128.0;
    detInput[2 * area + i] = (data[i * 4 + 2] - 127.5) / 128.0;
  }

  const outs = await bundle.faceDet.run({
    "input.1": new bundle.ort.Tensor("float32", detInput, [1, 3, FACE_DET_SIZE, FACE_DET_SIZE]),
  });

  const heads: Array<{ stride: number; sName: string; bName: string; kName: string }> = [
    { stride: 8, sName: "443", bName: "446", kName: "449" },
    { stride: 16, sName: "468", bName: "471", kName: "474" },
    { stride: 32, sName: "493", bName: "496", kName: "499" },
  ];

  const cands: Array<{ score: number; box: [number, number, number, number]; kps: number[] }> = [];
  for (const h of heads) {
    const scores = outs[h.sName].data as Float32Array;
    const boxes = outs[h.bName].data as Float32Array;
    const kps = outs[h.kName].data as Float32Array;
    const gw = FACE_DET_SIZE / h.stride;
    for (let mi = 0; mi < scores.length; mi++) {
      const score = scores[mi];
      if (score < minScore) continue;
      const cell = Math.floor(mi / 2);
      const cx = (cell % gw) * h.stride;
      const cy = Math.floor(cell / gw) * h.stride;
      const x1 = (cx - boxes[mi * 4] * h.stride) / sc;
      const y1 = (cy - boxes[mi * 4 + 1] * h.stride) / sc;
      const x2 = (cx + boxes[mi * 4 + 2] * h.stride) / sc;
      const y2 = (cy + boxes[mi * 4 + 3] * h.stride) / sc;
      const bw = x2 - x1;
      const bh = y2 - y1;
      if (Math.min(bw, bh) < 20 || bw / Math.max(1, bh) < 0.45 || bw / Math.max(1, bh) > 1.75) continue;

      const srcKps = new Array<number>(10);
      for (let k = 0; k < 5; k++) {
        srcKps[k * 2] = sx + (cx + kps[mi * 10 + k * 2] * h.stride) / sc;
        srcKps[k * 2 + 1] = sy + (cy + kps[mi * 10 + k * 2 + 1] * h.stride) / sc;
      }
      // Reject extreme side-profile or collapsed landmarks where EdgeFace outputs degenerate origin vectors
      const eyesDx = srcKps[2] - srcKps[0];
      const mouthDx = srcKps[8] - srcKps[6];
      const eyesY = (srcKps[1] + srcKps[3]) * 0.5;
      const noseY = srcKps[5];
      const mouthY = (srcKps[7] + srcKps[9]) * 0.5;
      if (eyesDx < 0.18 * bw || mouthDx < 0.12 * bw || eyesY >= noseY || noseY >= mouthY) continue;
      cands.push({ score, box: [x1, y1, x2, y2], kps: srcKps });
    }
  }

  if (cands.length === 0) return [];
  cands.sort((a, b) => b.score - a.score);
  const kept: typeof cands = [];
  for (const c of cands) {
    const b1 = c.box;
    const a1 = (b1[2] - b1[0]) * (b1[3] - b1[1]);
    const overlaps = kept.some((k) => {
      const b2 = k.box;
      const ix = Math.max(0, Math.min(b1[2], b2[2]) - Math.max(b1[0], b2[0]));
      const iy = Math.max(0, Math.min(b1[3], b2[3]) - Math.max(b1[1], b2[1]));
      const inter = ix * iy;
      const a2 = (b2[2] - b2[0]) * (b2[3] - b2[1]);
      return inter / (a1 + a2 - inter + 1e-6) > 0.4;
    });
    if (!overlaps) {
      kept.push(c);
      if (kept.length >= 5) break;
    }
  }

  const alignPair = alignCanvasPair ?? createReusableCanvas(FACE_ALIGN_SIZE, FACE_ALIGN_SIZE);
  const alignArea = FACE_ALIGN_SIZE * FACE_ALIGN_SIZE;
  const alignedPatches: Float32Array[] = [];
  const validKept: typeof kept = [];

  let dmX = 0;
  let dmY = 0;
  for (const [rx, ry] of ARC_REF_112) {
    dmX += rx / 5;
    dmY += ry / 5;
  }

  kept.forEach((f) => {
    let smX = 0;
    let smY = 0;
    for (let k = 0; k < 5; k++) {
      smX += f.kps[k * 2] / 5;
      smY += f.kps[k * 2 + 1] / 5;
    }
    let denom = 1e-9;
    let numA = 0;
    let numB = 0;
    for (let k = 0; k < 5; k++) {
      const scx = f.kps[k * 2] - smX;
      const scy = f.kps[k * 2 + 1] - smY;
      const dcx = ARC_REF_112[k][0] - dmX;
      const dcy = ARC_REF_112[k][1] - dmY;
      denom += scx * scx + scy * scy;
      numA += scx * dcx + scy * dcy;
      numB += scx * dcy - scy * dcx;
    }
    const a = numA / denom;
    const b = numB / denom;
    if (a <= 0.05 || Math.abs(b) > Math.abs(a) * 0.9) return;
    const tx = dmX - (a * smX - b * smY);
    const ty = dmY - (b * smX + a * smY);

    alignPair.ctx.setTransform(1, 0, 0, 1, 0, 0);
    alignPair.ctx.clearRect(0, 0, FACE_ALIGN_SIZE, FACE_ALIGN_SIZE);
    alignPair.ctx.setTransform(a, b, -b, a, tx, ty);
    alignPair.ctx.drawImage(source, 0, 0);
    alignPair.ctx.setTransform(1, 0, 0, 1, 0, 0);

    const { data: faceData } = alignPair.ctx.getImageData(0, 0, FACE_ALIGN_SIZE, FACE_ALIGN_SIZE);
    let sumL = 0;
    let sumL2 = 0;
    for (let p = 0; p < alignArea; p++) {
      const lum = 0.299 * faceData[p * 4] + 0.587 * faceData[p * 4 + 1] + 0.114 * faceData[p * 4 + 2];
      sumL += lum;
      sumL2 += lum * lum;
    }
    const meanL = sumL / alignArea;
    const stdL = Math.sqrt(Math.max(0, sumL2 / alignArea - meanL * meanL));
    if (stdL < 20.0) return;

    const patch = new Float32Array(3 * alignArea);
    for (let p = 0; p < alignArea; p++) {
      patch[p] = (faceData[p * 4] - 127.5) / 127.5;
      patch[alignArea + p] = (faceData[p * 4 + 1] - 127.5) / 127.5;
      patch[2 * alignArea + p] = (faceData[p * 4 + 2] - 127.5) / 127.5;
    }
    alignedPatches.push(patch);
    validKept.push(f);
  });

  if (validKept.length === 0) return [];
  const recBatch = new Float32Array(validKept.length * 3 * alignArea);
  alignedPatches.forEach((patch, idx) => recBatch.set(patch, idx * 3 * alignArea));

  const recOut = await bundle.faceRec.run({
    input: new bundle.ort.Tensor("float32", recBatch, [validKept.length, 3, FACE_ALIGN_SIZE, FACE_ALIGN_SIZE]),
  });
  const allEmb = recOut.embedding.data as Float32Array;

  return validKept.map((f, idx) => {
    const emb = l2Normalize(allEmb.subarray(idx * 512, (idx + 1) * 512));
    const nx1 = clamp01((sx + f.box[0]) / srcW, 0, 1);
    const ny1 = clamp01((sy + f.box[1]) / srcH, 0, 1);
    const nx2 = clamp01((sx + f.box[2]) / srcW, 0, 1);
    const ny2 = clamp01((sy + f.box[3]) / srcH, 0, 1);
    return {
      normBox: { x: nx1, y: ny1, w: Math.max(0.02, nx2 - nx1), h: Math.max(0.02, ny2 - ny1) },
      emb,
      score: f.score,
    };
  });
}

export async function extractPrimaryFaceEmbedding(
  sourceOrUrl: HTMLImageElement | HTMLVideoElement | HTMLCanvasElement | string,
  crop: CropBox = CROP_PRESETS.full
): Promise<Float32Array | null> {
  try {
    const bundle = await getInferenceBundle();
    if (!bundle.faceDet || !bundle.faceRec) return null;
    const source =
      typeof sourceOrUrl === "string" ? await loadImageElement(sourceOrUrl) : sourceOrUrl;
    let faces = await detectFacesSCRFD(source, crop, bundle, undefined, undefined, 0.5);
    if (faces.length === 0) {
      const headZoom: CropBox = {
        x: crop.x + crop.w * 0.08,
        y: crop.y,
        w: crop.w * 0.84,
        h: crop.h * 0.52,
      };
      faces = await detectFacesSCRFD(source, headZoom, bundle, undefined, undefined, 0.46);
    }
    return faces.length > 0 ? faces[0].emb : null;
  } catch {
    return null;
  }
}

function buildPersonBoxFromFace(faceBox: CropBox, aspect: number, idx: number): CropBox {
  const winH = clamp01(faceBox.h * 6.8, 0.45, 0.96);
  const winW = clamp01(Math.max(faceBox.w * 3.4, (winH * 0.375) / Math.max(0.5, aspect)), 0.22, 0.48);
  const cx = faceBox.x + faceBox.w / 2;
  const x = clamp01(cx - winW / 2, 0, 1 - winW);
  const y = clamp01(faceBox.y - faceBox.h * 0.4, 0, 1 - winH);
  return { x, y, w: winW, h: winH, label: `Face+Body #${idx + 1}` };
}

export async function runPairInference(
  img1Data: Float32Array,
  img2Data: Float32Array,
  faceEmb1?: Float32Array | null,
  faceEmb2?: Float32Array | null,
  ciMode = false
): Promise<ReIDPrediction> {
  const bundle = await getInferenceBundle();
  const area3 = 3 * MODEL_IMG_HEIGHT * MODEL_IMG_WIDTH;
  const packed = new Float32Array(2 * area3);
  packed.set(img1Data, 0);
  packed.set(img2Data, area3);

  const slicePair = (enc: EncodedBodyBatch): [EncodedBodyBatch, EncodedBodyBatch] => [
    {
      e: enc.e.subarray(0, 576),
      g: enc.g.subarray(0, 256),
      p: enc.p.subarray(0, 320),
      conf: enc.conf ? enc.conf.subarray(0, 5) : undefined,
      batchSize: 1,
    },
    {
      e: enc.e.subarray(576, 1152),
      g: enc.g.subarray(256, 512),
      p: enc.p.subarray(320, 640),
      conf: enc.conf ? enc.conf.subarray(5, 10) : undefined,
      batchSize: 1,
    },
  ];

  const start = performance.now();
  const enc = await encodeBodyBatch(bundle, packed, 2);
  const [f1, f2] = slicePair(enc);
  const { probs: bodyProbs, cosines } = await compareBodyBatch(bundle, f1, f2);
  const probBody = Number(bodyProbs[0]);
  const bodyCos = Number(cosines[0]);
  const probFace = faceEmb1 && faceEmb2 ? calibrateFaceCosine(cosineSimilarity(faceEmb1, faceEmb2)) : null;
  const faceVerified = probFace !== null && probFace >= CALIBRATED_FACE_CONFIRM_PROB;
  const rawFused = fuseBodyAndFaceScore(probBody, probFace);
  let probSame =
    !faceVerified && probBody >= CALIBRATED_PAIR_THRESHOLD && bodyCos < CALIBRATED_PAIR_COSINE
      ? Math.min(rawFused, 0.49)
      : rawFused;
  let finalCos = bodyCos;
  let ciProb: number | undefined;
  let matchedVia: ReIDPrediction["matchedVia"] = faceVerified ? "face_body" : "baseline";
  let isSame = faceVerified
    ? probSame >= CALIBRATED_PAIR_THRESHOLD
    : probSame >= CALIBRATED_PAIR_THRESHOLD && bodyCos >= CALIBRATED_PAIR_COSINE;

  if (ciMode) {
    const ciBundle = await getCIBundle();
    const ciEnc = await encodeBodyBatch(ciBundle, packed, 2);
    const [cf1, cf2] = slicePair(ciEnc);
    const { probs: ciProbs, cosines: ciCoses, headCosines: ciHeads } = await compareBodyBatch(
      ciBundle,
      cf1,
      cf2
    );
    const rawCiP = Number(ciProbs[0]);
    const ciCos = Number(ciCoses[0]);
    const ciHead = Number(ciHeads[0]);
    const ciHeadOk = ciCos >= CALIBRATED_CI_COSINE && ciHead >= CALIBRATED_CI_HEAD_COSINE;
    const gatedCiP = ciHeadOk ? rawCiP : Math.min(rawCiP, 0.49);
    ciProb = gatedCiP;
    const ciPass = gatedCiP >= CALIBRATED_CI_THRESHOLD && ciHeadOk;
    if (!isSame && (ciPass || (ciHeadOk && gatedCiP > probSame))) {
      probSame = Math.max(probSame, gatedCiP);
      finalCos = Math.max(finalCos, ciCos);
      if (ciPass) {
        isSame = true;
        matchedVia = "dual_ci";
      }
    }
  }
  const inferenceMs = performance.now() - start;

  return {
    probDifferent: 1 - probSame,
    probSame,
    isSamePerson: isSame,
    inferenceMs,
    bodyCosine: finalCos,
    faceVerified,
    ciMode,
    ciProb,
    matchedVia,
  };
}

function clamp01(v: number, min: number, max: number): number {
  return Math.min(max, Math.max(min, v));
}

function buildVideoCandidateCrops(videoW: number, videoH: number, smartMultiCrop: boolean): CropBox[] {
  const aspect = videoW / Math.max(1, videoH);
  if (!smartMultiCrop) {
    return [CROP_PRESETS.full];
  }
  if (aspect < 0.75) {
    return [
      { x: 0.0, y: 0.04, w: 0.54, h: 0.92, label: "Left" },
      { x: 0.23, y: 0.04, w: 0.54, h: 0.92, label: "Center" },
      { x: 0.46, y: 0.04, w: 0.54, h: 0.92, label: "Right" },
      { x: 0.05, y: 0.04, w: 0.56, h: 0.58, label: "Upper-L" },
      { x: 0.39, y: 0.04, w: 0.56, h: 0.58, label: "Upper-R" },
      CROP_PRESETS.full,
    ];
  }

  // Overlapping full-height foreground pedestrian windows (cleanly frame close walkers)
  const colW = clamp01(Math.max(0.36, (videoH * 0.42) / Math.max(1, videoW)), 0.3, 0.48);
  const crops: CropBox[] = [
    { x: 0.02, y: 0.03, w: colW, h: 0.94, label: "Left" },
    { x: clamp01(0.32 - colW / 2, 0.02, 1 - colW), y: 0.03, w: colW, h: 0.94, label: "Mid-Left" },
    { x: clamp01(0.68 - colW / 2, 0.02, 1 - colW), y: 0.03, w: colW, h: 0.94, label: "Mid-Right" },
    { x: Math.max(0.02, 0.98 - colW), y: 0.03, w: colW, h: 0.94, label: "Right" },
  ];

  // Upper/lower pedestrian windows for wide crowd scenes
  if (aspect >= 1.15) {
    const winH = 0.54;
    const winW = clamp01((winH * 0.4) / aspect, 0.18, 0.32);
    const xs = [0.03, 0.5 - winW / 2, Math.max(0.03, 0.97 - winW)];
    const cols = ["L", "C", "R"];
    xs.forEach((x, idx) => {
      crops.push({ x, y: 0.03, w: winW, h: winH, label: `Upper-${cols[idx]}` });
      crops.push({ x, y: 0.43, w: winW, h: winH, label: `Lower-${cols[idx]}` });
    });
  }

  if (aspect <= 1.05) {
    crops.push(CROP_PRESETS.full);
  }
  return crops;
}

function detectMotionPersonCrops(
  curr: Uint8ClampedArray,
  prev: Uint8ClampedArray,
  bufW: number,
  bufH: number
): CropBox[] {
  const gx = 12;
  const gy = 6;
  const cellEnergy = new Float32Array(gx * gy);
  for (let py = 0; py < bufH; py++) {
    const cy = Math.min(gy - 1, Math.floor((py * gy) / bufH));
    for (let px = 0; px < bufW; px++) {
      const idx = (py * bufW + px) * 4;
      const diff =
        Math.abs(curr[idx] - prev[idx]) +
        Math.abs(curr[idx + 1] - prev[idx + 1]) +
        Math.abs(curr[idx + 2] - prev[idx + 2]);
      if (diff > 50) {
        const cx = Math.min(gx - 1, Math.floor((px * gx) / bufW));
        cellEnergy[cy * gx + cx] += diff;
      }
    }
  }

  const maxE = Math.max(...cellEnergy);
  if (maxE < 1500) return [];
  const activeThr = Math.max(1200, maxE * 0.28);

  const visited = new Uint8Array(gx * gy);
  const clusters: Array<{ minX: number; maxX: number; minY: number; maxY: number; mass: number }> = [];

  for (let sy = 0; sy < gy; sy++) {
    for (let sx = 0; sx < gx; sx++) {
      const sIdx = sy * gx + sx;
      if (visited[sIdx] || cellEnergy[sIdx] < activeThr) continue;
      const stack = [[sx, sy]];
      visited[sIdx] = 1;
      let minX = sx;
      let maxX = sx;
      let minY = sy;
      let maxY = sy;
      let mass = 0;
      while (stack.length > 0) {
        const [cx, cy] = stack.pop()!;
        mass += cellEnergy[cy * gx + cx];
        if (cx < minX) minX = cx;
        if (cx > maxX) maxX = cx;
        if (cy < minY) minY = cy;
        if (cy > maxY) maxY = cy;
        for (const [dx, dy] of [[1, 0], [-1, 0], [0, 1], [0, -1]]) {
          const nx = cx + dx;
          const ny = cy + dy;
          if (nx >= 0 && nx < gx && ny >= 0 && ny < gy) {
            const nIdx = ny * gx + nx;
            if (!visited[nIdx] && cellEnergy[nIdx] >= activeThr * 0.65) {
              visited[nIdx] = 1;
              stack.push([nx, ny]);
            }
          }
        }
      }
      clusters.push({ minX, maxX, minY, maxY, mass });
    }
  }

  clusters.sort((a, b) => b.mass - a.mass);
  return clusters.slice(0, 6).map((cl, idx) => {
    const x1 = clamp01(cl.minX / gx - 0.03, 0, 0.9);
    const x2 = clamp01((cl.maxX + 1) / gx + 0.03, x1 + 0.16, 1);
    const y1 = clamp01(cl.minY / gy - 0.06, 0, 0.8);
    const y2 = clamp01((cl.maxY + 1) / gy + 0.08, y1 + 0.35, 1);
    return {
      x: x1,
      y: y1,
      w: x2 - x1,
      h: y2 - y1,
      label: `Motion #${idx + 1}`,
    };
  });
}

export type VideoMatchTier = "CONFIRMED" | "POTENTIAL" | "NO_MATCH";

export function classifyVideoMatch(
  m: Pick<VideoScanMatch, "probSame" | "bodyCosine" | "faceVerified" | "matchedVia">,
  threshold = CALIBRATED_VIDEO_THRESHOLD
): VideoMatchTier {
  const cosFloor = m.matchedVia === "dual_ci" ? CALIBRATED_CI_COSINE : CALIBRATED_VIDEO_COSINE;
  const passesCos =
    Boolean(m.faceVerified) ||
    m.bodyCosine === undefined ||
    m.bodyCosine >= cosFloor;
  if (m.faceVerified && m.probSame >= threshold) {
    return "CONFIRMED";
  }
  if (m.probSame >= threshold && passesCos) {
    return "POTENTIAL";
  }
  return "NO_MATCH";
}

export function groupVideoTracklets(
  timeline: VideoScanMatch[],
  potentialThr = CALIBRATED_VIDEO_THRESHOLD,
  maxGapSec = 3.0
): VideoTrackletEvent[] {
  const hits = timeline
    .map((m) => ({ match: m, tier: classifyVideoMatch(m, potentialThr) }))
    .filter((x) => x.tier !== "NO_MATCH")
    .sort((a, b) => a.match.timeSec - b.match.timeSec);
  if (hits.length === 0) return [];

  const events: VideoTrackletEvent[] = [];
  let cur: VideoTrackletEvent = {
    startSec: hits[0].match.timeSec,
    endSec: hits[0].match.timeSec,
    peakSec: hits[0].match.timeSec,
    peakProb: hits[0].match.probSame,
    frameCount: 1,
    status: hits[0].tier === "CONFIRMED" ? "CONFIRMED" : "POTENTIAL",
    cropLabel: hits[0].match.cropLabel,
  };

  for (let i = 1; i < hits.length; i++) {
    const { match: h, tier } = hits[i];
    if (h.timeSec - cur.endSec <= maxGapSec) {
      cur.endSec = h.timeSec;
      cur.frameCount += 1;
      if (tier === "CONFIRMED") cur.status = "CONFIRMED";
      if (h.probSame > cur.peakProb) {
        cur.peakProb = h.probSame;
        cur.peakSec = h.timeSec;
        cur.cropLabel = h.cropLabel;
      }
    } else {
      events.push(cur);
      cur = {
        startSec: h.timeSec,
        endSec: h.timeSec,
        peakSec: h.timeSec,
        peakProb: h.probSame,
        frameCount: 1,
        status: tier === "CONFIRMED" ? "CONFIRMED" : "POTENTIAL",
        cropLabel: h.cropLabel,
      };
    }
  }
  events.push(cur);
  return events.sort((a, b) => b.peakProb - a.peakProb);
}

export const MAX_VIDEO_SCAN_SAMPLES = 150;

function seekVideo(video: HTMLVideoElement, timeSec: number): Promise<void> {
  return new Promise((resolve, reject) => {
    const timer = window.setTimeout(() => {
      cleanup();
      reject(new Error("Video frame seek timed out (unsupported codec or corrupt stream)"));
    }, 8000);
    const onSeeked = () => {
      cleanup();
      resolve();
    };
    const onError = () => {
      cleanup();
      reject(new Error("Video seek failed"));
    };
    const cleanup = () => {
      window.clearTimeout(timer);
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
  targetFaceEmb?: Float32Array | null;
  targetSnapshotUrl?: string | null;
  targetCrop?: CropBox;
  stepSec: number;
  smartMultiCrop: boolean;
  ciMode?: boolean;
  onProgress: (done: number, total: number) => void;
  signal: AbortSignal;
}): Promise<{
  duration: number;
  effectiveStepSec: number;
  capped: boolean;
  timeline: VideoScanMatch[];
}> {
  const bundle = await getInferenceBundle();
  const ciBundle = opts.ciMode ? await getCIBundle() : null;
  const [targetBody, targetCIBody] = await Promise.all([
    encodeBodyBatch(bundle, opts.targetTensor, 1),
    ciBundle ? encodeBodyBatch(ciBundle, opts.targetTensor, 1) : Promise.resolve(null),
  ]);

  const targetFaceEmb: Float32Array | null =
    opts.targetFaceEmb !== undefined
      ? opts.targetFaceEmb
      : opts.targetSnapshotUrl
      ? await extractPrimaryFaceEmbedding(opts.targetSnapshotUrl, opts.targetCrop ?? CROP_PRESETS.full)
      : null;

  const video = document.createElement("video");
  video.muted = true;
  video.playsInline = true;
  video.preload = "auto";
  video.src = opts.videoUrl;

  await new Promise<void>((resolve, reject) => {
    video.onloadeddata = () => resolve();
    video.onerror = () =>
      reject(new Error("Could not decode video file. Use standard MP4 (H.264) or WebM."));
  });

  if (!Number.isFinite(video.duration) || video.duration <= 0 || !video.videoWidth || !video.videoHeight) {
    throw new Error("Unsupported or unreadable video stream metadata.");
  }

  const duration = Math.max(0.1, video.duration);
  const rawSteps = Math.ceil(duration / Math.max(0.2, opts.stepSec));
  const capped = rawSteps > MAX_VIDEO_SCAN_SAMPLES;
  const effectiveStepSec = capped
    ? Number((duration / MAX_VIDEO_SCAN_SAMPLES).toFixed(2))
    : opts.stepSec;

  const timestamps: number[] = [];
  for (let t = 0; t < duration - 0.05 && timestamps.length < MAX_VIDEO_SCAN_SAMPLES; t += effectiveStepSec) {
    timestamps.push(Number(t.toFixed(2)));
  }
  if (timestamps.length === 0) timestamps.push(0);

  const baseCrops = buildVideoCandidateCrops(video.videoWidth, video.videoHeight, opts.smartMultiCrop);
  const aspect = video.videoWidth / Math.max(1, video.videoHeight);

  const workPair = createReusableCanvas(MODEL_IMG_WIDTH, MODEL_IMG_HEIGHT);
  const detPair = createReusableCanvas(FACE_DET_SIZE, FACE_DET_SIZE);
  const alignPair = createReusableCanvas(FACE_ALIGN_SIZE, FACE_ALIGN_SIZE);

  const motionW = 120;
  const motionH = 68;
  const motionPair = createReusableCanvas(motionW, motionH);
  let prevMotionData: Uint8ClampedArray | null = null;

  const snapH = Math.max(120, Math.round((240 * video.videoHeight) / Math.max(1, video.videoWidth)));
  const snapPair = createReusableCanvas(240, snapH);

  const area3 = 3 * MODEL_IMG_HEIGHT * MODEL_IMG_WIDTH;
  const timeline: VideoScanMatch[] = [];
  const baseFallbacks: Array<{ prob: number; cos: number; crop: CropBox | null }> = [];

  for (let i = 0; i < timestamps.length; i++) {
    if (opts.signal.aborted) break;
    const t = timestamps[i];
    await seekVideo(video, t);

    let bestScore = -1;
    let bestCos = 0;
    let bestHeadCos = 0;
    let bestMatchedVia: VideoScanMatch["matchedVia"] = "baseline";
    let bestBaseFallback = 0;
    let bestBaseFallbackCos = 0;
    let bestBaseCrop: CropBox | null = null;
    let bestFaceVerified = false;
    let bestCrop: CropBox | null = null;
    let bestFaceHighlight: CropBox | null = null;

    // Path A: Fast face-guided detection + full-body box extraction (enables multi-cue identity confirmation)
    if (targetFaceEmb && bundle.faceDet && bundle.faceRec) {
      const faces = await detectFacesSCRFD(video, CROP_PRESETS.full, bundle, detPair, alignPair, 0.5);
      if (faces.length > 0) {
        const personBoxes = faces.map((f, idx) => buildPersonBoxFromFace(f.normBox, aspect, idx));
        const packed = new Float32Array(personBoxes.length * area3);
        personBoxes.forEach((box, idx) => {
          drawNormalizedTensor(video, box, workPair.canvas, workPair.ctx, packed, idx * area3);
        });
        const candBodies = await encodeBodyBatch(bundle, packed, personBoxes.length);
        const { probs: bodyProbs, cosines } = await compareBodyBatch(bundle, targetBody, candBodies);
        for (let idx = 0; idx < faces.length; idx++) {
          const probFace = calibrateFaceCosine(cosineSimilarity(targetFaceEmb, faces[idx].emb));
          const fused = fuseBodyAndFaceScore(Number(bodyProbs[idx]), probFace);
          if (fused > bestScore) {
            bestScore = fused;
            bestCos = Number(cosines[idx]);
            bestFaceVerified = probFace >= CALIBRATED_FACE_CONFIRM_PROB && fused >= CALIBRATED_VIDEO_THRESHOLD;
            bestMatchedVia = bestFaceVerified ? "face_body" : "baseline";
            bestBaseFallback = fused;
            bestBaseFallbackCos = Number(cosines[idx]);
            bestBaseCrop = personBoxes[idx];
            bestCrop = personBoxes[idx];
            bestFaceHighlight = faces[idx].normBox;
          }
        }
      }
    }

    // Path B: Motion + overlapping body Re-ID scan whenever no face-verified match was found
    if (!bestFaceVerified) {
      let rawCrops = baseCrops;
      if (opts.smartMultiCrop) {
        motionPair.ctx.drawImage(video, 0, 0, motionW, motionH);
        const currMotionData = new Uint8ClampedArray(
          motionPair.ctx.getImageData(0, 0, motionW, motionH).data
        );
        if (prevMotionData) {
          const motionCrops = detectMotionPersonCrops(currMotionData, prevMotionData, motionW, motionH);
          if (motionCrops.length > 0) {
            rawCrops = [...motionCrops, ...baseCrops];
          }
        }
        prevMotionData = currMotionData;
      }

      // Filter invalid/tiny/low-contrast background crops before running ONNX encoder
      const validCrops: CropBox[] = [];
      const validTensors: Float32Array[] = [];
      for (const crop of rawCrops) {
        const pxW = crop.w * video.videoWidth;
        const pxH = crop.h * video.videoHeight;
        if (pxW < 20 || pxH < 48 || (aspect >= 0.9 && pxH < pxW * 1.1)) continue;
        const tBuf = new Float32Array(area3);
        drawNormalizedTensor(video, crop, workPair.canvas, workPair.ctx, tBuf, 0);
        if (computeTensorStdL(tBuf, 0) < 18.0) continue;
        validCrops.push(crop);
        validTensors.push(tBuf);
      }

      if (validCrops.length > 0) {
        const packed = new Float32Array(validCrops.length * area3);
        validTensors.forEach((buf, idx) => packed.set(buf, idx * area3));
        const candBodies = await encodeBodyBatch(bundle, packed, validCrops.length);
        const { probs: bodyProbs, cosines } = await compareBodyBatch(bundle, targetBody, candBodies);

        let ciProbs: Float32Array | null = null;
        let ciCosines: Float32Array | null = null;
        let ciHeads: Float32Array | null = null;
        if (ciBundle && targetCIBody) {
          const candCIBodies = await encodeBodyBatch(ciBundle, packed, validCrops.length);
          const ciOut = await compareBodyBatch(ciBundle, targetCIBody, candCIBodies);
          ciProbs = ciOut.probs;
          ciCosines = ciOut.cosines;
          ciHeads = ciOut.headCosines;
        }

        for (let idx = 0; idx < validCrops.length; idx++) {
          const rawP = Number(bodyProbs[idx]);
          const cos = Number(cosines[idx]);
          const gatedBaseP = cos >= CALIBRATED_VIDEO_COSINE ? rawP : Math.min(rawP, 0.49);
          if (gatedBaseP > bestBaseFallback) {
            bestBaseFallback = gatedBaseP;
            bestBaseFallbackCos = cos;
            bestBaseCrop = validCrops[idx];
          }

          let candScore = gatedBaseP;
          let candCos = cos;
          let candHead = 0;
          let candVia: VideoScanMatch["matchedVia"] = "baseline";
          if (ciProbs && ciCosines && ciHeads) {
            const rawCi = Number(ciProbs[idx]);
            const cosCi = Number(ciCosines[idx]);
            const headCi = Number(ciHeads[idx]);
            const ciOk = cosCi >= CALIBRATED_CI_COSINE && headCi >= CALIBRATED_CI_HEAD_COSINE;
            const gatedCi = ciOk ? rawCi : Math.min(rawCi, 0.49);
            const basePassed = gatedBaseP >= CALIBRATED_VIDEO_THRESHOLD && cos >= CALIBRATED_VIDEO_COSINE;
            if (!basePassed && gatedCi > candScore) {
              candScore = gatedCi;
              candCos = cosCi;
              candHead = headCi;
              candVia = "dual_ci";
            }
          }

          if (candScore > bestScore) {
            bestScore = candScore;
            bestCos = candCos;
            bestHeadCos = candHead;
            bestMatchedVia = candVia;
            bestFaceVerified = false;
            bestCrop = validCrops[idx];
            bestFaceHighlight = null;
          }
        }
      }
    }

    if (bestCrop) {
      const cosFloor = bestMatchedVia === "dual_ci" ? CALIBRATED_CI_COSINE : CALIBRATED_VIDEO_COSINE;
      const thrFloor = bestMatchedVia === "dual_ci" ? CALIBRATED_CI_THRESHOLD : CALIBRATED_VIDEO_THRESHOLD;
      const status: "CONFIRMED" | "POTENTIAL" | "NO_MATCH" = bestFaceVerified
        ? "CONFIRMED"
        : bestScore >= thrFloor && bestCos >= cosFloor
        ? "POTENTIAL"
        : "NO_MATCH";
      drawNormalizedTensor(video, bestCrop, workPair.canvas, workPair.ctx);
      snapPair.ctx.drawImage(video, 0, 0, snapPair.canvas.width, snapPair.canvas.height);
      if (bestCrop.w < 0.99 || bestCrop.h < 0.99) {
        snapPair.ctx.strokeStyle =
          status === "CONFIRMED" ? "#16a34a" : status === "POTENTIAL" ? "#0d9488" : "#64748b";
        snapPair.ctx.lineWidth = 2.5;
        snapPair.ctx.strokeRect(
          bestCrop.x * snapPair.canvas.width,
          bestCrop.y * snapPair.canvas.height,
          bestCrop.w * snapPair.canvas.width,
          bestCrop.h * snapPair.canvas.height
        );
      }
      if (bestFaceHighlight) {
        snapPair.ctx.strokeStyle = bestFaceVerified ? "#22c55e" : "#f59e0b";
        snapPair.ctx.lineWidth = 2;
        snapPair.ctx.strokeRect(
          bestFaceHighlight.x * snapPair.canvas.width,
          bestFaceHighlight.y * snapPair.canvas.height,
          bestFaceHighlight.w * snapPair.canvas.width,
          bestFaceHighlight.h * snapPair.canvas.height
        );
      }
      timeline.push({
        timeSec: t,
        probSame: bestScore,
        cropLabel: bestCrop.label ?? "Full",
        previewDataUrl: workPair.canvas.toDataURL("image/png"),
        snapshotDataUrl: snapPair.canvas.toDataURL("image/jpeg", 0.72),
        bodyCosine: Number(bestCos.toFixed(4)),
        headCosine: bestHeadCos ? Number(bestHeadCos.toFixed(4)) : undefined,
        faceVerified: bestFaceVerified,
        matchedVia: bestMatchedVia,
        status,
      });
      baseFallbacks.push({ prob: bestBaseFallback, cos: bestBaseFallbackCos, crop: bestBaseCrop });
    }
    opts.onProgress(i + 1, timestamps.length);
  }

  // Tracklet >=2 consistency safeguard for Dual-CI alerts: suppress isolated single-frame spikes
  if (opts.ciMode && timeline.length > 0) {
    const qualifyingTimes = timeline
      .filter((m) => classifyVideoMatch(m, CALIBRATED_CI_THRESHOLD) !== "NO_MATCH")
      .map((m) => m.timeSec);
    for (let idx = 0; idx < timeline.length; idx++) {
      const m = timeline[idx];
      if (m.matchedVia === "dual_ci" && m.status !== "NO_MATCH") {
        const nbrs = qualifyingTimes.filter((qt) => Math.abs(qt - m.timeSec) <= 3.5).length;
        if (nbrs < 2) {
          const fb = baseFallbacks[idx];
          m.probSame = fb.prob;
          m.bodyCosine = Number(fb.cos.toFixed(4));
          m.matchedVia = "baseline";
          m.status = classifyVideoMatch(m, CALIBRATED_VIDEO_THRESHOLD);
        }
      }
    }
  }

  video.src = "";
  return { duration, effectiveStepSec, capped, timeline };
}
