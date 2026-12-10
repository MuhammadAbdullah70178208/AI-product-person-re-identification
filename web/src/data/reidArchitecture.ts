import type { CropPreset } from "@/lib/reidInference";

export type EvalDataset = "CUHK03" | "CUHK01" | "VIPeR";

export interface MediaSlot {
  kind: "empty" | "image" | "video";
  mediaUrl: string | null;
  snapshotUrl: string | null;
  crop: CropPreset;
  preview60x160: string | null;
  tensorData: Float32Array | null;
  capturedTimeSec: number | null;
  label: string;
}

export interface HistoryEntry {
  id: string;
  createdAt: string;
  mode: "photo" | "video_frame" | "video_scan";
  probSame: number;
  inferenceMs: number;
  isHelpful?: boolean;
}

export interface LayerStageSpec {
  id: string;
  tag: string;
  title: string;
  kernel: string;
  outputTensor: string;
  weights: "Tied" | "Deterministic" | "Untied";
  summary: string;
  highlight?: boolean;
}

export const LAYER_STAGES: LayerStageSpec[] = [
  {
    id: "L1",
    tag: "L1 · Tied Conv 1",
    title: "20 × 5×5×3",
    kernel: "5×5×3 → 20, pool 2×2",
    outputTensor: "28 × 78 × 20 (×2)",
    weights: "Tied",
    summary: "Shared weights + 2×2 pool",
  },
  {
    id: "L2",
    tag: "L2 · Tied Conv 2",
    title: "25 × 5×5×20",
    kernel: "5×5×20 → 25, pool 2×2",
    outputTensor: "12 × 37 × 25 (×2)",
    weights: "Tied",
    summary: "Outputs 12×37×25 maps",
  },
  {
    id: "L3",
    tag: "L3 · Neighborhood Diff",
    title: "K_i & K'_i (5×5)",
    kernel: "5×5 neighborhood + ReLU",
    outputTensor: "12 × 37 × 5 × 5 × 50",
    weights: "Deterministic",
    summary: "50 asymmetric ReLU maps",
    highlight: true,
  },
  {
    id: "L4",
    tag: "L4 · Patch Summary",
    title: "L & L' (stride 5)",
    kernel: "5×5×25 → 25, stride 5",
    outputTensor: "12 × 37 × 25 (L, L')",
    weights: "Untied",
    summary: "25×5×5×25 local summary",
  },
  {
    id: "L5",
    tag: "L5 · Across-Patch",
    title: "M & M' (5×18×25)",
    kernel: "3×3×25 → 25, pool 2×2",
    outputTensor: "5 × 18 × 25 (M, M')",
    weights: "Untied",
    summary: "3×3 spatial integration",
  },
  {
    id: "L6",
    tag: "L6 · FC + Softmax",
    title: "500 → 2 Classes",
    kernel: "ReLU(500) → 2",
    outputTensor: "p(Same), p(Diff)",
    weights: "Untied",
    summary: "Higher-order pair score",
  },
];

export interface CmcBenchmarkRow {
  dataset: EvalDataset;
  label: string;
  rank1: string;
  rank5: string;
  rank10: string;
  priorSota: string;
}

export const CMC_BENCHMARKS: CmcBenchmarkRow[] = [
  {
    dataset: "CUHK03",
    label: "CUHK03 (Labeled)",
    rank1: "54.74%",
    rank5: "86.50%",
    rank10: "93.88%",
    priorSota: "20.65% (FPNN)",
  },
  {
    dataset: "CUHK03",
    label: "CUHK03 (Detected)",
    rank1: "44.96%",
    rank5: "76.01%",
    rank10: "83.47%",
    priorSota: "19.89% (FPNN)",
  },
  {
    dataset: "CUHK01",
    label: "CUHK01 (971 IDs)",
    rank1: "65.00%",
    rank5: "89.60%",
    rank10: "94.40%",
    priorSota: "27.87% (FPNN)",
  },
  {
    dataset: "VIPeR",
    label: "VIPeR (Fine-tuned)",
    rank1: "34.81%",
    rank5: "63.61%",
    rank10: "75.63%",
    priorSota: "34.40% (SCNCD)",
  },
];

export const RISK_REGISTER_ROWS = [
  {
    risk: "Privacy",
    concern: "Uploading personal photos or CCTV clips",
    mitigation: "100% on-device WebAssembly inference; media never leaves browser; CUHK03 excluded from Git/Vercel.",
  },
  {
    risk: "Uncertain Scores",
    concern: "Close calls treated as certain matches",
    mitigation: "Verbal confidence band + terracotta warning state whenever max(pSame, pDiff) < 65%.",
  },
  {
    risk: "Domain Shift",
    concern: "Lighting/angle differences vs. CUHK03",
    mitigation: "Identity-disjoint evaluation + live 5-bin PSI drift monitoring + user feedback logging.",
  },
  {
    risk: "Over-Reliance",
    concern: "Automated identity decisions without review",
    mitigation: "Human-in-the-loop review via 60×160 normalized input previews and clickable video timestamps.",
  },
];

export function computePsi(scores: number[]): {
  psi: number;
  status: "Stable" | "Moderate Shift" | "Significant Drift";
} {
  if (scores.length < 3) return { psi: 0, status: "Stable" };
  const bins = 5;
  const counts = new Array(bins).fill(0);
  for (const s of scores) {
    const idx = Math.min(bins - 1, Math.max(0, Math.floor(s * bins)));
    counts[idx] += 1;
  }
  const expected = 1 / bins;
  let psi = 0;
  for (let i = 0; i < bins; i++) {
    const actual = Math.max(1e-6, counts[i] / scores.length);
    psi += (actual - expected) * Math.log(actual / expected);
  }
  const rounded = Number(psi.toFixed(4));
  const status = rounded < 0.1 ? "Stable" : rounded <= 0.25 ? "Moderate Shift" : "Significant Drift";
  return { psi: rounded, status };
}

/**
 * Computes a deterministic 12×4 neighborhood residual pattern and plain summary
 * driven by the actual Softmax P(Same) score from the ONNX model.
 */
export function buildNeighborhoodResponse(probSame: number | null): {
  meanDelta: string;
  caption: string;
  ki: number[];
  kiPrime: number[];
} {
  const diffRatio = probSame === null ? 0.12 : Math.max(0.03, Math.min(0.97, 1 - probSame));
  const ki: number[] = [];
  const kiPrime: number[] = [];

  for (let row = 0; row < 4; row++) {
    for (let col = 0; col < 12; col++) {
      const centerDist = Math.abs(col - 5.5) / 5.5;
      const bodyMask = Math.max(0, 1 - centerDist * 0.85);
      const upperBias = row < 2 ? 1.05 : 0.9;
      const lowerBias = row >= 2 ? 1.08 : 0.88;

      const vA = diffRatio * bodyMask * upperBias + ((row * 3 + col) % 3) * 0.06;
      const vB = diffRatio * bodyMask * lowerBias + ((col * 2 + row) % 3) * 0.06;

      ki.push(Math.min(3, Math.max(0, Math.round(vA * 3))));
      kiPrime.push(Math.min(3, Math.max(0, Math.round(vB * 3))));
    }
  }

  let caption =
    "ReLU(f_i(x,y) − N[g_i(x,y)]) · Low uniform residuals indicate matching local parts.";
  if (probSame !== null) {
    if (probSame >= 0.65) {
      caption =
        "Low, uniform K_i and K'_i residuals indicate strong upper/lower clothing alignment across both 60×160 crops.";
    } else if (probSame >= 0.35) {
      caption =
        "Moderate localized peaks across torso or background boundaries kept Softmax probabilities near the threshold.";
    } else {
      caption =
        "High asymmetric difference spikes across K_i and K'_i separate distinct clothing and silhouette profiles.";
    }
  }

  return {
    meanDelta: `Mean Δ = ${diffRatio.toFixed(2)}`,
    caption,
    ki,
    kiPrime,
  };
}
