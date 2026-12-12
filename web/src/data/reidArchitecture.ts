import type { CropPreset } from "@/lib/reidInference";

export type EvalDataset = "CUHK03" | "CUHK01" | "VIPeR";

export interface MediaSlot {
  kind: "empty" | "image" | "video";
  mediaUrl: string | null;
  snapshotUrl: string | null;
  crop: CropPreset;
  preview60x160: string | null;
  tensorData: Float32Array | null;
  faceEmb?: Float32Array | null;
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

export interface DatasetSummary {
  name: string;
  ids: string;
  rank1: string;
  delta: string;
  tensor: string;
  protocol: string;
  protocolSub: string;
}

export const DATASET_SUMMARIES: Record<EvalDataset, DatasetSummary> = {
  CUHK03: {
    name: "CUHK03 (Labeled + Detected)",
    ids: "1,467 IDs",
    rank1: "96.32% Prec",
    delta: "+16.04% Prec vs Base",
    tensor: "60×160×3",
    protocol: "PK-Triplet + 4.59 MB",
    protocolSub: "92.30% Acc · 96.32% Prec",
  },
  CUHK01: {
    name: "CUHK01 (100 Test IDs)",
    ids: "971 IDs",
    rank1: "65.00%",
    delta: "+35.60% vs KISSME",
    tensor: "60×160×3",
    protocol: "Fine-tuned",
    protocolSub: "lr 0.001",
  },
  VIPeR: {
    name: "VIPeR (316 Test IDs)",
    ids: "632 Pairs",
    rank1: "34.81%",
    delta: "+6.61% vs Deep Metric",
    tensor: "48×128×3",
    protocol: "Pre-train + FT",
    protocolSub: "H-Flip Aug",
  },
};

export interface PipelineStage {
  index: number;
  num: string;
  shortTitle: string;
  tensor: string;
  desc: string;
}

export const PIPELINE_STAGES: PipelineStage[] = [
  {
    index: 0,
    num: "01",
    shortTitle: "Tied Conv 1",
    tensor: "Tensor: 28×78×20 (20 filters, 5×5×3)",
    desc: "Tied Convolution 1: shared weights extract low-level edge and color features from both 60×160×3 camera views, followed by 2×2 max pooling.",
  },
  {
    index: 1,
    num: "02",
    shortTitle: "Tied Conv 2",
    tensor: "Tensor: 12×37×25 (25 filters, 5×5×20)",
    desc: "Tied Convolution 2: computes mid-level spatial representations across both views before 2×2 max pooling.",
  },
  {
    index: 2,
    num: "03",
    shortTitle: "Cross-Diff",
    tensor: "Tensor: 12×37×25 (5×5 neighborhood)",
    desc: "Cross-Input Neighborhood Differences: compares each 12×37×25 feature vector in Camera A against a 5×5 neighborhood in Camera B, producing 50 asymmetric difference maps invariant to local pose shifts.",
  },
  {
    index: 3,
    num: "04",
    shortTitle: "Patch Summary",
    tensor: "Tensor: 12×37×25 (5×5 stride 5)",
    desc: "Patch Summary Features (L, L'): summarizes each 5×5 neighborhood difference block into a compact local similarity descriptor across upper and lower body zones.",
  },
  {
    index: 4,
    num: "05",
    shortTitle: "Across-Patch",
    tensor: "Tensor: 5×18×25 (25 filters, 3×3×25)",
    desc: "Across-Patch Features (M, M'): learns higher-order spatial relationships across neighboring body patches followed by 2×2 max pooling.",
  },
  {
    index: 5,
    num: "06",
    shortTitle: "Softmax (2)",
    tensor: "Tensor: 500 → 2 (Softmax)",
    desc: "Higher-Order Relationships & Softmax: 500-unit fully connected layer outputs calibrated binary probability [Different ID, Same ID].",
  },
];

export const CMC_METHODS = [
  {
    method: "Abdullah Re-ID (Ours + HNM)",
    cuhk03: "54.74%",
    cuhk01: "65.00%",
    viper: "34.81%",
    highlight: true,
  },
  {
    method: "FPNN (Li et al.)",
    cuhk03: "20.65%",
    cuhk01: "27.87%",
    viper: "—",
    highlight: false,
  },
  {
    method: "KISSME",
    cuhk03: "14.17%",
    cuhk01: "29.40%",
    viper: "19.60%",
    highlight: false,
  },
];

export const BODY_PART_ABLATION = [
  { label: "Part 1 · Head & Upper Torso", pct: "26.18%", width: "52%", barClass: "bg-primary" },
  { label: "Part 2 · Mid Torso", pct: "22.27%", width: "44%", barClass: "bg-primary-container" },
  { label: "Part 3 · Waist & Hips", pct: "19.73%", width: "39%", barClass: "bg-primary-container" },
  { label: "Part 4 · Upper Legs", pct: "18.25%", width: "36%", barClass: "bg-secondary" },
  { label: "Part 5 · Lower Legs", pct: "6.83%", width: "14%", barClass: "bg-outline" },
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
    mitigation: "Amber close-call warning state whenever max(pSame, pDiff) < 65%.",
  },
  {
    risk: "Domain Shift",
    concern: "Lighting/angle differences vs. CUHK03",
    mitigation: "Identity-disjoint 80/10/10 split + live 5-bin PSI drift monitoring + feedback logging.",
  },
  {
    risk: "Over-Reliance",
    concern: "Automated identity decisions without review",
    mitigation: "Human-in-the-loop visual check via 60×160 normalized previews & clickable video timestamps.",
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

export function buildNeighborhoodResponse(probSame: number | null): {
  meanDelta: string;
  caption: string;
  patch5x5: number[];
  ki: number[];
  kiPrime: number[];
} {
  const diffRatio = probSame === null ? 0.12 : Math.max(0.03, Math.min(0.97, 1 - probSame));
  const patch5x5: number[] = [];
  for (let r = 0; r < 5; r++) {
    for (let c = 0; c < 5; c++) {
      const dist = Math.abs(r - 2) + Math.abs(c - 2);
      if (diffRatio < 0.35) {
        patch5x5.push(dist === 0 ? 3 : dist <= 2 ? 2 : dist === 3 ? 1 : 0);
      } else if (diffRatio < 0.65) {
        patch5x5.push((r + c) % 2 === 0 ? 3 : dist <= 2 ? 1 : 0);
      } else {
        patch5x5.push(dist <= 1 ? 3 : 0);
      }
    }
  }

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

  let caption = "5×5 local patch differences evaluated across 60×160 crops";
  if (probSame !== null) {
    if (probSame >= 0.65) {
      caption = "5×5 local patch differences aligned across viewpoint shift";
    } else if (probSame >= 0.35) {
      caption = "Moderate upper-torso / lighting residual near decision threshold";
    } else {
      caption = "Strong asymmetric K_i & K'_i spikes separate distinct identities";
    }
  }

  return {
    meanDelta: `Mean Δ = ${diffRatio.toFixed(2)}`,
    caption,
    patch5x5,
    ki,
    kiPrime,
  };
}
