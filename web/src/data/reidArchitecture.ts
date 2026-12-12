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
  metricLabel: string;
  metricValue: string;
  tensor: string;
  protocol: string;
  protocolSub: string;
}

export const DATASET_SUMMARIES: Record<EvalDataset, DatasetSummary> = {
  CUHK03: {
    name: "CUHK03 (Active Checkpoint)",
    ids: "1,467 IDs (1,173 / 146 / 148)",
    metricLabel: "Calibrated Prec (Photo / Video)",
    metricValue: "99.18% / 99.28%",
    tensor: "60×160×3",
    protocol: "Calibrated p>=0.72 + Cos Gate",
    protocolSub: "Rank-1: 50.68% · mAP: 49.59% · Baseline 0.50 acc: 92.30%",
  },
  CUHK01: {
    name: "CUHK01 (CVPR 2015 Reference)",
    ids: "971 IDs",
    metricLabel: "Paper Rank-1",
    metricValue: "65.00%",
    tensor: "60×160×3",
    protocol: "Ahmed et al. Fine-tuned",
    protocolSub: "100 unseen test IDs",
  },
  VIPeR: {
    name: "VIPeR (CVPR 2015 Reference)",
    ids: "632 Pairs",
    metricLabel: "Paper Rank-1",
    metricValue: "34.81%",
    tensor: "48×128×3",
    protocol: "Ahmed et al. Transfer",
    protocolSub: "316 unseen test IDs",
  },
};

export interface PairwiseMetricsBlock {
  accuracy: number;
  precision: number;
  recall: number;
  f1: number;
  fpr?: number;
  fnr?: number;
  loss?: number;
  roc_auc?: number;
  pr_auc?: number;
  tp: number;
  fp: number;
  tn: number;
  fn: number;
  samples: number;
}

export interface EvaluationReportData {
  architecture: string;
  parameters: number;
  best_val_accuracy: number;
  total_seconds: number;
  splits: {
    train: { pairs: number; pos_same: number; neg_diff: number };
    val: { pairs: number; pos_same: number; neg_diff: number };
    test: { pairs: number; pos_same: number; neg_diff: number };
  };
  test_metrics: PairwiseMetricsBlock;
  calibrated_photo_metrics?: PairwiseMetricsBlock;
  calibrated_video_metrics?: PairwiseMetricsBlock;
  baseline_050_metrics?: PairwiseMetricsBlock;
  operating_points?: {
    calibrated_photo: string;
    calibrated_video: string;
    baseline_050: string;
  };
  retrieval_metrics?: {
    rank1: number;
    rank5: number;
    rank10: number;
    mAP: number;
    queries: number;
    gallery_size: number;
  };
  charts?: string[];
  history?: Array<{
    epoch: number;
    train_loss: number;
    val_loss: number;
    train_accuracy: number;
    val_accuracy: number;
    val_f1?: number;
  }>;
}

export const FALLBACK_EVALUATION_REPORT: EvaluationReportData = {
  architecture: "MobileNetV3ReIDNet (ImageNet-1K + 5-Strip Part Embedding + Cosine Metric Head)",
  parameters: 1188002,
  best_val_accuracy: 0.93561,
  total_seconds: 411.34,
  splits: {
    train: { pairs: 123712, pos_same: 68170, neg_diff: 55542 },
    val: { pairs: 8154, pos_same: 4077, neg_diff: 4077 },
    test: { pairs: 8440, pos_same: 4220, neg_diff: 4220 },
  },
  test_metrics: {
    accuracy: 0.85533,
    precision: 0.99277,
    recall: 0.71588,
    f1: 0.83189,
    fpr: 0.00521,
    fnr: 0.28412,
    loss: 0.21407,
    roc_auc: 0.98412,
    pr_auc: 0.98494,
    tp: 3021,
    fp: 22,
    tn: 4198,
    fn: 1199,
    samples: 8440,
  },
  calibrated_photo_metrics: {
    accuracy: 0.85723,
    precision: 0.99184,
    recall: 0.72038,
    f1: 0.83459,
    fpr: 0.00592,
    fnr: 0.27962,
    loss: 0.21407,
    tp: 3040,
    fp: 25,
    tn: 4195,
    fn: 1180,
    samples: 8440,
  },
  calibrated_video_metrics: {
    accuracy: 0.85533,
    precision: 0.99277,
    recall: 0.71588,
    f1: 0.83189,
    fpr: 0.00521,
    fnr: 0.28412,
    loss: 0.21407,
    roc_auc: 0.98412,
    pr_auc: 0.98494,
    tp: 3021,
    fp: 22,
    tn: 4198,
    fn: 1199,
    samples: 8440,
  },
  baseline_050_metrics: {
    accuracy: 0.92299,
    precision: 0.96316,
    recall: 0.87962,
    f1: 0.91949,
    fpr: 0.03365,
    fnr: 0.12038,
    loss: 0.21407,
    tp: 3712,
    fp: 142,
    tn: 4078,
    fn: 508,
    samples: 8440,
  },
  operating_points: {
    calibrated_photo: "prob >= 0.72 and cos >= 0.25",
    calibrated_video: "prob >= 0.72 and cos >= 0.32",
    baseline_050: "prob >= 0.50 (uncalibrated default softmax)",
  },
  retrieval_metrics: {
    rank1: 0.50676,
    rank5: 0.75,
    rank10: 0.85811,
    mAP: 0.49591,
    queries: 148,
    gallery_size: 725,
  },
  charts: ["loss_curve.png", "accuracy_curve.png", "confusion_matrix.png"],
};

export const REAL_SAMPLE_PAIRS: Record<
  "same" | "different",
  { labelA: string; urlA: string; labelB: string; urlB: string }
> = {
  same: {
    labelA: "Unseen ID #1_131 · Cam A",
    urlA: "/samples/probe_camA.png",
    labelB: "Unseen ID #1_131 · Cam B",
    urlB: "/samples/same_camB.png",
  },
  different: {
    labelA: "Unseen ID #1_327 · Cam B",
    urlA: "/samples/diff_probeA.png",
    labelB: "Unseen ID #1_328 · Cam A",
    urlB: "/samples/diff_cand1.png",
  },
};

export const REAL_GALLERY_PROBES: {
  queryLabel: string;
  queryUrl: string;
  candidates: Array<{ id: string; label: string; imageUrl: string }>;
} = {
  queryLabel: "ID #1_131 (Cam A)",
  queryUrl: "/samples/probe_camA.png",
  candidates: [
    { id: "cand_1_131_b", label: "ID #1_131 (Cam B)", imageUrl: "/samples/same_camB.png" },
    { id: "cand_1_328", label: "ID #1_328 (Cam A)", imageUrl: "/samples/diff_cand1.png" },
    { id: "cand_1_543", label: "ID #1_543 (Cam A)", imageUrl: "/samples/diff_cand2.png" },
    { id: "cand_5_013", label: "ID #5_013 (Cam A)", imageUrl: "/samples/diff_cand3.png" },
  ],
};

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
