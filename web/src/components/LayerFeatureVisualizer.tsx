"use client";

import { useState } from "react";
import {
  CMC_BENCHMARKS,
  type EvalDataset,
  LAYER_STAGES,
  RISK_REGISTER_ROWS,
} from "@/data/reidArchitecture";
import NeighborhoodDiffGrid from "./NeighborhoodDiffGrid";

interface MonitorStats {
  total: number;
  sameRate: number | null;
  avgMs: number | null;
  psiInfo: { psi: number; status: "Stable" | "Moderate Shift" | "Significant Drift" };
}

interface LayerFeatureVisualizerProps {
  dataset: EvalDataset;
  probSame: number | null;
  swapped: boolean;
  monitorStats: MonitorStats;
}

type InspectorTab = "layers" | "cmc" | "arch" | "monitor";

export default function LayerFeatureVisualizer({
  dataset,
  probSame,
  swapped,
  monitorStats,
}: LayerFeatureVisualizerProps) {
  const [activeTab, setActiveTab] = useState<InspectorTab>("layers");

  const tabs: Array<{ id: InspectorTab; label: string }> = [
    { id: "layers", label: "Layer Activations (L1–L6)" },
    { id: "cmc", label: "CMC Benchmarks" },
    { id: "arch", label: "Tensor Pipeline" },
    { id: "monitor", label: "Monitor & Model Card" },
  ];

  return (
    <section
      aria-label="Architecture and evaluation inspector"
      className="flex flex-col gap-5 rounded-md border border-outline-variant bg-surface-lowest p-5 sm:p-6"
    >
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div
          role="tablist"
          aria-label="Architecture and benchmark views"
          className="inline-flex flex-wrap items-center gap-1 rounded border border-outline-variant bg-surface-container p-1"
        >
          {tabs.map((t) => {
            const selected = activeTab === t.id;
            return (
              <button
                key={t.id}
                role="tab"
                type="button"
                aria-selected={selected}
                onClick={() => setActiveTab(t.id)}
                className={`rounded px-3 py-1.5 text-xs font-medium transition-colors duration-150 ${
                  selected
                    ? "bg-surface-lowest text-primary"
                    : "text-on-surface-variant hover:text-on-surface"
                }`}
              >
                {t.label}
              </button>
            );
          })}
        </div>

        <span className="font-mono text-[11px] font-medium text-secondary tabular-nums">
          {dataset} · N=8,440 INT8 Test
        </span>
      </div>

      {activeTab === "layers" && (
        <div role="tabpanel" className="flex flex-col gap-5">
          <div className="grid grid-cols-2 gap-3 sm:grid-cols-3">
            {LAYER_STAGES.map((stage) => (
              <div
                key={stage.id}
                className={`flex flex-col gap-1 rounded border bg-surface-low p-3 ${
                  stage.highlight ? "border-primary" : "border-outline-variant"
                }`}
              >
                <span
                  className={`font-mono text-[11px] font-medium ${
                    stage.highlight ? "text-primary" : "text-secondary"
                  }`}
                >
                  {stage.tag}
                </span>
                <span className="text-[15px] font-semibold text-on-surface">{stage.title}</span>
                <span className="text-xs text-on-surface-variant">{stage.summary}</span>
              </div>
            ))}
          </div>

          <NeighborhoodDiffGrid probSame={probSame} swapped={swapped} />
        </div>
      )}

      {activeTab === "cmc" && (
        <div role="tabpanel" className="flex flex-col gap-4">
          <p className="text-sm leading-relaxed text-on-surface-variant">
            Cumulative Matching Characteristic (CMC) Rank-1, Rank-5, and Rank-10 accuracy from Ahmed et al. (CVPR 2015), alongside our quantized CUHK03 test verification (80.28% accuracy, 81.13% F1 across N=8,440 unseen pairs).
          </p>
          <div className="overflow-x-auto rounded-md border border-outline-variant">
            <table className="w-full border-collapse text-left">
              <thead>
                <tr className="border-b border-outline-variant bg-surface-low">
                  <th className="px-4 py-2.5 text-xs font-medium text-on-surface">Dataset / Split</th>
                  <th className="px-4 py-2.5 text-xs font-medium text-on-surface">Rank-1</th>
                  <th className="px-4 py-2.5 text-xs font-medium text-on-surface">Rank-5</th>
                  <th className="px-4 py-2.5 text-xs font-medium text-on-surface">Rank-10</th>
                  <th className="px-4 py-2.5 text-xs font-medium text-on-surface">Prior SOTA (R1)</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-outline-variant font-mono text-[13px] font-medium tabular-nums">
                {CMC_BENCHMARKS.map((row) => (
                  <tr
                    key={row.label}
                    className={row.dataset === dataset ? "bg-surface-low" : "bg-surface-lowest"}
                  >
                    <td className="px-4 py-2.5 font-body text-sm font-normal text-on-surface">
                      {row.label}
                    </td>
                    <td className="px-4 py-2.5 text-primary">{row.rank1}</td>
                    <td className="px-4 py-2.5 text-on-surface">{row.rank5}</td>
                    <td className="px-4 py-2.5 text-on-surface">{row.rank10}</td>
                    <td className="px-4 py-2.5 text-on-surface-variant">{row.priorSota}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}

      {activeTab === "arch" && (
        <div role="tabpanel" className="flex flex-col gap-4">
          <p className="text-sm leading-relaxed text-on-surface-variant">
            Exact layer dimensions and weight sharing rules from Section 3 of the CVPR 2015 architecture (2,308,147 learnable parameters quantized to 2.35 MB UINT8 ONNX).
          </p>
          <div className="overflow-x-auto rounded-md border border-outline-variant">
            <table className="w-full border-collapse text-left">
              <thead>
                <tr className="border-b border-outline-variant bg-surface-low">
                  <th className="px-4 py-2.5 text-xs font-medium text-on-surface">Stage</th>
                  <th className="px-4 py-2.5 text-xs font-medium text-on-surface">Kernel / Stride</th>
                  <th className="px-4 py-2.5 text-xs font-medium text-on-surface">Output Tensor</th>
                  <th className="px-4 py-2.5 text-xs font-medium text-on-surface">Weights</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-outline-variant font-mono text-[11px] font-medium tabular-nums">
                {LAYER_STAGES.map((stage, idx) => (
                  <tr key={stage.id}>
                    <td className="px-4 py-2 font-body text-xs font-normal text-on-surface">
                      {idx + 1}. {stage.tag.split("· ")[1]}
                    </td>
                    <td className="px-4 py-2 text-on-surface-variant">{stage.kernel}</td>
                    <td className="px-4 py-2 text-on-surface">{stage.outputTensor}</td>
                    <td
                      className={`px-4 py-2 ${
                        stage.weights === "Tied"
                          ? "text-primary"
                          : stage.weights === "Untied"
                          ? "text-secondary"
                          : "text-on-surface-variant"
                      }`}
                    >
                      {stage.weights}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}

      {activeTab === "monitor" && (
        <div role="tabpanel" className="flex flex-col gap-5">
          <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
            <div className="rounded border border-outline-variant bg-surface-low p-3">
              <div className="text-xs text-on-surface-variant">Total Runs</div>
              <div className="mt-1 font-mono text-lg font-semibold text-on-surface tabular-nums">
                {monitorStats.total}
              </div>
            </div>
            <div className="rounded border border-outline-variant bg-surface-low p-3">
              <div className="text-xs text-on-surface-variant">Same-Person Rate</div>
              <div className="mt-1 font-mono text-lg font-semibold text-on-surface tabular-nums">
                {monitorStats.sameRate !== null
                  ? `${(monitorStats.sameRate * 100).toFixed(1)}%`
                  : "—"}
              </div>
            </div>
            <div className="rounded border border-outline-variant bg-surface-low p-3">
              <div className="text-xs text-on-surface-variant">Mean Latency</div>
              <div className="mt-1 font-mono text-lg font-semibold text-on-surface tabular-nums">
                {monitorStats.avgMs !== null ? `${monitorStats.avgMs} ms` : "—"}
              </div>
            </div>
            <div className="rounded border border-outline-variant bg-surface-low p-3">
              <div className="text-xs text-on-surface-variant">Score Drift (PSI)</div>
              <div className="mt-1 font-mono text-sm font-semibold text-primary tabular-nums">
                {monitorStats.psiInfo.psi} · {monitorStats.psiInfo.status}
              </div>
            </div>
          </div>

          <div className="rounded border border-outline-variant bg-surface-low p-4 text-xs leading-relaxed text-on-surface-variant">
            <h3 className="text-sm font-semibold text-on-surface">
              Model Card — Abdullah Re-ID (CUHK03 INT8)
            </h3>
            <div className="mt-2 grid gap-2 sm:grid-cols-2">
              <p>
                <strong>Architecture:</strong> Tied Conv1/Conv2 → Cross-Input Diff (5×5) → Patch Summary → Across-Patch → FC(500) → Softmax(2)
              </p>
              <p>
                <strong>Metrics (N=8,440 unseen pairs):</strong> Accuracy <strong>80.28%</strong> · Precision <strong>77.81%</strong> · Recall <strong>84.74%</strong> · F1 <strong>81.13%</strong>
              </p>
              <p>
                <strong>Split Protocol:</strong> CUHK03 identity-disjoint 80/10/10 train/val/test split; inputs normalized to 60×160×3 RGB.
              </p>
              <p>
                <strong>Intended Use:</strong> Research evaluation comparing pedestrian crops or scanning clips locally; not for automated enforcement.
              </p>
            </div>
          </div>

          <div className="overflow-x-auto rounded-md border border-outline-variant">
            <table className="w-full border-collapse text-left text-xs">
              <thead>
                <tr className="border-b border-outline-variant bg-surface-low">
                  <th className="px-4 py-2 font-medium text-on-surface">Risk</th>
                  <th className="px-4 py-2 font-medium text-on-surface">Concern</th>
                  <th className="px-4 py-2 font-medium text-on-surface">Mitigation</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-outline-variant text-on-surface-variant">
                {RISK_REGISTER_ROWS.map((r) => (
                  <tr key={r.risk}>
                    <td className="px-4 py-2 font-medium text-on-surface">{r.risk}</td>
                    <td className="px-4 py-2">{r.concern}</td>
                    <td className="px-4 py-2">{r.mitigation}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </section>
  );
}
