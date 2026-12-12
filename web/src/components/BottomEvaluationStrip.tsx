"use client";

import { useState } from "react";
import {
  BODY_PART_ABLATION,
  CMC_METHODS,
  RISK_REGISTER_ROWS,
} from "@/data/reidArchitecture";

interface MonitorStats {
  total: number;
  sameRate: number | null;
  avgMs: number | null;
  psiInfo: { psi: number; status: "Stable" | "Moderate Shift" | "Significant Drift" };
}

interface BottomEvaluationStripProps {
  monitorStats: MonitorStats;
}

export default function BottomEvaluationStrip({ monitorStats }: BottomEvaluationStripProps) {
  const [leftView, setLeftView] = useState<"cmc" | "governance">("cmc");

  return (
    <section
      aria-label="Benchmark and body-part ablation"
      className="grid grid-cols-1 items-stretch gap-6 lg:grid-cols-12"
    >
      {/* Left 7 cols: CMC Benchmark Comparison & Model Governance */}
      <div className="lg:col-span-7">
        <article className="flex h-full flex-col gap-4 rounded border border-outline-variant bg-surface-lowest p-5 sm:p-6">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <h2 className="font-headline text-xl font-semibold text-on-surface">
              {leftView === "cmc"
                ? "CMC Rank-1 Identification Rates"
                : "Model Card, Telemetry & Risk Register"}
            </h2>
            <div
              role="tablist"
              aria-label="Evaluation details"
              className="inline-flex items-center gap-1 rounded border border-outline-variant bg-surface-low p-0.5"
            >
              <button
                type="button"
                role="tab"
                aria-selected={leftView === "cmc"}
                onClick={() => setLeftView("cmc")}
                className={`cursor-pointer rounded-sm px-2.5 py-1 font-mono text-xs transition-colors duration-100 ${
                  leftView === "cmc"
                    ? "bg-primary text-on-primary"
                    : "text-on-surface-variant hover:text-on-surface"
                }`}
              >
                CMC Table
              </button>
              <button
                type="button"
                role="tab"
                aria-selected={leftView === "governance"}
                onClick={() => setLeftView("governance")}
                className={`cursor-pointer rounded-sm px-2.5 py-1 font-mono text-xs transition-colors duration-100 ${
                  leftView === "governance"
                    ? "bg-primary text-on-primary"
                    : "text-on-surface-variant hover:text-on-surface"
                }`}
              >
                Telemetry &amp; Risks
              </button>
            </div>
          </div>

          {leftView === "cmc" ? (
            <>
              <div className="w-full overflow-x-auto rounded border border-outline-variant bg-surface-lowest">
                <table className="w-full border-collapse text-left">
                  <thead className="border-b border-outline-variant bg-surface-low">
                    <tr>
                      <th scope="col" className="px-4 py-2.5 text-sm font-semibold text-on-surface">
                        Method
                      </th>
                      <th
                        scope="col"
                        className="px-4 py-2.5 text-right text-sm font-semibold text-on-surface"
                      >
                        CUHK03
                      </th>
                      <th
                        scope="col"
                        className="px-4 py-2.5 text-right text-sm font-semibold text-on-surface"
                      >
                        CUHK01 (100)
                      </th>
                      <th
                        scope="col"
                        className="px-4 py-2.5 text-right text-sm font-semibold text-on-surface"
                      >
                        VIPeR
                      </th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-outline-variant">
                    {CMC_METHODS.map((row) => (
                      <tr key={row.method} className={row.highlight ? "bg-surface-low" : undefined}>
                        <td
                          className={`px-4 py-2.5 text-sm ${
                            row.highlight ? "font-semibold text-primary" : "text-on-surface"
                          }`}
                        >
                          {row.method}
                        </td>
                        <td
                          className={`px-4 py-2.5 text-right font-mono text-xs tabular-nums ${
                            row.highlight ? "text-primary" : "text-on-surface-variant"
                          }`}
                        >
                          {row.cuhk03}
                        </td>
                        <td
                          className={`px-4 py-2.5 text-right font-mono text-xs tabular-nums ${
                            row.highlight ? "text-primary" : "text-on-surface-variant"
                          }`}
                        >
                          {row.cuhk01}
                        </td>
                        <td
                          className={`px-4 py-2.5 text-right font-mono text-xs tabular-nums ${
                            row.highlight ? "text-primary" : "text-on-surface-variant"
                          }`}
                        >
                          {row.viper}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
              <p className="font-mono text-xs text-on-surface-variant">
                Browser FP32 ONNX Verification (N=8,440 unseen CUHK03 pairs): 92.30% Accuracy · 91.95% F1 · 96.32% Precision.
              </p>
            </>
          ) : (
            <div className="flex flex-col gap-3">
              <div className="grid grid-cols-2 gap-2.5 sm:grid-cols-4">
                <div className="rounded border border-outline-variant bg-surface-low p-2.5">
                  <div className="font-mono text-[11px] text-on-surface-variant">TOTAL RUNS</div>
                  <div className="mt-0.5 font-mono text-base font-semibold text-on-surface tabular-nums">
                    {monitorStats.total}
                  </div>
                </div>
                <div className="rounded border border-outline-variant bg-surface-low p-2.5">
                  <div className="font-mono text-[11px] text-on-surface-variant">SAME RATE</div>
                  <div className="mt-0.5 font-mono text-base font-semibold text-on-surface tabular-nums">
                    {monitorStats.sameRate !== null
                      ? `${(monitorStats.sameRate * 100).toFixed(1)}%`
                      : "—"}
                  </div>
                </div>
                <div className="rounded border border-outline-variant bg-surface-low p-2.5">
                  <div className="font-mono text-[11px] text-on-surface-variant">MEAN LATENCY</div>
                  <div className="mt-0.5 font-mono text-base font-semibold text-on-surface tabular-nums">
                    {monitorStats.avgMs !== null ? `${monitorStats.avgMs} ms` : "—"}
                  </div>
                </div>
                <div className="rounded border border-outline-variant bg-surface-low p-2.5">
                  <div className="font-mono text-[11px] text-on-surface-variant">PSI DRIFT</div>
                  <div className="mt-0.5 font-mono text-xs font-semibold text-primary tabular-nums">
                    {monitorStats.psiInfo.psi} · {monitorStats.psiInfo.status}
                  </div>
                </div>
              </div>

              <div className="overflow-x-auto rounded border border-outline-variant">
                <table className="w-full border-collapse text-left text-xs">
                  <thead className="border-b border-outline-variant bg-surface-low">
                    <tr>
                      <th className="px-3 py-2 font-semibold text-on-surface">Risk</th>
                      <th className="px-3 py-2 font-semibold text-on-surface">Concern</th>
                      <th className="px-3 py-2 font-semibold text-on-surface">Mitigation</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-outline-variant text-on-surface-variant">
                    {RISK_REGISTER_ROWS.map((r) => (
                      <tr key={r.risk}>
                        <td className="px-3 py-1.5 font-medium text-on-surface">{r.risk}</td>
                        <td className="px-3 py-1.5">{r.concern}</td>
                        <td className="px-3 py-1.5">{r.mitigation}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          )}
        </article>
      </div>

      {/* Right 5 cols: Body-Part Contribution Ablation */}
      <div className="lg:col-span-5">
        <article className="flex h-full flex-col gap-4 rounded border border-outline-variant bg-surface-lowest p-5 sm:p-6">
          <div className="flex items-center justify-between">
            <h2 className="font-headline text-xl font-semibold text-on-surface">
              Body-Part Ablation
            </h2>
            <span className="font-mono text-xs text-on-surface-variant">CUHK03 Labeled</span>
          </div>

          <div className="flex flex-col gap-3">
            {BODY_PART_ABLATION.map((part) => (
              <div key={part.label} className="flex flex-col gap-1">
                <div className="flex justify-between font-mono text-xs">
                  <span className="text-on-surface">{part.label}</span>
                  <span className="text-primary tabular-nums">{part.pct}</span>
                </div>
                <div className="h-2 w-full overflow-hidden rounded-sm bg-surface-high">
                  <div className={`h-full ${part.barClass}`} style={{ width: part.width }} />
                </div>
              </div>
            ))}
          </div>
        </article>
      </div>
    </section>
  );
}
