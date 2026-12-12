"use client";

import { useEffect, useState } from "react";
import {
  FALLBACK_EVALUATION_REPORT,
  type EvaluationReportData,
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
  const [tab, setTab] = useState<"metrics" | "charts" | "status">("metrics");
  const [report, setReport] = useState<EvaluationReportData>(FALLBACK_EVALUATION_REPORT);

  useEffect(() => {
    let active = true;
    fetch("/evaluation/evaluation_report.json")
      .then((r) => (r.ok ? r.json() : null))
      .then((data: EvaluationReportData | null) => {
        if (active && data?.test_metrics) setReport(data);
      })
      .catch(() => {});
    return () => {
      active = false;
    };
  }, []);

  const tm = report.test_metrics;
  const rm = report.retrieval_metrics;
  const pct = (v: number | undefined) => (v !== undefined ? `${(v * 100).toFixed(2)}%` : "—");

  return (
    <section
      aria-label="Model evaluation dashboard"
      className="flex flex-col gap-4 rounded border border-outline-variant bg-surface-lowest p-5 sm:p-6"
    >
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-outline-variant pb-3">
        <div>
          <h2 className="font-headline text-xl font-semibold text-on-surface">
            Unseen Identity Evaluation &amp; Model Status
          </h2>
          <p className="font-mono text-xs text-on-surface-variant">
            {report.architecture} · {report.parameters.toLocaleString()} params · Split: 1,173 train / 146 val / 148 test IDs
          </p>
        </div>

        <div
          role="tablist"
          aria-label="Evaluation views"
          className="inline-flex items-center gap-1 rounded border border-outline-variant bg-surface-low p-1"
        >
          {[
            { id: "metrics", label: "Metrics & Retrieval" },
            { id: "charts", label: "Training Graphs" },
            { id: "status", label: "Model & Telemetry" },
          ].map((item) => {
            const active = tab === item.id;
            return (
              <button
                key={item.id}
                type="button"
                role="tab"
                aria-selected={active}
                onClick={() => setTab(item.id as "metrics" | "charts" | "status")}
                className={`cursor-pointer rounded-sm px-2.5 py-1 font-mono text-xs transition-colors duration-100 ${
                  active
                    ? "bg-primary text-on-primary"
                    : "text-on-surface-variant hover:text-on-surface"
                }`}
              >
                {item.label}
              </button>
            );
          })}
        </div>
      </div>

      {tab === "metrics" && (
        <div className="grid grid-cols-1 gap-4 lg:grid-cols-12">
          <div className="overflow-x-auto rounded border border-outline-variant lg:col-span-7">
            <table className="w-full border-collapse text-left text-xs">
              <thead className="border-b border-outline-variant bg-surface-low">
                <tr>
                  <th className="px-3 py-2 font-semibold text-on-surface">Pairwise Test Metric</th>
                  <th className="px-3 py-2 text-right font-semibold text-on-surface">Score</th>
                  <th className="px-3 py-2 font-semibold text-on-surface">Retrieval Metric (148 Queries / 725 Gallery)</th>
                  <th className="px-3 py-2 text-right font-semibold text-on-surface">Score</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-outline-variant font-mono tabular-nums">
                <tr>
                  <td className="px-3 py-2 text-on-surface">Test Accuracy (N={tm.samples.toLocaleString()})</td>
                  <td className="px-3 py-2 text-right font-semibold text-primary">{pct(tm.accuracy)}</td>
                  <td className="px-3 py-2 text-on-surface">Rank-1 Identification</td>
                  <td className="px-3 py-2 text-right font-semibold text-primary">{pct(rm?.rank1)}</td>
                </tr>
                <tr>
                  <td className="px-3 py-2 text-on-surface">Precision</td>
                  <td className="px-3 py-2 text-right font-semibold text-success">{pct(tm.precision)}</td>
                  <td className="px-3 py-2 text-on-surface">Rank-5 Identification</td>
                  <td className="px-3 py-2 text-right text-on-surface">{pct(rm?.rank5)}</td>
                </tr>
                <tr>
                  <td className="px-3 py-2 text-on-surface">Recall</td>
                  <td className="px-3 py-2 text-right text-on-surface">{pct(tm.recall)}</td>
                  <td className="px-3 py-2 text-on-surface">Rank-10 Identification</td>
                  <td className="px-3 py-2 text-right text-on-surface">{pct(rm?.rank10)}</td>
                </tr>
                <tr>
                  <td className="px-3 py-2 text-on-surface">F1-Score / Cross-Entropy Loss</td>
                  <td className="px-3 py-2 text-right text-on-surface">
                    {pct(tm.f1)} / {tm.loss.toFixed(4)}
                  </td>
                  <td className="px-3 py-2 text-on-surface">Mean Average Precision (mAP)</td>
                  <td className="px-3 py-2 text-right font-semibold text-primary">{pct(rm?.mAP)}</td>
                </tr>
              </tbody>
            </table>
          </div>

          <div className="flex flex-col justify-between rounded border border-outline-variant bg-surface-low p-4 lg:col-span-5">
            <span className="font-mono text-xs font-semibold text-on-surface">
              TEST CONFUSION MATRIX (UNSEEN IDs · N={tm.samples.toLocaleString()})
            </span>
            <div className="my-2 grid grid-cols-2 gap-2 font-mono text-xs tabular-nums">
              <div className="rounded border border-outline-variant bg-surface-lowest p-2.5">
                <div className="text-[11px] text-on-surface-variant">True Negatives (TN)</div>
                <div className="text-base font-semibold text-on-surface">{tm.tn.toLocaleString()}</div>
              </div>
              <div className="rounded border border-outline-variant bg-surface-lowest p-2.5">
                <div className="text-[11px] text-on-surface-variant">False Positives (FP)</div>
                <div className="text-base font-semibold text-error">{tm.fp.toLocaleString()}</div>
              </div>
              <div className="rounded border border-outline-variant bg-surface-lowest p-2.5">
                <div className="text-[11px] text-on-surface-variant">False Negatives (FN)</div>
                <div className="text-base font-semibold text-error">{tm.fn.toLocaleString()}</div>
              </div>
              <div className="rounded border border-outline-variant bg-surface-lowest p-2.5">
                <div className="text-[11px] text-on-surface-variant">True Positives (TP)</div>
                <div className="text-base font-semibold text-success">{tm.tp.toLocaleString()}</div>
              </div>
            </div>
            <p className="font-mono text-[11px] text-on-surface-variant">
              Best Val Accuracy: {pct(report.best_val_accuracy)} · Train Pairs: {report.splits.train.pairs.toLocaleString()}
            </p>
          </div>
        </div>
      )}

      {tab === "charts" && (
        <div className="grid grid-cols-1 gap-4 md:grid-cols-3">
          {[
            { src: "/evaluation/loss_curve.png", title: "Training vs. Validation Loss" },
            { src: "/evaluation/accuracy_curve.png", title: "Accuracy & F1 Progression" },
            { src: "/evaluation/confusion_matrix.png", title: "Unseen Test Confusion Matrix" },
          ].map((chart) => (
            <figure
              key={chart.src}
              className="flex flex-col gap-2 rounded border border-outline-variant bg-surface-low p-3"
            >
              <img
                src={chart.src}
                alt={chart.title}
                className="w-full rounded-sm border border-outline-variant bg-white object-contain"
              />
              <figcaption className="font-mono text-xs text-on-surface-variant">
                {chart.title}
              </figcaption>
            </figure>
          ))}
        </div>
      )}

      {tab === "status" && (
        <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
          <div className="rounded border border-outline-variant bg-surface-low p-3">
            <div className="font-mono text-[11px] text-on-surface-variant">SESSION QUERIES</div>
            <div className="mt-1 font-mono text-base font-semibold text-on-surface tabular-nums">
              {monitorStats.total}
            </div>
          </div>
          <div className="rounded border border-outline-variant bg-surface-low p-3">
            <div className="font-mono text-[11px] text-on-surface-variant">SAME-ID RATE</div>
            <div className="mt-1 font-mono text-base font-semibold text-on-surface tabular-nums">
              {monitorStats.sameRate !== null
                ? `${(monitorStats.sameRate * 100).toFixed(1)}%`
                : "—"}
            </div>
          </div>
          <div className="rounded border border-outline-variant bg-surface-low p-3">
            <div className="font-mono text-[11px] text-on-surface-variant">MEAN LATENCY</div>
            <div className="mt-1 font-mono text-base font-semibold text-on-surface tabular-nums">
              {monitorStats.avgMs !== null ? `${monitorStats.avgMs} ms` : "—"}
            </div>
          </div>
          <div className="rounded border border-outline-variant bg-surface-low p-3">
            <div className="font-mono text-[11px] text-on-surface-variant">SCORE DRIFT (PSI)</div>
            <div className="mt-1 font-mono text-xs font-semibold text-primary tabular-nums">
              {monitorStats.psiInfo.psi} · {monitorStats.psiInfo.status}
            </div>
          </div>
        </div>
      )}
    </section>
  );
}
