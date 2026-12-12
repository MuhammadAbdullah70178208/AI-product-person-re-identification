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
  const [cmView, setCmView] = useState<"video" | "photo" | "baseline">("video");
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

  const photoM = report.calibrated_photo_metrics ?? report.test_metrics;
  const videoM = report.calibrated_video_metrics ?? report.test_metrics;
  const baseM = report.baseline_050_metrics;
  const rm = report.retrieval_metrics;
  const activeCm =
    cmView === "photo"
      ? { label: "Calibrated Photo (p>=0.72, cos>=0.25)", data: photoM }
      : cmView === "baseline" && baseM
        ? { label: "Historical Baseline (p>=0.50, Not Prod)", data: baseM }
        : { label: "Calibrated Video (p>=0.72, cos>=0.32)", data: videoM };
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
          <div className="flex flex-col gap-3 lg:col-span-8">
            <div className="overflow-x-auto rounded border border-outline-variant">
              <table className="w-full border-collapse text-left text-xs">
                <thead className="border-b border-outline-variant bg-surface-low">
                  <tr>
                    <th className="px-3 py-2 font-semibold text-on-surface">Operating Point (Unseen IDs · N={videoM.samples.toLocaleString()})</th>
                    <th className="px-2.5 py-2 text-right font-semibold text-on-surface">Prec</th>
                    <th className="px-2.5 py-2 text-right font-semibold text-on-surface">Recall</th>
                    <th className="px-2.5 py-2 text-right font-semibold text-on-surface">F1</th>
                    <th className="px-2.5 py-2 text-right font-semibold text-on-surface">FPR</th>
                    <th className="px-2.5 py-2 text-right font-semibold text-on-surface">FNR</th>
                    <th className="px-2.5 py-2 text-right font-semibold text-on-surface">Acc</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-outline-variant font-mono tabular-nums">
                  <tr className="bg-surface-lowest">
                    <td className="px-3 py-2 text-on-surface">
                      <span className="font-semibold text-primary">Calibrated Photo</span>{" "}
                      <span className="text-[11px] text-on-surface-variant">(p≥0.72, cos≥0.25)</span>
                    </td>
                    <td className="px-2.5 py-2 text-right font-semibold text-success">{pct(photoM.precision)}</td>
                    <td className="px-2.5 py-2 text-right text-on-surface">{pct(photoM.recall)}</td>
                    <td className="px-2.5 py-2 text-right text-on-surface">{pct(photoM.f1)}</td>
                    <td className="px-2.5 py-2 text-right font-semibold text-success">{pct(photoM.fpr)}</td>
                    <td className="px-2.5 py-2 text-right text-on-surface-variant">{pct(photoM.fnr)}</td>
                    <td className="px-2.5 py-2 text-right text-on-surface">{pct(photoM.accuracy)}</td>
                  </tr>
                  <tr className="bg-surface-lowest">
                    <td className="px-3 py-2 text-on-surface">
                      <span className="font-semibold text-primary">Calibrated Video</span>{" "}
                      <span className="text-[11px] text-on-surface-variant">(p≥0.72, cos≥0.32)</span>
                    </td>
                    <td className="px-2.5 py-2 text-right font-semibold text-success">{pct(videoM.precision)}</td>
                    <td className="px-2.5 py-2 text-right text-on-surface">{pct(videoM.recall)}</td>
                    <td className="px-2.5 py-2 text-right text-on-surface">{pct(videoM.f1)}</td>
                    <td className="px-2.5 py-2 text-right font-semibold text-success">{pct(videoM.fpr)}</td>
                    <td className="px-2.5 py-2 text-right text-on-surface-variant">{pct(videoM.fnr)}</td>
                    <td className="px-2.5 py-2 text-right text-on-surface">{pct(videoM.accuracy)}</td>
                  </tr>
                  {baseM && (
                    <tr className="bg-surface-low/60">
                      <td className="px-3 py-2 text-on-surface-variant">
                        <span>Baseline Reference</span>{" "}
                        <span className="text-[11px]">(p≥0.50 uncalibrated · Not Prod)</span>
                      </td>
                      <td className="px-2.5 py-2 text-right text-on-surface-variant">{pct(baseM.precision)}</td>
                      <td className="px-2.5 py-2 text-right text-on-surface-variant">{pct(baseM.recall)}</td>
                      <td className="px-2.5 py-2 text-right text-on-surface-variant">{pct(baseM.f1)}</td>
                      <td className="px-2.5 py-2 text-right text-error">{pct(baseM.fpr)}</td>
                      <td className="px-2.5 py-2 text-right text-on-surface-variant">{pct(baseM.fnr)}</td>
                      <td className="px-2.5 py-2 text-right text-on-surface-variant">{pct(baseM.accuracy)}</td>
                    </tr>
                  )}
                </tbody>
              </table>
            </div>

            <div className="grid grid-cols-3 gap-2 font-mono text-xs tabular-nums sm:grid-cols-6">
              <div className="rounded border border-outline-variant bg-surface-low px-2.5 py-2">
                <div className="text-[10px] text-on-surface-variant">Rank-1 (148Q)</div>
                <div className="font-semibold text-primary">{pct(rm?.rank1)}</div>
              </div>
              <div className="rounded border border-outline-variant bg-surface-low px-2.5 py-2">
                <div className="text-[10px] text-on-surface-variant">Rank-5</div>
                <div className="font-semibold text-on-surface">{pct(rm?.rank5)}</div>
              </div>
              <div className="rounded border border-outline-variant bg-surface-low px-2.5 py-2">
                <div className="text-[10px] text-on-surface-variant">Rank-10</div>
                <div className="font-semibold text-on-surface">{pct(rm?.rank10)}</div>
              </div>
              <div className="rounded border border-outline-variant bg-surface-low px-2.5 py-2">
                <div className="text-[10px] text-on-surface-variant">mAP (725G)</div>
                <div className="font-semibold text-primary">{pct(rm?.mAP)}</div>
              </div>
              <div className="rounded border border-outline-variant bg-surface-low px-2.5 py-2">
                <div className="text-[10px] text-on-surface-variant">ROC / PR AUC</div>
                <div className="font-semibold text-on-surface">
                  {report.test_metrics.roc_auc?.toFixed(3) ?? "—"} / {report.test_metrics.pr_auc?.toFixed(3) ?? "—"}
                </div>
              </div>
              <div className="rounded border border-outline-variant bg-surface-low px-2.5 py-2">
                <div className="text-[10px] text-on-surface-variant">CE Loss</div>
                <div className="font-semibold text-on-surface">
                  {report.test_metrics.loss !== undefined ? report.test_metrics.loss.toFixed(4) : "—"}
                </div>
              </div>
            </div>
          </div>

          <div className="flex flex-col justify-between rounded border border-outline-variant bg-surface-low p-4 lg:col-span-4">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <span className="font-mono text-[11px] font-semibold text-on-surface">
                CONFUSION MATRIX · N={activeCm.data.samples.toLocaleString()}
              </span>
              <div className="inline-flex rounded border border-outline-variant bg-surface-lowest p-0.5 font-mono text-[10px]">
                {[
                  { id: "video", label: "Video" },
                  { id: "photo", label: "Photo" },
                  ...(baseM ? [{ id: "baseline", label: "Base 0.50" }] : []),
                ].map((opt) => (
                  <button
                    key={opt.id}
                    type="button"
                    onClick={() => setCmView(opt.id as "video" | "photo" | "baseline")}
                    className={`cursor-pointer rounded-sm px-1.5 py-0.5 ${
                      cmView === opt.id
                        ? "bg-primary text-on-primary"
                        : "text-on-surface-variant hover:text-on-surface"
                    }`}
                  >
                    {opt.label}
                  </button>
                ))}
              </div>
            </div>
            <p className="mt-1 font-mono text-[10px] text-on-surface-variant">{activeCm.label}</p>
            <div className="my-2 grid grid-cols-2 gap-2 font-mono text-xs tabular-nums">
              <div className="rounded border border-outline-variant bg-surface-lowest p-2.5">
                <div className="text-[11px] text-on-surface-variant">True Negatives (TN)</div>
                <div className="text-base font-semibold text-on-surface">{activeCm.data.tn.toLocaleString()}</div>
              </div>
              <div className="rounded border border-outline-variant bg-surface-lowest p-2.5">
                <div className="text-[11px] text-on-surface-variant">False Positives (FP)</div>
                <div className="text-base font-semibold text-error">{activeCm.data.fp.toLocaleString()}</div>
              </div>
              <div className="rounded border border-outline-variant bg-surface-lowest p-2.5">
                <div className="text-[11px] text-on-surface-variant">False Negatives (FN)</div>
                <div className="text-base font-semibold text-error">{activeCm.data.fn.toLocaleString()}</div>
              </div>
              <div className="rounded border border-outline-variant bg-surface-lowest p-2.5">
                <div className="text-[11px] text-on-surface-variant">True Positives (TP)</div>
                <div className="text-base font-semibold text-success">{activeCm.data.tp.toLocaleString()}</div>
              </div>
            </div>
            <p className="font-mono text-[11px] text-on-surface-variant">
              Best Val Acc (0.50): {pct(report.best_val_accuracy)} · Train Pairs: {report.splits.train.pairs.toLocaleString()}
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
