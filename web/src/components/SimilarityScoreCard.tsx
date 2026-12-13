"use client";

import { ClipboardCheck, Copy, FileDown, Loader2, ThumbsDown, ThumbsUp } from "lucide-react";
import type { ReIDPrediction } from "@/lib/reidInference";

interface SimilarityScoreCardProps {
  running: boolean;
  result: (ReIDPrediction & { predictionId?: string; feedback?: boolean }) | null;
  copied: boolean;
  pdfBusy: boolean;
  onCopy: () => void;
  onDownloadPdf: () => void;
  onFeedback: (isHelpful: boolean) => void;
}

export default function SimilarityScoreCard({
  running,
  result,
  copied,
  pdfBusy,
  onCopy,
  onDownloadPdf,
  onFeedback,
}: SimilarityScoreCardProps) {
  if (running) {
    return (
      <div
        aria-busy="true"
        className="space-y-2.5 rounded border border-outline-variant bg-surface-low p-3.5"
      >
        <div className="h-4 w-1/2 rounded-sm bg-surface-highest" />
        <div className="h-2.5 w-full rounded-sm bg-surface-highest" />
        <div className="h-3 w-3/4 rounded-sm bg-surface-highest" />
      </div>
    );
  }

  if (!result) {
    return (
      <p className="rounded border border-outline-variant bg-surface-low p-3 text-center text-xs text-on-surface-variant">
        Select Probe &amp; Candidate inputs and click <strong>Run Query</strong> to evaluate Softmax similarity.
      </p>
    );
  }

  const isClose = !result.isSamePerson && result.probSame >= 0.5 && result.probSame < 0.72;
  const samePct = (result.probSame * 100).toFixed(1);
  const diffPct = (result.probDifferent * 100).toFixed(1);

  return (
    <div
      aria-live="polite"
      className="flex flex-col gap-3 rounded border border-outline-variant bg-surface-low p-3.5"
    >
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2">
          <span className="font-mono text-xs font-semibold text-on-surface">
            SOFTMAX SCORE · {result.inferenceMs.toFixed(1)} ms
          </span>
          {result.ciMode && (
            <span className="rounded-sm border border-outline-variant bg-surface-container px-1.5 py-0.5 font-mono text-[10px] text-primary">
              {result.matchedVia === "dual_ci" ? "Dual-CI" : "CI Active"}
            </span>
          )}
        </div>
        <span className="font-mono text-xs text-on-surface-variant tabular-nums">
          Same {samePct}% · Diff {diffPct}%
        </span>
      </div>

      <div className="grid grid-cols-1 gap-2 sm:grid-cols-2">
        <div>
          <div className="mb-1 flex justify-between font-mono text-[11px] tabular-nums">
            <span className="text-on-surface">Same Identity</span>
            <span className={isClose ? "text-secondary" : "text-success"}>{samePct}%</span>
          </div>
          <div className="h-2 w-full overflow-hidden rounded-sm bg-surface-highest">
            <div
              className={`h-full transition-[width] duration-100 ${
                isClose ? "bg-secondary" : result.isSamePerson ? "bg-success" : "bg-primary"
              }`}
              style={{ width: `${Math.min(100, Math.max(0, result.probSame * 100))}%` }}
            />
          </div>
        </div>

        <div>
          <div className="mb-1 flex justify-between font-mono text-[11px] tabular-nums">
            <span className="text-on-surface-variant">Different Identity</span>
            <span className="text-error">{diffPct}%</span>
          </div>
          <div className="h-2 w-full overflow-hidden rounded-sm bg-surface-highest">
            <div
              className="h-full bg-error transition-[width] duration-100"
              style={{ width: `${Math.min(100, Math.max(0, result.probDifferent * 100))}%` }}
            />
          </div>
        </div>
      </div>

      <div className="flex flex-wrap items-center justify-between gap-2 border-t border-outline-variant pt-2.5">
        <div className="flex items-center gap-1.5 text-xs text-on-surface-variant">
          <span>Helpful?</span>
          <button
            type="button"
            onClick={() => onFeedback(true)}
            className={`inline-flex cursor-pointer items-center gap-1 rounded-sm border px-2 py-1 font-mono text-[11px] transition-colors duration-100 ${
              result.feedback === true
                ? "border-success bg-success-container text-on-success-container"
                : "border-outline-variant bg-surface-lowest text-on-surface hover:border-primary"
            }`}
          >
            <ThumbsUp className="h-3 w-3" /> Yes
          </button>
          <button
            type="button"
            onClick={() => onFeedback(false)}
            className={`inline-flex cursor-pointer items-center gap-1 rounded-sm border px-2 py-1 font-mono text-[11px] transition-colors duration-100 ${
              result.feedback === false
                ? "border-error bg-error-container text-on-error-container"
                : "border-outline-variant bg-surface-lowest text-on-surface hover:border-primary"
            }`}
          >
            <ThumbsDown className="h-3 w-3" /> No
          </button>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <button
            type="button"
            onClick={onCopy}
            className="inline-flex cursor-pointer items-center gap-1.5 rounded-sm border border-outline-variant bg-surface-lowest px-2.5 py-1.5 text-xs font-medium text-on-surface transition-colors duration-100 hover:border-primary"
          >
            {copied ? (
              <ClipboardCheck className="h-3.5 w-3.5 text-success" />
            ) : (
              <Copy className="h-3.5 w-3.5 text-primary" />
            )}
            {copied ? "Copied" : "Copy"}
          </button>
          <button
            type="button"
            onClick={onDownloadPdf}
            disabled={pdfBusy}
            className="inline-flex cursor-pointer items-center gap-1.5 rounded-sm border border-primary bg-primary px-3 py-1.5 text-xs font-semibold text-on-primary transition-colors duration-100 hover:bg-primary-container disabled:opacity-50"
          >
            {pdfBusy ? (
              <Loader2 className="h-3.5 w-3.5 animate-spin" />
            ) : (
              <FileDown className="h-3.5 w-3.5" />
            )}
            Download Photo PDF
          </button>
        </div>
      </div>
    </div>
  );
}
