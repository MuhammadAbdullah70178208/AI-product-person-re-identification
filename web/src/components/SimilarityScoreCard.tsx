"use client";

import {
  AlertTriangle,
  CheckCircle2,
  ClipboardCheck,
  Copy,
  FileDown,
  Loader2,
  ThumbsDown,
  ThumbsUp,
  XCircle,
} from "lucide-react";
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
        className="space-y-3 rounded-md border border-outline-variant bg-surface-low p-4"
      >
        <div className="h-5 w-1/2 rounded-sm bg-surface-highest" />
        <div className="h-2.5 w-full rounded-full bg-surface-highest" />
        <div className="h-3.5 w-4/5 rounded-sm bg-surface-highest" />
      </div>
    );
  }

  if (!result) {
    return (
      <p className="rounded-md border border-dashed border-outline-variant bg-surface-low p-4 text-center text-xs text-on-surface-variant">
        Select two pedestrian photos, live camera shots, or video frames above and click{" "}
        <strong>Compare Both Views</strong> to inspect Softmax probabilities and L3 difference maps.
      </p>
    );
  }

  const conf = Math.max(result.probSame, result.probDifferent);
  const isCloseCall = conf < 0.65;
  const samePct = (result.probSame * 100).toFixed(1);
  const diffPct = (result.probDifferent * 100).toFixed(1);
  const verdictLabel = isCloseCall
    ? "Low Confidence · Close Call"
    : result.isSamePerson
    ? "True Positive · Same"
    : "True Negative · Different";

  const diagnosis = result.isSamePerson
    ? "Both 60×160 views align across upper and lower clothing patch summaries. Cross-input neighborhood differences K_i and K'_i remain low and spatially uniform."
    : "Tied Conv 2 and 5×5 neighborhood difference maps K_i / K'_i detected strong appearance divergence across upper torso and lower-body regions before FC-500 classification.";

  return (
    <div aria-live="polite" className="flex flex-col gap-4">
      <div className="flex flex-col gap-3 rounded-md border border-outline-variant bg-surface-low p-4">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-2">
            {isCloseCall ? (
              <AlertTriangle className="h-5 w-5 text-tertiary" />
            ) : result.isSamePerson ? (
              <CheckCircle2 className="h-5 w-5 text-primary" />
            ) : (
              <XCircle className="h-5 w-5 text-error" />
            )}
            <span className="text-[15px] font-semibold text-on-surface">
              Softmax Similarity Output
            </span>
          </div>

          <span
            role="status"
            className={`inline-flex items-center rounded-full px-2.5 py-1 text-xs font-medium ${
              isCloseCall
                ? "bg-tertiary text-on-tertiary"
                : result.isSamePerson
                ? "border border-primary/25 bg-primary/10 text-primary"
                : "bg-error-container text-on-error-container"
            }`}
          >
            {verdictLabel}
          </span>
        </div>

        <div className="flex items-baseline justify-between border-b border-outline-variant pb-2">
          <span className="font-mono text-xs text-on-surface-variant tabular-nums">
            Latency: {result.inferenceMs.toFixed(1)} ms
          </span>
          <span
            className={`font-mono text-[20px] font-semibold tabular-nums ${
              isCloseCall ? "text-tertiary" : result.isSamePerson ? "text-primary" : "text-error"
            }`}
          >
            {result.probSame.toFixed(3)}
          </span>
        </div>

        <div className="flex flex-col gap-2">
          <div className="flex items-center justify-between text-xs">
            <span className="font-medium text-on-surface">Same Identity</span>
            <span className="font-mono font-medium text-on-surface tabular-nums">{samePct}%</span>
          </div>
          <div className="h-2.5 w-full overflow-hidden rounded-full bg-surface-highest">
            <div
              className="h-full rounded-full bg-primary transition-[width] duration-150"
              style={{ width: `${Math.min(100, Math.max(0, result.probSame * 100))}%` }}
            />
          </div>

          <div className="flex items-center justify-between pt-1 text-xs">
            <span className="font-medium text-on-surface-variant">Different Identity</span>
            <span className="font-mono font-medium text-on-surface-variant tabular-nums">
              {diffPct}%
            </span>
          </div>
          <div className="h-2 w-full overflow-hidden rounded-full bg-surface-highest">
            <div
              className="h-full rounded-full bg-secondary transition-[width] duration-150"
              style={{ width: `${Math.min(100, Math.max(0, result.probDifferent * 100))}%` }}
            />
          </div>
        </div>
      </div>

      <div className="flex flex-col gap-1">
        <span className="text-xs font-medium text-on-surface">
          Neighborhood Difference Diagnosis
        </span>
        <p className="text-sm leading-relaxed text-on-surface-variant">{diagnosis}</p>
      </div>

      <div className="flex flex-wrap items-center justify-between gap-2 border-t border-outline-variant pt-3">
        <div className="flex items-center gap-1.5 text-xs text-on-surface-variant">
          <span>Helpful?</span>
          <button
            type="button"
            onClick={() => onFeedback(true)}
            className={`inline-flex items-center gap-1 rounded border px-2 py-1 text-xs font-medium transition-colors ${
              result.feedback === true
                ? "border-primary bg-primary text-on-primary"
                : "border-outline-variant bg-surface-lowest text-on-surface hover:bg-surface-container"
            }`}
          >
            <ThumbsUp className="h-3 w-3" /> Yes
          </button>
          <button
            type="button"
            onClick={() => onFeedback(false)}
            className={`inline-flex items-center gap-1 rounded border px-2 py-1 text-xs font-medium transition-colors ${
              result.feedback === false
                ? "border-error bg-error-container text-on-error-container"
                : "border-outline-variant bg-surface-lowest text-on-surface hover:bg-surface-container"
            }`}
          >
            <ThumbsDown className="h-3 w-3" /> No
          </button>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <button
            type="button"
            onClick={onCopy}
            className="inline-flex items-center gap-1.5 rounded border border-outline-variant bg-surface-lowest px-3 py-1.5 text-xs font-medium text-on-surface transition-colors hover:bg-surface-low"
          >
            {copied ? (
              <ClipboardCheck className="h-3.5 w-3.5 text-primary" />
            ) : (
              <Copy className="h-3.5 w-3.5 text-secondary" />
            )}
            {copied ? "Copied" : "Copy Result"}
          </button>
          <button
            type="button"
            onClick={onDownloadPdf}
            disabled={pdfBusy}
            className="inline-flex items-center gap-1.5 rounded bg-primary px-3 py-1.5 text-xs font-medium text-on-primary transition-colors hover:bg-primary-container disabled:opacity-50"
          >
            {pdfBusy ? (
              <Loader2 className="h-3.5 w-3.5 animate-spin" />
            ) : (
              <FileDown className="h-3.5 w-3.5" />
            )}
            Download PDF Report
          </button>
        </div>
      </div>
    </div>
  );
}
