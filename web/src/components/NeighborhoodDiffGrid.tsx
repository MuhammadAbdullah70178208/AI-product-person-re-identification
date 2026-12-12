"use client";

import { ArrowLeftRight } from "lucide-react";

interface NeighborhoodDiffGridProps {
  probSame: number | null;
  swapped?: boolean;
}

export default function NeighborhoodDiffGrid({
  probSame,
  swapped = false,
}: NeighborhoodDiffGridProps) {
  const scorePct = probSame !== null ? `${(probSame * 100).toFixed(1)}%` : "—";
  const isMatch = probSame !== null && probSame >= 0.5;

  return (
    <div className="flex w-full flex-col items-center gap-2 rounded border border-outline-variant bg-surface-low p-3 text-center">
      <div className="flex items-center gap-1.5 font-mono text-[11px] font-semibold text-on-surface">
        <ArrowLeftRight className="h-3.5 w-3.5 text-primary" />
        <span>ONNX Metric Bridge</span>
      </div>
      <div className="text-[11px] text-on-surface-variant">
        {swapped ? "Cam B → Cam A" : "Cam A → Cam B"}
      </div>
      <div
        className={`rounded-sm border px-2.5 py-1 font-mono text-sm font-semibold tabular-nums ${
          probSame === null
            ? "border-outline-variant bg-surface-lowest text-on-surface-variant"
            : isMatch
            ? "border-success bg-success-container text-on-success-container"
            : "border-error bg-error-container text-on-error-container"
        }`}
      >
        {scorePct}
      </div>
      <div className="font-mono text-[10px] text-on-surface-variant">
        5-Strip Body · PairHead Softmax
      </div>
    </div>
  );
}
