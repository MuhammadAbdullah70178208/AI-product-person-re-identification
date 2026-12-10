"use client";

import { buildNeighborhoodResponse } from "@/data/reidArchitecture";

interface NeighborhoodDiffGridProps {
  probSame: number | null;
  swapped: boolean;
}

const LEVEL_CLASSES = [
  "h-3 rounded-sm bg-surface-container",
  "h-3 rounded-sm bg-secondary-container",
  "h-3 rounded-sm bg-secondary",
  "h-3 rounded-sm bg-tertiary",
];

function SpatialMatrix({ label, cells }: { label: string; cells: number[] }) {
  return (
    <div className="flex flex-col gap-1.5">
      <span className="font-mono text-[11px] font-medium text-on-surface-variant">{label}</span>
      <div className="grid grid-cols-12 gap-1 rounded border border-outline-variant bg-surface-lowest p-2">
        {cells.map((lvl, idx) => (
          <div key={idx} className={LEVEL_CLASSES[lvl] ?? LEVEL_CLASSES[0]} />
        ))}
      </div>
    </div>
  );
}

export default function NeighborhoodDiffGrid({
  probSame,
  swapped,
}: NeighborhoodDiffGridProps) {
  const { meanDelta, caption, ki, kiPrime } = buildNeighborhoodResponse(probSame);
  const leftCells = swapped ? kiPrime : ki;
  const rightCells = swapped ? ki : kiPrime;

  return (
    <div className="flex flex-col gap-3 rounded-md border border-outline-variant bg-surface-low p-4">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex flex-col">
          <span className="text-[15px] font-semibold text-on-surface">
            L3 Cross-Input Difference Response (12 × 37 Grid)
          </span>
          <span className="text-xs text-on-surface-variant">{caption}</span>
        </div>
        <span className="font-mono text-[11px] font-medium text-primary tabular-nums">
          {meanDelta}
        </span>
      </div>

      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
        <SpatialMatrix
          label={swapped ? "K_i (Cam B → Cam A)" : "K_i (Cam A → Cam B)"}
          cells={leftCells}
        />
        <SpatialMatrix
          label={swapped ? "K'_i (Cam A → Cam B)" : "K'_i (Cam B → Cam A)"}
          cells={rightCells}
        />
      </div>
    </div>
  );
}
