"use client";

import { buildNeighborhoodResponse } from "@/data/reidArchitecture";

interface NeighborhoodDiffGridProps {
  probSame: number | null;
  swapped: boolean;
  mode?: "bridge" | "heatmap";
}

const PATCH_COLORS = [
  "bg-surface-variant",
  "bg-primary-container",
  "bg-primary",
  "bg-secondary-container",
];

const MATRIX_COLORS = [
  "bg-surface-container",
  "bg-surface-variant",
  "bg-primary-container",
  "bg-secondary",
];

function SpatialMatrix({ label, cells }: { label: string; cells: number[] }) {
  return (
    <div className="flex flex-col gap-1">
      <span className="font-mono text-[11px] font-medium text-on-surface-variant">{label}</span>
      <div className="grid grid-cols-12 gap-1 rounded-sm border border-outline-variant bg-surface-lowest p-1.5">
        {cells.map((lvl, idx) => (
          <div key={idx} className={`h-2.5 rounded-none ${MATRIX_COLORS[lvl] ?? MATRIX_COLORS[0]}`} />
        ))}
      </div>
    </div>
  );
}

export default function NeighborhoodDiffGrid({
  probSame,
  swapped,
  mode = "heatmap",
}: NeighborhoodDiffGridProps) {
  const { meanDelta, caption, patch5x5, ki, kiPrime } = buildNeighborhoodResponse(probSame);

  if (mode === "bridge") {
    return (
      <div className="flex w-full flex-col items-center gap-2 rounded border border-outline-variant bg-surface-low p-3 text-center">
        <span className="font-mono text-xs font-semibold text-primary">NEIGHBORHOOD DIFF</span>
        <div
          aria-hidden="true"
          className="grid grid-cols-5 gap-1 rounded-sm border border-outline-variant bg-surface-lowest p-1.5"
        >
          {patch5x5.map((lvl, idx) => (
            <span
              key={idx}
              className={`h-3 w-3 rounded-none ${PATCH_COLORS[lvl] ?? PATCH_COLORS[0]}`}
            />
          ))}
        </div>
        <p className="text-xs leading-snug text-on-surface-variant">{caption}</p>
        <span className="font-mono text-[11px] text-primary tabular-nums">{meanDelta}</span>
      </div>
    );
  }

  const leftCells = swapped ? kiPrime : ki;
  const rightCells = swapped ? ki : kiPrime;

  return (
    <div className="flex flex-col gap-3 rounded border border-outline-variant bg-surface-low p-3.5">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex flex-col">
          <span className="font-mono text-xs font-semibold text-on-surface">
            K_i &amp; K&#39;_i Cross-Input Difference Maps (12 × 37)
          </span>
          <span className="text-xs text-on-surface-variant">{caption}</span>
        </div>
        <span className="font-mono text-xs font-semibold text-primary tabular-nums">{meanDelta}</span>
      </div>

      <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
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
