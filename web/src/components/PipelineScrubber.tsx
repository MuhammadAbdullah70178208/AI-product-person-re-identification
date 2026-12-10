"use client";

import { useState } from "react";
import { PIPELINE_STAGES } from "@/data/reidArchitecture";
import NeighborhoodDiffGrid from "./NeighborhoodDiffGrid";

interface PipelineScrubberProps {
  probSame: number | null;
  swapped: boolean;
}

export default function PipelineScrubber({ probSame, swapped }: PipelineScrubberProps) {
  const [stageIdx, setStageIdx] = useState<number>(2);
  const active = PIPELINE_STAGES[stageIdx] ?? PIPELINE_STAGES[2];

  return (
    <div className="flex flex-col gap-3 border-t border-outline-variant pt-4">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <h3 className="font-headline text-base font-semibold text-on-surface">
          Network Pipeline Scrubber
        </h3>
        <span className="font-mono text-xs text-primary">{active.tensor}</span>
      </div>

      <div
        role="group"
        aria-label="Network architecture stages"
        className="grid grid-cols-2 gap-2 sm:grid-cols-3 lg:grid-cols-6"
      >
        {PIPELINE_STAGES.map((st) => {
          const isSelected = st.index === stageIdx;
          return (
            <button
              key={st.num}
              type="button"
              onClick={() => setStageIdx(st.index)}
              className={`cursor-pointer rounded p-2 text-left transition-colors duration-100 ${
                isSelected
                  ? "border-2 border-primary bg-surface-container"
                  : "border border-outline-variant bg-surface-low hover:border-primary"
              }`}
            >
              <span
                className={`block font-mono text-xs ${
                  isSelected ? "text-primary" : "text-on-surface-variant"
                }`}
              >
                {st.num}
              </span>
              <span className="block text-xs font-semibold text-on-surface">{st.shortTitle}</span>
            </button>
          );
        })}
      </div>

      <p className="text-sm leading-snug text-on-surface-variant">{active.desc}</p>

      <NeighborhoodDiffGrid probSame={probSame} swapped={swapped} mode="heatmap" />
    </div>
  );
}
