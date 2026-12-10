"use client";

import { DATASET_SUMMARIES, type EvalDataset } from "@/data/reidArchitecture";

interface DatasetMetricsStripProps {
  dataset: EvalDataset;
  totalRuns: number;
  psiStatus: string;
}

export default function DatasetMetricsStrip({
  dataset,
  totalRuns,
  psiStatus,
}: DatasetMetricsStripProps) {
  const info = DATASET_SUMMARIES[dataset];

  return (
    <section
      aria-label="Dataset summary metrics"
      className="grid grid-cols-1 items-stretch gap-4 sm:grid-cols-2 lg:grid-cols-4"
    >
      <article className="flex h-full flex-col justify-between gap-2 rounded border border-outline-variant bg-surface-lowest p-4">
        <span className="font-mono text-xs text-on-surface-variant">ACTIVE DATASET</span>
        <div className="flex items-baseline justify-between gap-2">
          <span className="font-headline text-lg font-semibold text-on-surface">{info.name}</span>
          <span className="font-mono text-xs text-primary tabular-nums">{info.ids}</span>
        </div>
      </article>

      <article className="flex h-full flex-col justify-between gap-2 rounded border border-outline-variant bg-surface-lowest p-4">
        <span className="font-mono text-xs text-on-surface-variant">RANK-1 ACCURACY</span>
        <div className="flex items-baseline justify-between gap-2">
          <span className="font-mono text-xl font-semibold text-primary tabular-nums">
            {info.rank1}
          </span>
          <span className="font-mono text-xs text-success tabular-nums">{info.delta}</span>
        </div>
      </article>

      <article className="flex h-full flex-col justify-between gap-2 rounded border border-outline-variant bg-surface-lowest p-4">
        <span className="font-mono text-xs text-on-surface-variant">INPUT TENSOR</span>
        <div className="flex items-baseline justify-between gap-2">
          <span className="font-mono text-xl font-semibold text-on-surface tabular-nums">
            {info.tensor}
          </span>
          <span className="font-mono text-xs text-on-surface-variant">RGB Pair</span>
        </div>
      </article>

      <article className="flex h-full flex-col justify-between gap-2 rounded border border-outline-variant bg-surface-lowest p-4">
        <span className="font-mono text-xs text-on-surface-variant">TRAINING &amp; DRIFT</span>
        <div className="flex items-baseline justify-between gap-2">
          <span className="font-headline text-lg font-semibold text-on-surface">
            {info.protocol}
          </span>
          <span className="font-mono text-xs text-on-surface-variant tabular-nums">
            {totalRuns > 0 ? `${totalRuns} runs · ${psiStatus}` : info.protocolSub}
          </span>
        </div>
      </article>
    </section>
  );
}
