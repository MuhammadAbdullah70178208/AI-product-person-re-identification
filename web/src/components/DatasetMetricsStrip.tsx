import { ACTIVE_BENCHMARK_SUMMARY } from "@/data/reidArchitecture";

interface DatasetMetricsStripProps {
  totalRuns: number;
  psiStatus: string;
}

export default function DatasetMetricsStrip({
  totalRuns,
  psiStatus,
}: DatasetMetricsStripProps) {
  const info = ACTIVE_BENCHMARK_SUMMARY;

  return (
    <section
      aria-label="Dataset summary metrics"
      className="grid grid-cols-1 items-stretch gap-4 sm:grid-cols-2 lg:grid-cols-4"
    >
      <article className="flex h-full flex-col justify-between gap-2 rounded border border-outline-variant bg-surface-lowest p-4">
        <span className="font-mono text-xs text-on-surface-variant">ACTIVE BENCHMARK</span>
        <div className="flex items-baseline justify-between gap-2">
          <span className="font-headline text-base font-semibold text-on-surface">{info.name}</span>
          <span className="font-mono text-xs text-primary tabular-nums">{info.ids}</span>
        </div>
      </article>

      <article className="flex h-full flex-col justify-between gap-2 rounded border border-outline-variant bg-surface-lowest p-4">
        <span className="font-mono text-xs text-on-surface-variant">
          {info.metricLabel.toUpperCase()}
        </span>
        <div className="flex items-baseline justify-between gap-2">
          <span className="font-mono text-xl font-semibold text-primary tabular-nums">
            {info.metricValue}
          </span>
          <span className="font-mono text-xs text-on-surface-variant tabular-nums">
            {info.protocolSub}
          </span>
        </div>
      </article>

      <article className="flex h-full flex-col justify-between gap-2 rounded border border-outline-variant bg-surface-lowest p-4">
        <span className="font-mono text-xs text-on-surface-variant">INPUT TENSOR</span>
        <div className="flex items-baseline justify-between gap-2">
          <span className="font-mono text-xl font-semibold text-on-surface tabular-nums">
            {info.tensor}
          </span>
          <span className="font-mono text-xs text-on-surface-variant">Normalized RGB</span>
        </div>
      </article>

      <article className="flex h-full flex-col justify-between gap-2 rounded border border-outline-variant bg-surface-lowest p-4">
        <span className="font-mono text-xs text-on-surface-variant">PROTOCOL &amp; DRIFT</span>
        <div className="flex items-baseline justify-between gap-2">
          <span className="font-headline text-base font-semibold text-on-surface">
            {info.protocol}
          </span>
          <span className="font-mono text-xs text-on-surface-variant tabular-nums">
            {totalRuns > 0 ? `${totalRuns} runs · ${psiStatus}` : "Idle"}
          </span>
        </div>
      </article>
    </section>
  );
}
