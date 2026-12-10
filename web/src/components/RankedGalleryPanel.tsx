"use client";

import { Loader2, RefreshCw, Upload } from "lucide-react";
import type { EvalDataset } from "@/data/reidArchitecture";
import type { ReIDPrediction } from "@/lib/reidInference";

export interface GalleryCandidateItem {
  id: string;
  label: string;
  imageUrl: string;
  preview60x160: string;
  tensorData: Float32Array;
  prediction: ReIDPrediction | null;
}

interface RankedGalleryPanelProps {
  dataset: EvalDataset;
  candidates: GalleryCandidateItem[];
  selectedId: string | null;
  rankingBusy: boolean;
  canRank: boolean;
  onSelectCandidate: (item: GalleryCandidateItem) => void;
  onRankAll: () => void;
  onAddPhotos: (files: FileList | null) => void;
}

export default function RankedGalleryPanel({
  dataset,
  candidates,
  selectedId,
  rankingBusy,
  canRank,
  onSelectCandidate,
  onRankAll,
  onAddPhotos,
}: RankedGalleryPanelProps) {
  const sorted = [...candidates].sort((a, b) => {
    const sa = a.prediction ? a.prediction.probSame : -1;
    const sb = b.prediction ? b.prediction.probSame : -1;
    return sb - sa;
  });

  return (
    <section
      aria-label="Ranked gallery candidates"
      className="flex flex-col gap-4 rounded-md border border-outline-variant bg-surface-lowest p-5 sm:p-6"
    >
      <header className="flex flex-wrap items-center justify-between gap-3">
        <div className="flex flex-col gap-0.5">
          <div className="flex items-center gap-2">
            <h2 className="font-headline text-[22px] font-semibold leading-tight text-on-surface">
              Ranked Gallery Candidates
            </h2>
            <span className="font-mono text-[11px] font-medium text-secondary tabular-nums">
              {dataset} · Gallery (n = {candidates.length})
            </span>
          </div>
          <p className="text-xs text-on-surface-variant">
            Select any Cam B candidate to load it into Active Pair Comparison, or add your own gallery photos.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <label className="inline-flex cursor-pointer items-center gap-1.5 rounded border border-outline-variant bg-surface-low px-3 py-1.5 text-xs font-medium text-on-surface transition-colors hover:bg-surface-container">
            <Upload className="h-3.5 w-3.5 text-secondary" />
            Add Photos
            <input
              type="file"
              accept="image/*"
              multiple
              className="hidden"
              onChange={(e) => {
                onAddPhotos(e.target.files);
                e.target.value = "";
              }}
            />
          </label>
          <button
            type="button"
            onClick={onRankAll}
            disabled={!canRank || rankingBusy || candidates.length === 0}
            className="inline-flex items-center gap-1.5 rounded bg-primary px-3 py-1.5 text-xs font-medium text-on-primary transition-colors hover:bg-primary-container disabled:cursor-not-allowed disabled:opacity-45"
          >
            {rankingBusy ? (
              <Loader2 className="h-3.5 w-3.5 animate-spin" />
            ) : (
              <RefreshCw className="h-3.5 w-3.5" />
            )}
            {rankingBusy ? "Ranking..." : "Rank vs Query"}
          </button>
        </div>
      </header>

      <div className="grid grid-cols-2 items-stretch gap-3.5 sm:grid-cols-4">
        {sorted.map((item, idx) => {
          const isSelected = item.id === selectedId;
          const pred = item.prediction;
          const conf = pred ? Math.max(pred.probSame, pred.probDifferent) : 0;
          const isClose = pred !== null && conf < 0.65;
          const isSame = pred !== null && pred.isSamePerson && !isClose;

          const scoreColor = !pred
            ? "text-on-surface-variant"
            : isClose
            ? "text-tertiary"
            : isSame
            ? "text-primary"
            : "text-error";

          const statusLabel = !pred
            ? "Pending Scan"
            : isClose
            ? "Close Call"
            : isSame
            ? "True Positive"
            : "Different ID";

          return (
            <button
              key={item.id}
              type="button"
              onClick={() => onSelectCandidate(item)}
              className={`flex h-full flex-col gap-2 rounded-md p-3 text-left transition-colors duration-150 ${
                isSelected
                  ? "border-2 border-primary bg-surface-low"
                  : "border border-outline-variant bg-surface-lowest hover:border-primary hover:bg-surface-low"
              }`}
            >
              <div className="flex w-full items-center justify-between gap-1 font-mono text-[11px] font-medium tabular-nums">
                <span className="text-on-surface-variant">#{idx + 1}</span>
                <span className={scoreColor}>
                  {pred ? pred.probSame.toFixed(3) : "—"}
                </span>
              </div>

              <div className="aspect-[2/3] w-full overflow-hidden rounded border border-outline-variant bg-surface-container">
                <img
                  src={item.imageUrl}
                  alt={`Rank ${idx + 1} candidate ${item.label}`}
                  className="h-full w-full object-cover object-top"
                />
              </div>

              <div className="mt-auto flex flex-col gap-0.5">
                <span className="truncate text-[14px] font-semibold text-on-surface">
                  {item.label}
                </span>
                <span className={`text-[11px] font-medium ${scoreColor}`}>
                  {statusLabel}
                </span>
              </div>
            </button>
          );
        })}
      </div>
    </section>
  );
}
