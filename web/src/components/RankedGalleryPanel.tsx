"use client";

import { Loader2, RefreshCw, Upload } from "lucide-react";
import type { ReIDPrediction } from "@/lib/reidInference";

export interface GalleryCandidateItem {
  id: string;
  label: string;
  imageUrl: string;
  preview60x160: string;
  tensorData: Float32Array;
  faceEmb?: Float32Array | null;
  prediction: ReIDPrediction | null;
}

interface RankedGalleryPanelProps {
  candidates: GalleryCandidateItem[];
  selectedId: string | null;
  rankingBusy: boolean;
  canRank: boolean;
  onSelectCandidate: (item: GalleryCandidateItem) => void;
  onRankAll: () => void;
  onAddPhotos: (files: FileList | null) => void;
}

export default function RankedGalleryPanel({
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
    <aside aria-label="Top-K Gallery Ranking" className="flex flex-col gap-4 lg:col-span-4">
      <article className="flex h-full flex-col gap-4 rounded border border-outline-variant bg-surface-lowest p-5 sm:p-6">
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-outline-variant pb-3">
          <div>
            <h2 className="font-headline text-xl font-semibold text-on-surface">
              Top-K Gallery Ranking
            </h2>
            <span className="font-mono text-xs text-on-surface-variant">
              K = {candidates.length} · Click to inspect
            </span>
          </div>

          <div className="flex items-center gap-1.5">
            <label className="inline-flex cursor-pointer items-center gap-1 rounded-sm border border-outline-variant bg-surface-low px-2.5 py-1 text-xs font-semibold text-on-surface transition-colors duration-100 hover:border-primary">
              <Upload className="h-3.5 w-3.5 text-primary" />
              Add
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
              className="inline-flex cursor-pointer items-center gap-1 rounded-sm border border-primary bg-primary px-2.5 py-1 text-xs font-semibold text-on-primary transition-colors duration-100 hover:bg-primary-container disabled:cursor-not-allowed disabled:opacity-45"
            >
              {rankingBusy ? (
                <Loader2 className="h-3.5 w-3.5 animate-spin" />
              ) : (
                <RefreshCw className="h-3.5 w-3.5" />
              )}
              Rank
            </button>
          </div>
        </div>

        <div className="flex flex-col gap-3">
          {sorted.map((item, idx) => {
            const isSelected = item.id === selectedId;
            const pred = item.prediction;
            const conf = pred ? Math.max(pred.probSame, pred.probDifferent) : 0;
            const isClose = pred !== null && conf < 0.65;
            const isSame = pred !== null && pred.isSamePerson && !isClose;

            const scoreClass = !pred
              ? "text-on-surface-variant"
              : isClose
              ? "text-secondary"
              : isSame
              ? "text-primary"
              : "text-on-surface-variant";

            const tagClass = !pred
              ? "text-on-surface-variant"
              : isClose
              ? "text-secondary"
              : isSame
              ? "text-success"
              : "text-error";

            const tagText = !pred
              ? "PENDING"
              : isClose
              ? "CLOSE CALL"
              : isSame
              ? "TRUE POS"
              : "TRUE NEG";

            return (
              <button
                key={item.id}
                type="button"
                onClick={() => onSelectCandidate(item)}
                className={`flex w-full cursor-pointer items-center gap-3 rounded p-3 text-left transition-colors duration-100 ${
                  isSelected
                    ? "border-2 border-primary bg-surface-low"
                    : "border border-outline-variant bg-surface-lowest hover:border-primary"
                }`}
              >
                <img
                  src={item.imageUrl}
                  alt={`Rank ${idx + 1} candidate ${item.label}`}
                  className="h-16 w-12 shrink-0 rounded-sm border border-outline-variant object-cover object-top"
                />
                <div className="flex min-w-0 flex-1 flex-col gap-1">
                  <div className="flex items-center justify-between gap-2">
                    <span className="truncate font-headline text-[15px] font-semibold text-on-surface">
                      Rank #{idx + 1} · {item.label}
                    </span>
                    <span className={`font-mono text-xs font-semibold tabular-nums ${scoreClass}`}>
                      {pred ? `${(pred.probSame * 100).toFixed(1)}%` : "—"}
                    </span>
                  </div>
                  <div className="flex items-center justify-between gap-2 font-mono text-xs">
                    <span className="text-on-surface-variant">CAM-B · 60×160</span>
                    <span className={tagClass}>{tagText}</span>
                  </div>
                </div>
              </button>
            );
          })}
        </div>
      </article>
    </aside>
  );
}
