"use client";

import React from "react";
import { FileDown, Film, Loader2, Play, ScanSearch, Square } from "lucide-react";
import type { MediaSlot } from "@/data/reidArchitecture";
import { formatSec, type CropPreset, type VideoScanMatch } from "@/lib/reidInference";
import ImagePairUploader from "./ImagePairUploader";

interface VideoSearchPanelProps {
  targetSlot: MediaSlot;
  targetVideoRef: React.RefObject<HTMLVideoElement | null>;
  searchVideoRef: React.RefObject<HTMLVideoElement | null>;
  searchVideoUrl: string | null;
  stepSec: number;
  smartMultiCrop: boolean;
  scanning: boolean;
  scanProgress: { done: number; total: number } | null;
  videoDuration: number;
  timeline: VideoScanMatch[];
  demoLoading: boolean;
  pdfBusy: boolean;
  modelReady: boolean;
  onSelectTargetFile: (file: File | undefined) => void;
  onOpenTargetCamera: () => void;
  onChangeTargetCrop: (preset: CropPreset) => void;
  onGrabTargetFrame: () => void;
  onSelectSearchVideo: (url: string) => void;
  onChangeStepSec: (step: number) => void;
  onToggleMultiCrop: (enabled: boolean) => void;
  onLoadDemoVideo: () => void;
  onStartScan: () => void;
  onStopScan: () => void;
  onSeekVideo: (timeSec: number) => void;
  onDownloadPdf: () => void;
}

export default function VideoSearchPanel({
  targetSlot,
  targetVideoRef,
  searchVideoRef,
  searchVideoUrl,
  stepSec,
  smartMultiCrop,
  scanning,
  scanProgress,
  videoDuration,
  timeline,
  demoLoading,
  pdfBusy,
  modelReady,
  onSelectTargetFile,
  onOpenTargetCamera,
  onChangeTargetCrop,
  onGrabTargetFrame,
  onSelectSearchVideo,
  onChangeStepSec,
  onToggleMultiCrop,
  onLoadDemoVideo,
  onStartScan,
  onStopScan,
  onSeekVideo,
  onDownloadPdf,
}: VideoSearchPanelProps) {
  const topMatches = [...timeline].sort((a, b) => b.probSame - a.probSame).slice(0, 6);

  return (
    <div className="grid grid-cols-1 items-start gap-6 lg:grid-cols-12">
      {/* Left 5 cols: Target Query Person */}
      <section
        aria-label="Target pedestrian query"
        className="flex flex-col gap-5 rounded-md border border-outline-variant bg-surface-lowest p-5 sm:p-6 lg:col-span-5"
      >
        <header className="flex flex-wrap items-start justify-between gap-2">
          <div className="flex flex-col gap-1">
            <h2 className="font-headline text-[22px] font-semibold leading-tight text-on-surface">
              Target Query Person
            </h2>
            <p className="text-xs text-on-surface-variant">
              Provide a reference photo, webcam shot, or grabbed video frame (60×160×3 RGB).
            </p>
          </div>
          <button
            type="button"
            onClick={onLoadDemoVideo}
            disabled={demoLoading}
            className="inline-flex items-center gap-1.5 rounded border border-outline-variant bg-surface-low px-3 py-1.5 text-xs font-medium text-on-surface transition-colors hover:bg-surface-container disabled:opacity-50"
          >
            {demoLoading ? (
              <Loader2 className="h-3.5 w-3.5 animate-spin text-primary" />
            ) : (
              <Play className="h-3.5 w-3.5 text-primary" />
            )}
            {demoLoading ? "Building 4s Demo..." : "Load 4s Demo"}
          </button>
        </header>

        <ImagePairUploader
          slot={targetSlot}
          tensorTag="f_target ∈ R^(12×37)"
          videoRef={targetVideoRef}
          onSelectFile={onSelectTargetFile}
          onOpenCamera={onOpenTargetCamera}
          onChangeCrop={onChangeTargetCrop}
          onGrabVideoFrame={onGrabTargetFrame}
        />

        <div className="flex flex-col gap-3 rounded-md border border-outline-variant bg-surface-low p-4">
          <span className="text-xs font-semibold text-on-surface">Scan Parameters</span>
          <div className="flex flex-wrap items-center justify-between gap-3 text-xs text-on-surface-variant">
            <label htmlFor="step-select" className="flex items-center gap-2 font-medium text-on-surface">
              Sample Step:
              <select
                id="step-select"
                value={stepSec}
                onChange={(e) => onChangeStepSec(Number(e.target.value))}
                className="rounded border border-outline-variant bg-surface-lowest px-2.5 py-1 font-mono text-xs text-on-surface"
              >
                <option value={0.5}>0.5s</option>
                <option value={1}>1.0s</option>
                <option value={2}>2.0s</option>
              </select>
            </label>

            <label
              htmlFor="multicrop-toggle"
              className="flex cursor-pointer items-center gap-2 font-medium text-on-surface"
            >
              <input
                id="multicrop-toggle"
                type="checkbox"
                checked={smartMultiCrop}
                onChange={(e) => onToggleMultiCrop(e.target.checked)}
                className="h-4 w-4 rounded border-outline-variant accent-primary"
              />
              Smart Multi-Crop (Left / Center / Right / Full)
            </label>
          </div>
        </div>
      </section>

      {/* Right 7 cols: Search Video Player & Timeline Matches */}
      <section
        aria-label="Search video timeline"
        className="flex flex-col gap-5 rounded-md border border-outline-variant bg-surface-lowest p-5 sm:p-6 lg:col-span-7"
      >
        <header className="flex flex-wrap items-baseline justify-between gap-2">
          <div className="flex flex-col gap-0.5">
            <h2 className="font-headline text-[22px] font-semibold leading-tight text-on-surface">
              Video Timeline Search
            </h2>
            <p className="text-xs text-on-surface-variant">
              Upload any MP4, WebM, or MOV video to locate timestamps matching the target person.
            </p>
          </div>
          <span className="font-mono text-[11px] font-medium text-secondary">MP4 / WebM / MOV</span>
        </header>

        <div className="relative flex h-64 items-center justify-center overflow-hidden rounded border border-outline-variant bg-surface-low">
          {searchVideoUrl ? (
            <video
              ref={searchVideoRef}
              src={searchVideoUrl}
              controls
              playsInline
              className="h-full w-full bg-black object-contain"
            />
          ) : (
            <div className="flex flex-col items-center gap-2 px-6 text-center text-on-surface-variant">
              <Film className="h-8 w-8 text-outline" aria-hidden="true" />
              <p className="text-xs leading-relaxed">
                Select a video file below or click <strong>Load 4s Demo</strong> to test timeline scanning.
              </p>
            </div>
          )}
        </div>

        <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
          <label className="flex cursor-pointer items-center justify-center gap-2 rounded border border-outline-variant bg-surface-low px-4 py-2.5 text-xs font-medium text-on-surface transition-colors hover:bg-surface-container">
            <Film className="h-4 w-4 text-secondary" />
            Select Video File
            <input
              type="file"
              accept="video/*"
              className="hidden"
              onChange={(e) => {
                const f = e.target.files?.[0];
                if (!f) return;
                onSelectSearchVideo(URL.createObjectURL(f));
              }}
            />
          </label>

          {scanning ? (
            <button
              type="button"
              onClick={onStopScan}
              className="flex items-center justify-center gap-2 rounded bg-error px-4 py-2.5 text-xs font-medium text-white transition-colors hover:opacity-90"
            >
              <Square className="h-4 w-4" />
              Stop Scan
            </button>
          ) : (
            <button
              type="button"
              onClick={onStartScan}
              disabled={!targetSlot.tensorData || !searchVideoUrl || !modelReady}
              className="flex items-center justify-center gap-2 rounded bg-primary px-4 py-2.5 text-xs font-medium text-on-primary transition-colors hover:bg-primary-container disabled:cursor-not-allowed disabled:opacity-45"
            >
              <ScanSearch className="h-4 w-4" />
              Scan Video on Device
            </button>
          )}
        </div>

        {scanning && scanProgress && (
          <div
            aria-busy="true"
            className="rounded border border-outline-variant bg-surface-low p-3.5"
          >
            <div className="mb-2 flex justify-between font-mono text-xs text-on-surface tabular-nums">
              <span>Evaluating 60×160 crops on-device...</span>
              <span>
                {scanProgress.done} / {scanProgress.total}
              </span>
            </div>
            <div className="h-2 w-full overflow-hidden rounded-full bg-surface-highest">
              <div
                className="h-full bg-primary transition-[width] duration-150"
                style={{
                  width: `${(scanProgress.done / Math.max(1, scanProgress.total)) * 100}%`,
                }}
              />
            </div>
          </div>
        )}

        {timeline.length > 0 && (
          <div
            aria-live="polite"
            className="flex flex-col gap-4 rounded-md border border-outline-variant bg-surface-low p-4"
          >
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div>
                <h3 className="text-[15px] font-semibold text-on-surface">
                  Timeline Heatmap ({timeline.length} samples · {videoDuration.toFixed(1)}s)
                </h3>
                <p className="text-xs text-on-surface-variant">
                  Click any bar or candidate card to seek the video player.
                </p>
              </div>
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

            <div className="flex h-12 items-end gap-1 rounded border border-outline-variant bg-surface-lowest p-2">
              {timeline.map((item) => {
                const pct = Math.round(item.probSame * 100);
                const isMatch = item.probSame >= 0.5;
                return (
                  <button
                    key={item.timeSec}
                    type="button"
                    onClick={() => onSeekVideo(item.timeSec)}
                    title={`${formatSec(item.timeSec)} — ${pct}% (${item.cropLabel})`}
                    className={`flex-1 rounded-sm transition-opacity hover:opacity-80 ${
                      isMatch ? "bg-primary" : "bg-surface-highest"
                    }`}
                    style={{ height: `${Math.max(14, pct)}%` }}
                  />
                );
              })}
            </div>

            <div className="grid gap-3 sm:grid-cols-3">
              {topMatches.map((m) => {
                const isMatch = m.probSame >= 0.5;
                return (
                  <button
                    key={m.timeSec}
                    type="button"
                    onClick={() => onSeekVideo(m.timeSec)}
                    className={`flex items-center gap-2.5 rounded border p-2.5 text-left transition-colors hover:bg-surface-container ${
                      isMatch
                        ? "border-primary bg-surface-lowest"
                        : "border-outline-variant bg-surface-lowest"
                    }`}
                  >
                    <img
                      src={m.snapshotDataUrl}
                      alt={`Frame at ${m.timeSec}s`}
                      className="h-14 w-16 shrink-0 rounded-sm object-cover"
                    />
                    <div className="min-w-0 flex-1">
                      <div className="flex items-center justify-between gap-1">
                        <span className="font-mono text-xs font-semibold text-on-surface tabular-nums">
                          {formatSec(m.timeSec)}
                        </span>
                        <span
                          className={`rounded-sm px-1.5 py-0.5 font-mono text-[10px] font-medium tabular-nums ${
                            isMatch
                              ? "bg-primary/10 text-primary"
                              : "bg-surface-container text-on-surface-variant"
                          }`}
                        >
                          {(m.probSame * 100).toFixed(1)}%
                        </span>
                      </div>
                      <p className="mt-1 text-[11px] text-on-surface-variant">
                        Region: {m.cropLabel}
                      </p>
                    </div>
                  </button>
                );
              })}
            </div>
          </div>
        )}
      </section>
    </div>
  );
}
