"use client";

import React, { useState } from "react";
import { Expand, FileDown, Film, Loader2, ScanSearch, Square, Video } from "lucide-react";
import type { MediaSlot } from "@/data/reidArchitecture";
import { formatSec, MAX_VIDEO_SCAN_SAMPLES, type CropPreset, type VideoScanMatch } from "@/lib/reidInference";
import ImagePairUploader from "./ImagePairUploader";

interface VideoSearchPanelProps {
  targetSlot: MediaSlot;
  targetVideoRef: React.RefObject<HTMLVideoElement | null>;
  searchVideoRef: React.RefObject<HTMLVideoElement | null>;
  searchVideoUrl: string | null;
  stepSec: number;
  matchThreshold: number;
  smartMultiCrop: boolean;
  scanning: boolean;
  scanProgress: { done: number; total: number } | null;
  videoDuration: number;
  videoScanNote: string | null;
  timeline: VideoScanMatch[];
  pdfBusy: boolean;
  modelReady: boolean;
  onSelectTargetFile: (file: File | undefined) => void;
  onOpenTargetCamera: () => void;
  onChangeTargetCrop: (preset: CropPreset) => void;
  onGrabTargetFrame: () => void;
  onSelectSearchVideo: (file: File | undefined) => void;
  onChangeStepSec: (step: number) => void;
  onChangeMatchThreshold: (threshold: number) => void;
  onToggleMultiCrop: (enabled: boolean) => void;
  onStartScan: () => void;
  onStopScan: () => void;
  onSeekVideo: (timeSec: number) => void;
  onDownloadPdf: () => void;
}

const CONFIRMED_MIN = 0.78;

export default function VideoSearchPanel({
  targetSlot,
  targetVideoRef,
  searchVideoRef,
  searchVideoUrl,
  stepSec,
  matchThreshold,
  smartMultiCrop,
  scanning,
  scanProgress,
  videoDuration,
  videoScanNote,
  timeline,
  pdfBusy,
  modelReady,
  onSelectTargetFile,
  onOpenTargetCamera,
  onChangeTargetCrop,
  onGrabTargetFrame,
  onSelectSearchVideo,
  onChangeStepSec,
  onChangeMatchThreshold,
  onToggleMultiCrop,
  onStartScan,
  onStopScan,
  onSeekVideo,
  onDownloadPdf,
}: VideoSearchPanelProps) {
  const [modalFrame, setModalFrame] = useState<VideoScanMatch | null>(null);
  const confirmCut = Math.max(CONFIRMED_MIN, matchThreshold);
  const topMatches = [...timeline].sort((a, b) => b.probSame - a.probSame).slice(0, 6);
  const confirmedCount = timeline.filter((t) => t.probSame >= confirmCut).length;
  const potentialCount = timeline.filter(
    (t) => t.probSame >= matchThreshold && t.probSame < confirmCut
  ).length;

  const getTier = (prob: number) => {
    if (prob >= confirmCut) {
      return {
        label: "CONFIRMED MATCH",
        badgeClass: "bg-success-container text-on-success-container",
        borderClass: "border-success",
        barClass: "bg-success",
      };
    }
    if (prob >= matchThreshold) {
      return {
        label: "POTENTIAL MATCH",
        badgeClass: "bg-secondary-container text-on-secondary-container",
        borderClass: "border-secondary",
        barClass: "bg-secondary",
      };
    }
    return {
      label: "BELOW THRESHOLD",
      badgeClass: "bg-surface-container text-on-surface-variant",
      borderClass: "border-outline-variant",
      barClass: "bg-surface-variant",
    };
  };

  return (
    <section
      aria-label="Image-to-Video Person Search"
      className="flex flex-col gap-4 rounded border border-outline-variant bg-surface-lowest p-5 sm:p-6"
    >
      <div className="flex flex-wrap items-center justify-between gap-4 border-b border-outline-variant pb-3">
        <div className="flex flex-wrap items-center gap-2">
          <Video className="h-4 w-4 text-primary" aria-hidden="true" />
          <h2 className="font-headline text-xl font-semibold text-on-surface">
            Image-to-Video Person Search
          </h2>
          <span className="rounded-sm border border-outline-variant bg-surface-container px-2 py-0.5 font-mono text-xs text-primary">
            ONNX EMBEDDING SEARCH
          </span>
        </div>
        <span className="font-mono text-xs text-on-surface-variant">
          Potential ≥ {(matchThreshold * 100).toFixed(0)}% · Confirmed ≥ {(confirmCut * 100).toFixed(0)}%
        </span>
      </div>

      <div className="grid grid-cols-1 items-stretch gap-4 lg:grid-cols-12">
        {/* Video Viewport (8 cols) */}
        <div className="flex flex-col gap-3 lg:col-span-8">
          <div className="relative flex aspect-video w-full items-center justify-center overflow-hidden rounded-sm border border-outline-variant bg-inverse-surface">
            {searchVideoUrl ? (
              <video
                ref={searchVideoRef}
                src={searchVideoUrl}
                controls
                playsInline
                className="h-full w-full bg-black object-contain"
              />
            ) : (
              <div className="flex flex-col items-center gap-2 px-6 text-center text-inverse-on-surface/80">
                <Film className="h-8 w-8 text-secondary-container" aria-hidden="true" />
                <p className="text-xs leading-relaxed">
                  Upload any MP4 or WebM video below and click <strong>Scan Video</strong> to extract pedestrian crops and rank matches against your reference photo.
                </p>
              </div>
            )}

            {videoDuration > 0 && (
              <div className="pointer-events-none absolute right-3 top-3 rounded-sm bg-inverse-surface/90 px-2.5 py-1 font-mono text-xs text-inverse-on-surface tabular-nums">
                {videoDuration.toFixed(1)}s · {timeline.length} samples
              </div>
            )}
          </div>

          <div className="flex flex-wrap items-center gap-3 rounded border border-outline-variant bg-surface-low px-3 py-2">
            <label className="inline-flex cursor-pointer items-center gap-1.5 rounded-sm border border-outline-variant bg-surface-lowest px-3 py-1.5 text-xs font-semibold text-on-surface transition-colors duration-100 hover:border-primary">
              <Film className="h-3.5 w-3.5 text-primary" />
              Select Video
              <input
                type="file"
                accept="video/mp4,video/webm,video/quicktime,video/*"
                className="hidden"
                onChange={(e) => {
                  onSelectSearchVideo(e.target.files?.[0]);
                  e.currentTarget.value = "";
                }}
              />
            </label>

            <label
              htmlFor="step-select"
              className="flex items-center gap-1.5 font-mono text-xs text-on-surface"
            >
              INTERVAL:
              <select
                id="step-select"
                value={stepSec}
                onChange={(e) => onChangeStepSec(Number(e.target.value))}
                className="rounded-sm border border-outline-variant bg-surface-lowest px-2 py-1 font-mono text-xs text-on-surface"
              >
                <option value={0.5}>0.5s</option>
                <option value={1}>1.0s</option>
                <option value={2}>2.0s</option>
              </select>
            </label>

            <label
              htmlFor="threshold-slider"
              className="flex items-center gap-1.5 font-mono text-xs text-on-surface tabular-nums"
            >
              THRESHOLD:
              <input
                id="threshold-slider"
                type="range"
                min={0.35}
                max={0.9}
                step={0.05}
                value={matchThreshold}
                onChange={(e) => onChangeMatchThreshold(Number(e.target.value))}
                className="w-20 accent-primary"
              />
              <span>{(matchThreshold * 100).toFixed(0)}%</span>
            </label>

            <label
              htmlFor="multicrop-toggle"
              className="flex cursor-pointer items-center gap-1.5 font-mono text-xs text-on-surface"
            >
              <input
                id="multicrop-toggle"
                type="checkbox"
                checked={smartMultiCrop}
                onChange={(e) => onToggleMultiCrop(e.target.checked)}
                className="h-3.5 w-3.5 rounded-sm border-outline-variant accent-primary"
              />
              Multi-Crop
            </label>

            <div className="ml-auto flex items-center gap-2">
              {scanning ? (
                <button
                  type="button"
                  onClick={onStopScan}
                  className="inline-flex cursor-pointer items-center gap-1.5 rounded-sm border border-error bg-error px-3.5 py-1.5 text-xs font-semibold text-white"
                >
                  <Square className="h-3.5 w-3.5" />
                  Stop Scan
                </button>
              ) : (
                <button
                  type="button"
                  onClick={onStartScan}
                  disabled={!targetSlot.tensorData || !searchVideoUrl || !modelReady}
                  className="inline-flex cursor-pointer items-center gap-1.5 rounded-sm border border-primary bg-primary px-3.5 py-1.5 text-xs font-semibold text-on-primary transition-colors duration-100 hover:bg-primary-container disabled:cursor-not-allowed disabled:opacity-45"
                >
                  <ScanSearch className="h-3.5 w-3.5" />
                  Scan Video
                </button>
              )}
            </div>
          </div>

          {scanning && scanProgress && (
            <div aria-busy="true" className="rounded border border-outline-variant bg-surface-low p-3">
              <div className="mb-1.5 flex justify-between font-mono text-xs text-on-surface tabular-nums">
                <span>Extracting 60×160 crops &amp; embeddings on-device...</span>
                <span>
                  {scanProgress.done} / {scanProgress.total}
                </span>
              </div>
              <div className="h-2 w-full overflow-hidden rounded-sm bg-surface-highest">
                <div
                  className="h-full bg-primary transition-[width] duration-100"
                  style={{
                    width: `${(scanProgress.done / Math.max(1, scanProgress.total)) * 100}%`,
                  }}
                />
              </div>
            </div>
          )}
        </div>

        {/* Target Query Person (4 cols) */}
        <div className="flex flex-col justify-between gap-3 rounded border border-outline-variant bg-surface-low p-4 lg:col-span-4">
          <div className="flex items-center justify-between border-b border-outline-variant pb-2">
            <span className="font-headline text-base font-semibold text-on-surface">
              Reference Person Photo
            </span>
            <span className="font-mono text-xs text-primary">60×160×3</span>
          </div>

          <ImagePairUploader
            slot={targetSlot}
            headerTag="TARGET · QUERY"
            footerTag="Reference input"
            videoRef={targetVideoRef}
            onSelectFile={onSelectTargetFile}
            onOpenCamera={onOpenTargetCamera}
            onChangeCrop={onChangeTargetCrop}
            onGrabVideoFrame={onGrabTargetFrame}
          />

          <p className="text-xs leading-snug text-on-surface-variant">
            On-device WebAssembly scan (up to {MAX_VIDEO_SCAN_SAMPLES} sampled frames per clip; long videos auto-adjust interval). OpenCV server-side tracking (<code className="font-mono">ml/video_search.py</code>) runs locally via CLI only and is disabled on hosted Vercel serverless functions.
          </p>
          {videoScanNote && (
            <p className="rounded-sm border border-outline-variant bg-surface-lowest px-2.5 py-1.5 font-mono text-[11px] text-primary">
              {videoScanNote}
            </p>
          )}
        </div>
      </div>

      {timeline.length > 0 && (
        <div
          aria-live="polite"
          className="flex flex-col gap-3 rounded border border-outline-variant bg-surface-low p-4"
        >
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <h3 className="font-headline text-base font-semibold text-on-surface">
                Video Timeline Results ({timeline.length} samples · {videoDuration.toFixed(1)}s · {confirmedCount} confirmed, {potentialCount} potential)
              </h3>
              <p className="text-xs text-on-surface-variant">
                Click any timeline bar or timestamp card to jump in the video, or click Open Frame to inspect full resolution.
              </p>
            </div>
            <button
              type="button"
              onClick={onDownloadPdf}
              disabled={pdfBusy}
              className="inline-flex cursor-pointer items-center gap-1.5 rounded-sm border border-primary bg-primary px-3 py-1.5 text-xs font-semibold text-on-primary transition-colors duration-100 hover:bg-primary-container disabled:opacity-50"
            >
              {pdfBusy ? (
                <Loader2 className="h-3.5 w-3.5 animate-spin" />
              ) : (
                <FileDown className="h-3.5 w-3.5" />
              )}
              Download Video PDF
            </button>
          </div>

          <div className="flex h-12 items-end gap-1 rounded-sm border border-outline-variant bg-surface-lowest p-1.5">
            {timeline.map((item) => {
              const pct = Math.round(item.probSame * 100);
              const tier = getTier(item.probSame);
              return (
                <button
                  key={item.timeSec}
                  type="button"
                  onClick={() => onSeekVideo(item.timeSec)}
                  title={`${formatSec(item.timeSec)} — ${pct}% · ${tier.label} (${item.cropLabel})`}
                  className={`flex-1 cursor-pointer rounded-none transition-opacity hover:opacity-80 ${tier.barClass}`}
                  style={{ height: `${Math.max(14, pct)}%` }}
                />
              );
            })}
          </div>

          <div className="grid gap-3 sm:grid-cols-3">
            {topMatches.map((m) => {
              const tier = getTier(m.probSame);
              return (
                <div
                  key={m.timeSec}
                  className={`flex flex-col gap-2 rounded border bg-surface-lowest p-2.5 ${tier.borderClass}`}
                >
                  <button
                    type="button"
                    onClick={() => onSeekVideo(m.timeSec)}
                    className="flex cursor-pointer items-center gap-2.5 text-left"
                  >
                    <img
                      src={m.snapshotDataUrl}
                      alt={`Frame at ${m.timeSec}s`}
                      className="h-14 w-16 shrink-0 rounded-sm border border-outline-variant object-cover"
                    />
                    <div className="min-w-0 flex-1">
                      <div className="flex items-center justify-between gap-1 font-mono text-xs tabular-nums">
                        <span className="font-semibold text-on-surface">{formatSec(m.timeSec)}</span>
                        <span className={`rounded-sm px-1.5 py-0.5 text-[11px] font-semibold ${tier.badgeClass}`}>
                          {(m.probSame * 100).toFixed(1)}%
                        </span>
                      </div>
                      <p className="mt-1 font-mono text-[10px] font-semibold text-on-surface">
                        {tier.label}
                      </p>
                      <p className="font-mono text-[10px] text-on-surface-variant">
                        Region: {m.cropLabel}
                      </p>
                    </div>
                  </button>
                  <button
                    type="button"
                    onClick={() => setModalFrame(m)}
                    className="inline-flex cursor-pointer items-center justify-center gap-1 rounded-sm border border-outline-variant bg-surface-low px-2 py-1 font-mono text-[11px] font-medium text-on-surface hover:border-primary"
                  >
                    <Expand className="h-3 w-3 text-primary" />
                    Open Frame
                  </button>
                </div>
              );
            })}
          </div>
        </div>
      )}

      {modalFrame && (
        <div
          role="dialog"
          aria-modal="true"
          aria-label="Original Matching Frame"
          className="fixed inset-0 z-50 flex items-center justify-center bg-on-surface/65 p-4"
        >
          <div className="w-full max-w-2xl rounded border border-outline-variant bg-surface-lowest p-5">
            <div className="mb-3 flex items-center justify-between border-b border-outline-variant pb-2">
              <div className="font-mono text-xs font-semibold text-on-surface">
                Timestamp {formatSec(modalFrame.timeSec)} · {(modalFrame.probSame * 100).toFixed(1)}% ·{" "}
                {getTier(modalFrame.probSame).label} ({modalFrame.cropLabel})
              </div>
              <button
                type="button"
                onClick={() => setModalFrame(null)}
                className="cursor-pointer rounded-sm border border-outline-variant bg-surface-low px-2.5 py-1 font-mono text-xs text-on-surface hover:border-primary"
              >
                Close
              </button>
            </div>
            <img
              src={modalFrame.snapshotDataUrl}
              alt={`Original matching frame at ${formatSec(modalFrame.timeSec)}`}
              className="max-h-[70vh] w-full rounded-sm border border-outline-variant bg-black object-contain"
            />
          </div>
        </div>
      )}
    </section>
  );
}
