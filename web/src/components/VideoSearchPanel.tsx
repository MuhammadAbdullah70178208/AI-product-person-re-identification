"use client";

import React, { useState } from "react";
import { FileDown, Film, Loader2, Play, ScanSearch, Square, Video } from "lucide-react";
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

const CAMERAS = [
  { id: "CAM-01", loc: "North Walkway" },
  { id: "CAM-02", loc: "Courtyard East" },
  { id: "CAM-03", loc: "Atrium Gate" },
  { id: "CAM-05", loc: "Plaza South" },
  { id: "CAM-06", loc: "West Exit" },
];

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
  const [selectedCam, setSelectedCam] = useState(CAMERAS[0]);
  const topMatches = [...timeline].sort((a, b) => b.probSame - a.probSame).slice(0, 6);

  return (
    <section
      aria-label="Video feed and camera selection"
      className="flex flex-col gap-4 rounded border border-outline-variant bg-surface-lowest p-5 sm:p-6"
    >
      <div className="flex flex-wrap items-center justify-between gap-4 border-b border-outline-variant pb-3">
        <div className="flex flex-wrap items-center gap-2">
          <Video className="h-4 w-4 text-primary" aria-hidden="true" />
          <h2 className="font-headline text-xl font-semibold text-on-surface">
            Video Tracklet &amp; Camera Feed
          </h2>
          <span className="rounded-sm border border-outline-variant bg-surface-container px-2 py-0.5 font-mono text-xs text-primary">
            ON-DEVICE VIDEO SCAN
          </span>
        </div>

        <div className="flex flex-wrap items-center gap-1.5" role="group" aria-label="Camera source selection">
          <span className="font-mono text-xs text-on-surface-variant">CAMERA:</span>
          {CAMERAS.map((cam) => {
            const active = selectedCam.id === cam.id;
            return (
              <button
                key={cam.id}
                type="button"
                onClick={() => setSelectedCam(cam)}
                className={`cursor-pointer rounded-sm border px-2.5 py-1 font-mono text-xs transition-colors duration-100 ${
                  active
                    ? "border-primary bg-primary text-on-primary"
                    : "border-outline-variant bg-surface-low text-on-surface-variant hover:text-on-surface"
                }`}
              >
                {cam.id}
              </button>
            );
          })}
        </div>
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
                  Select any surveillance/phone video below or click <strong>Load 4s Demo</strong> to scan timestamps for the Target Person.
                </p>
              </div>
            )}

            <div className="pointer-events-none absolute left-3 top-3 flex items-center gap-2 rounded-sm bg-inverse-surface/90 px-2.5 py-1 font-mono text-xs text-inverse-on-surface">
              <span className="inline-block h-2 w-2 rounded-full bg-secondary-container" />
              <span>
                {selectedCam.id} · {selectedCam.loc}
              </span>
            </div>

            {videoDuration > 0 && (
              <div className="pointer-events-none absolute right-3 top-3 rounded-sm bg-inverse-surface/90 px-2.5 py-1 font-mono text-xs text-inverse-on-surface tabular-nums">
                {videoDuration.toFixed(1)}s · {timeline.length} samples
              </div>
            )}
          </div>

          <div className="flex flex-wrap items-center gap-2.5 rounded border border-outline-variant bg-surface-low px-3 py-2">
            <label className="inline-flex cursor-pointer items-center gap-1.5 rounded-sm border border-outline-variant bg-surface-lowest px-3 py-1.5 text-xs font-semibold text-on-surface transition-colors duration-100 hover:border-primary">
              <Film className="h-3.5 w-3.5 text-primary" />
              Select Video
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

            <button
              type="button"
              onClick={onLoadDemoVideo}
              disabled={demoLoading}
              className="inline-flex cursor-pointer items-center gap-1.5 rounded-sm border border-outline-variant bg-surface-lowest px-3 py-1.5 text-xs font-semibold text-on-surface transition-colors duration-100 hover:border-primary disabled:opacity-50"
            >
              {demoLoading ? (
                <Loader2 className="h-3.5 w-3.5 animate-spin text-primary" />
              ) : (
                <Play className="h-3.5 w-3.5 text-primary" />
              )}
              {demoLoading ? "Generating..." : "Load 4s Demo"}
            </button>

            <label
              htmlFor="step-select"
              className="flex items-center gap-1.5 font-mono text-xs text-on-surface"
            >
              STEP:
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
                <span>Scanning 60×160 crops on-device...</span>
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

        {/* Target Query Person + Stream Details (4 cols) */}
        <div className="flex flex-col justify-between gap-3 rounded border border-outline-variant bg-surface-low p-4 lg:col-span-4">
          <div className="flex items-center justify-between border-b border-outline-variant pb-2">
            <span className="font-headline text-base font-semibold text-on-surface">
              Target Query &amp; Stream
            </span>
            <span className="font-mono text-xs text-primary">60×160×3</span>
          </div>

          <ImagePairUploader
            slot={targetSlot}
            headerTag="TARGET · QUERY"
            footerTag={`${selectedCam.id} input`}
            videoRef={targetVideoRef}
            onSelectFile={onSelectTargetFile}
            onOpenCamera={onOpenTargetCamera}
            onChangeCrop={onChangeTargetCrop}
            onGrabVideoFrame={onGrabTargetFrame}
          />

          <p className="text-xs leading-snug text-on-surface-variant">
            Face+Body Hybrid Re-ID: when your face is visible in Target &amp; Video, SCRFD + EdgeFace matches your identity even across dress/outfit changes; for back-views or distant crowds, MobileNetV3 Body Re-ID takes over.
          </p>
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
                Video Timeline Heatmap ({timeline.length} samples · {videoDuration.toFixed(1)}s)
              </h3>
              <p className="text-xs text-on-surface-variant">
                Click any timeline bar or frame card to jump directly to that timestamp.
              </p>
              {timeline.every((t) => t.probSame < 0.5) && (
                <p className="mt-1 font-mono text-[11px] text-amber-700">
                  No frame reached ≥50%: if facing away, wear matching clothes; if wearing a different dress, use a clear front/side-face Target photo and keep Multi-Crop enabled.
                </p>
              )}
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
              const isMatch = item.probSame >= 0.5;
              return (
                <button
                  key={item.timeSec}
                  type="button"
                  onClick={() => onSeekVideo(item.timeSec)}
                  title={`${formatSec(item.timeSec)} — ${pct}% (${item.cropLabel})`}
                  className={`flex-1 cursor-pointer rounded-none transition-opacity hover:opacity-80 ${
                    isMatch ? "bg-success" : "bg-surface-variant"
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
                  className={`flex cursor-pointer items-center gap-2.5 rounded border p-2.5 text-left transition-colors duration-100 hover:border-primary ${
                    isMatch
                      ? "border-success bg-surface-lowest"
                      : "border-outline-variant bg-surface-lowest"
                  }`}
                >
                  <img
                    src={m.snapshotDataUrl}
                    alt={`Frame at ${m.timeSec}s`}
                    className="h-14 w-16 shrink-0 rounded-sm border border-outline-variant object-cover"
                  />
                  <div className="min-w-0 flex-1">
                    <div className="flex items-center justify-between gap-1 font-mono text-xs tabular-nums">
                      <span className="font-semibold text-on-surface">{formatSec(m.timeSec)}</span>
                      <span
                        className={`rounded-sm px-1.5 py-0.5 text-[11px] font-semibold ${
                          isMatch
                            ? "bg-success-container text-on-success-container"
                            : "bg-surface-container text-on-surface-variant"
                        }`}
                      >
                        {(m.probSame * 100).toFixed(1)}%
                      </span>
                    </div>
                    <p className="mt-1 font-mono text-[11px] text-on-surface-variant">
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
  );
}
