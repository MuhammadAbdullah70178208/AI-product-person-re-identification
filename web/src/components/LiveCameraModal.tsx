"use client";

import React from "react";
import { Camera, RefreshCw, Upload } from "lucide-react";

interface LiveCameraModalProps {
  targetLabel: string;
  cameraErr: string | null;
  liveVideoRef: React.RefObject<HTMLVideoElement | null>;
  onClose: () => void;
  onToggleFacing: () => void;
  onCapture: () => void;
  onFallbackFile: (file: File | undefined) => void;
}

export default function LiveCameraModal({
  targetLabel,
  cameraErr,
  liveVideoRef,
  onClose,
  onToggleFacing,
  onCapture,
  onFallbackFile,
}: LiveCameraModalProps) {
  return (
    <div
      role="dialog"
      aria-modal="true"
      aria-label="Live Camera Capture"
      className="fixed inset-0 z-50 flex items-center justify-center bg-on-surface/55 p-4"
    >
      <div className="w-full max-w-lg rounded border border-outline-variant bg-surface-lowest p-5">
        <div className="mb-3 flex items-center justify-between border-b border-outline-variant pb-2.5">
          <h2 className="flex items-center gap-2 font-headline text-lg font-semibold text-on-surface">
            <Camera className="h-4 w-4 text-primary" />
            Live Camera ({targetLabel})
          </h2>
          <button
            type="button"
            onClick={onClose}
            className="cursor-pointer rounded-sm border border-outline-variant bg-surface-low px-2.5 py-1 font-mono text-xs font-medium text-on-surface hover:border-primary"
          >
            Close
          </button>
        </div>

        {cameraErr ? (
          <div className="rounded border border-error/40 bg-error-container p-4 text-xs text-on-error-container">
            <p>{cameraErr}</p>
            <label className="mt-3 inline-flex cursor-pointer items-center gap-1.5 rounded-sm border border-outline-variant bg-surface-lowest px-3 py-2 text-xs font-medium text-on-surface hover:border-primary">
              <Upload className="h-3.5 w-3.5 text-primary" />
              Choose Image File Instead
              <input
                type="file"
                accept="image/*"
                className="hidden"
                onChange={(e) => onFallbackFile(e.target.files?.[0])}
              />
            </label>
          </div>
        ) : (
          <>
            <div className="overflow-hidden rounded-sm border border-outline-variant bg-black">
              <video
                ref={liveVideoRef}
                autoPlay
                playsInline
                muted
                className="max-h-72 w-full object-contain"
              />
            </div>
            <p className="mt-2 font-mono text-xs text-on-surface-variant">
              Applies Center 60×160 pedestrian crop automatically (adjustable after capture).
            </p>
            <div className="mt-3 flex flex-wrap items-center justify-between gap-2">
              <button
                type="button"
                onClick={onToggleFacing}
                className="inline-flex cursor-pointer items-center gap-1.5 rounded-sm border border-outline-variant bg-surface-low px-3 py-2 text-xs font-medium text-on-surface hover:border-primary"
              >
                <RefreshCw className="h-3.5 w-3.5 text-secondary" />
                Switch Camera
              </button>
              <button
                type="button"
                onClick={onCapture}
                className="inline-flex cursor-pointer items-center gap-1.5 rounded-sm border border-primary bg-primary px-4 py-2 text-xs font-semibold text-on-primary hover:bg-primary-container"
              >
                <Camera className="h-3.5 w-3.5" />
                Capture Photo
              </button>
            </div>
          </>
        )}
      </div>
    </div>
  );
}
