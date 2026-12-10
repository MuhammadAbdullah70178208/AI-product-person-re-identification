"use client";

import React from "react";
import { Camera, Film, ImagePlus, Upload } from "lucide-react";
import type { MediaSlot } from "@/data/reidArchitecture";
import { formatSec, type CropPreset } from "@/lib/reidInference";

interface ImagePairUploaderProps {
  slot: MediaSlot;
  tensorTag: string;
  videoRef: React.RefObject<HTMLVideoElement | null>;
  onSelectFile: (file: File | undefined) => void;
  onOpenCamera: () => void;
  onChangeCrop: (preset: CropPreset) => void;
  onGrabVideoFrame: () => void;
}

const CROP_OPTIONS: CropPreset[] = ["full", "center", "left", "right"];

export default function ImagePairUploader({
  slot,
  tensorTag,
  videoRef,
  onSelectFile,
  onOpenCamera,
  onChangeCrop,
  onGrabVideoFrame,
}: ImagePairUploaderProps) {
  return (
    <div className="flex flex-col gap-2.5 rounded-md border border-outline-variant bg-surface-low p-3.5">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <span className="text-xs font-semibold text-on-surface">{slot.label}</span>
        <div
          role="group"
          aria-label={`Crop preset for ${slot.label}`}
          className="inline-flex items-center gap-0.5 rounded border border-outline-variant bg-surface-container p-0.5"
        >
          {CROP_OPTIONS.map((preset) => (
            <button
              key={preset}
              type="button"
              onClick={() => onChangeCrop(preset)}
              className={`rounded px-2 py-0.5 text-[11px] font-medium capitalize transition-colors duration-150 ${
                slot.crop === preset
                  ? "bg-surface-lowest text-primary"
                  : "text-on-surface-variant hover:text-on-surface"
              }`}
            >
              {preset}
            </button>
          ))}
        </div>
      </div>

      <div className="relative flex h-48 items-center justify-center overflow-hidden rounded border border-outline-variant bg-surface-lowest">
        {slot.kind === "image" && slot.mediaUrl ? (
          <div className="flex h-full w-full items-center justify-center gap-3 p-2.5">
            <img
              src={slot.mediaUrl}
              alt={slot.label}
              className="h-full max-w-[60%] rounded object-contain"
            />
            {slot.preview60x160 && (
              <div className="flex flex-col items-center gap-1">
                <img
                  src={slot.preview60x160}
                  alt="60×160 normalized input"
                  className="h-28 w-11 rounded-sm border border-primary/40 object-fill"
                />
                <span className="font-mono text-[10px] font-medium text-primary">60×160</span>
              </div>
            )}
          </div>
        ) : slot.kind === "video" && slot.mediaUrl ? (
          <div className="flex h-full w-full items-center justify-center gap-2.5 p-2">
            <video
              ref={videoRef}
              src={slot.mediaUrl}
              controls
              playsInline
              muted
              onLoadedData={onGrabVideoFrame}
              className="h-full max-w-[66%] rounded bg-black object-contain"
            />
            <div className="flex flex-col items-center gap-1.5">
              {slot.preview60x160 ? (
                <img
                  src={slot.preview60x160}
                  alt="Captured video frame"
                  className="h-24 w-10 rounded-sm border border-primary/50 object-fill"
                />
              ) : (
                <div className="flex h-24 w-10 items-center justify-center rounded-sm border border-outline-variant text-[9px] text-outline">
                  Empty
                </div>
              )}
              <button
                type="button"
                onClick={onGrabVideoFrame}
                className="rounded bg-primary px-2 py-1 text-[10px] font-medium text-on-primary transition-colors hover:bg-primary-container"
              >
                Grab Frame
              </button>
              {slot.capturedTimeSec !== null && (
                <span className="font-mono text-[10px] text-on-surface-variant tabular-nums">
                  {formatSec(slot.capturedTimeSec)}
                </span>
              )}
            </div>
          </div>
        ) : (
          <div className="flex flex-col items-center gap-1.5 px-4 text-center text-on-surface-variant">
            <ImagePlus className="h-7 w-7 text-outline" aria-hidden="true" />
            <p className="text-xs leading-snug">
              Upload a <strong>Photo</strong>, capture via <strong>Camera</strong>, or grab a frame from <strong>Video</strong>.
            </p>
          </div>
        )}
      </div>

      <div className="flex items-center justify-between font-mono text-[11px] font-medium text-on-surface-variant tabular-nums">
        <span>{tensorTag}</span>
        <span>60×160×3 RGB</span>
      </div>

      <div className="grid grid-cols-3 gap-1.5">
        <label className="flex cursor-pointer items-center justify-center gap-1 rounded border border-outline-variant bg-surface-lowest px-2 py-1.5 text-xs font-medium text-on-surface transition-colors hover:bg-surface-container">
          <Upload className="h-3.5 w-3.5 text-secondary" />
          Photo
          <input
            type="file"
            accept="image/*"
            className="hidden"
            onChange={(e) => onSelectFile(e.target.files?.[0])}
          />
        </label>
        <button
          type="button"
          onClick={onOpenCamera}
          className="flex cursor-pointer items-center justify-center gap-1 rounded border border-outline-variant bg-surface-lowest px-2 py-1.5 text-xs font-medium text-on-surface transition-colors hover:bg-surface-container"
        >
          <Camera className="h-3.5 w-3.5 text-primary" />
          Camera
        </button>
        <label className="flex cursor-pointer items-center justify-center gap-1 rounded border border-outline-variant bg-surface-lowest px-2 py-1.5 text-xs font-medium text-on-surface transition-colors hover:bg-surface-container">
          <Film className="h-3.5 w-3.5 text-tertiary" />
          Video
          <input
            type="file"
            accept="video/*"
            className="hidden"
            onChange={(e) => onSelectFile(e.target.files?.[0])}
          />
        </label>
      </div>
    </div>
  );
}
