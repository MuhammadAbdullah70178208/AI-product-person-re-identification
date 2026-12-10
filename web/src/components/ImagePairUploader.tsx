"use client";

import React from "react";
import { Camera, Film, ImagePlus, Upload } from "lucide-react";
import type { MediaSlot } from "@/data/reidArchitecture";
import { formatSec, type CropPreset } from "@/lib/reidInference";

interface ImagePairUploaderProps {
  slot: MediaSlot;
  headerTag: string;
  footerTag: string;
  highlighted?: boolean;
  videoRef: React.RefObject<HTMLVideoElement | null>;
  onSelectFile: (file: File | undefined) => void;
  onOpenCamera: () => void;
  onChangeCrop: (preset: CropPreset) => void;
  onGrabVideoFrame: () => void;
}

const CROP_OPTIONS: CropPreset[] = ["full", "center", "left", "right"];

export default function ImagePairUploader({
  slot,
  headerTag,
  footerTag,
  highlighted = false,
  videoRef,
  onSelectFile,
  onOpenCamera,
  onChangeCrop,
  onGrabVideoFrame,
}: ImagePairUploaderProps) {
  return (
    <div
      className={`flex flex-col gap-2 rounded bg-surface-low p-3 ${
        highlighted ? "border-2 border-primary" : "border border-outline-variant"
      }`}
    >
      <div className="flex items-center justify-between gap-2 font-mono text-xs">
        <span className={`font-semibold ${highlighted ? "text-primary" : "text-on-surface"}`}>
          {headerTag}
        </span>
        <span className="truncate text-on-surface-variant">{slot.label}</span>
      </div>

      <div className="relative flex aspect-[2/3] w-full items-center justify-center overflow-hidden rounded-sm border border-outline-variant bg-surface-container">
        {slot.kind === "image" && slot.mediaUrl ? (
          <div className="relative h-full w-full">
            <img
              src={slot.mediaUrl}
              alt={slot.label}
              className="h-full w-full object-cover object-top"
            />
            {slot.preview60x160 && (
              <img
                src={slot.preview60x160}
                alt="60×160 normalized input"
                title="Actual 60×160 ONNX input tensor"
                className="absolute bottom-1.5 right-1.5 h-16 w-6 rounded-sm border border-primary bg-surface-lowest object-fill"
              />
            )}
          </div>
        ) : slot.kind === "video" && slot.mediaUrl ? (
          <div className="flex h-full w-full flex-col gap-1.5 p-1.5">
            <video
              ref={videoRef}
              src={slot.mediaUrl}
              controls
              playsInline
              muted
              onLoadedData={onGrabVideoFrame}
              className="h-0 flex-1 rounded-sm bg-black object-contain"
            />
            <div className="flex items-center justify-between gap-1.5">
              {slot.preview60x160 && (
                <img
                  src={slot.preview60x160}
                  alt="Captured frame"
                  className="h-10 w-4 rounded-sm border border-primary object-fill"
                />
              )}
              <button
                type="button"
                onClick={onGrabVideoFrame}
                className="flex-1 rounded-sm bg-primary px-2 py-1 font-mono text-[11px] font-medium text-on-primary hover:bg-primary-container"
              >
                Grab Frame {slot.capturedTimeSec !== null ? `@ ${formatSec(slot.capturedTimeSec)}` : ""}
              </button>
            </div>
          </div>
        ) : (
          <div className="flex flex-col items-center gap-1.5 px-3 text-center text-on-surface-variant">
            <ImagePlus className="h-7 w-7 text-outline" aria-hidden="true" />
            <p className="text-xs leading-snug">
              Photo, Live Camera, or Video frame
            </p>
          </div>
        )}
      </div>

      <div className="flex items-center justify-between gap-1 font-mono text-[11px] text-on-surface-variant">
        <span>60×160 px</span>
        <span>{footerTag}</span>
      </div>

      <div
        role="group"
        aria-label={`Crop preset for ${headerTag}`}
        className="grid grid-cols-4 gap-1 rounded-sm border border-outline-variant bg-surface-lowest p-0.5"
      >
        {CROP_OPTIONS.map((preset) => (
          <button
            key={preset}
            type="button"
            onClick={() => onChangeCrop(preset)}
            className={`cursor-pointer rounded-sm py-0.5 font-mono text-[10px] font-medium uppercase transition-colors duration-100 ${
              slot.crop === preset
                ? "bg-primary text-on-primary"
                : "text-on-surface-variant hover:text-on-surface"
            }`}
          >
            {preset}
          </button>
        ))}
      </div>

      <div className="grid grid-cols-3 gap-1">
        <label className="flex cursor-pointer items-center justify-center gap-1 rounded-sm border border-outline-variant bg-surface-lowest py-1.5 text-[11px] font-medium text-on-surface transition-colors duration-100 hover:border-primary">
          <Upload className="h-3 w-3 text-primary" />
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
          className="flex cursor-pointer items-center justify-center gap-1 rounded-sm border border-outline-variant bg-surface-lowest py-1.5 text-[11px] font-medium text-on-surface transition-colors duration-100 hover:border-primary"
        >
          <Camera className="h-3 w-3 text-secondary" />
          Cam
        </button>
        <label className="flex cursor-pointer items-center justify-center gap-1 rounded-sm border border-outline-variant bg-surface-lowest py-1.5 text-[11px] font-medium text-on-surface transition-colors duration-100 hover:border-primary">
          <Film className="h-3 w-3 text-primary" />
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
