"use client";

import { ArrowLeftRight, Download, Loader2 } from "lucide-react";
import type { EvalDataset } from "@/data/reidArchitecture";

interface TopUtilityBarProps {
  dataset: EvalDataset;
  onSelectDataset: (ds: EvalDataset) => void;
  modelState: "idle" | "loading" | "ready" | "error";
  onRetryModel: () => void;
  onSwapViews: () => void;
  canSwap: boolean;
  showInstall: boolean;
  onInstallApp: () => void;
}

const DATASETS: EvalDataset[] = ["CUHK03", "CUHK01", "VIPeR"];

export default function TopUtilityBar({
  dataset,
  onSelectDataset,
  modelState,
  onRetryModel,
  onSwapViews,
  canSwap,
  showInstall,
  onInstallApp,
}: TopUtilityBarProps) {
  return (
    <header className="sticky top-0 z-20 border-b border-outline-variant bg-surface-lowest">
      <div className="mx-auto flex max-w-[1440px] flex-wrap items-center justify-between gap-4 px-4 py-3.5 sm:px-6">
        <div className="flex items-center gap-3">
          <img
            src="/icons/brand-logo.png"
            alt="Abdullah Re-ID Workbench logo"
            className="h-10 w-10 shrink-0 rounded border border-outline-variant bg-surface object-cover"
          />
          <div className="flex flex-col">
            <div className="flex items-center gap-2">
              <h1 className="font-headline text-[20px] font-semibold leading-tight text-on-surface sm:text-[22px]">
                Abdullah Re-ID Workbench
              </h1>
              <span
                role="status"
                className="inline-flex items-center rounded-sm bg-surface-container px-2 py-0.5 font-mono text-[11px] font-medium text-on-surface-variant tabular-nums"
              >
                CVPR 2015
              </span>
            </div>
            <p className="text-xs text-on-surface-variant">
              Cross-Input Neighborhood Differences · On-Device 2.35 MB INT8 ONNX
            </p>
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-2.5">
          <div
            role="group"
            aria-label="Evaluation dataset"
            className="inline-flex items-center gap-1 rounded border border-outline-variant bg-surface-container p-1"
          >
            {DATASETS.map((ds) => {
              const active = dataset === ds;
              return (
                <button
                  key={ds}
                  type="button"
                  onClick={() => onSelectDataset(ds)}
                  className={`rounded px-2.5 py-1 text-xs font-medium transition-colors duration-150 ${
                    active
                      ? "bg-surface-lowest text-primary"
                      : "text-on-surface-variant hover:text-on-surface"
                  }`}
                >
                  {ds}
                </button>
              );
            })}
          </div>

          <div className="hidden items-center gap-2 rounded border border-outline-variant bg-surface-low px-3 py-1.5 sm:flex">
            {modelState === "loading" ? (
              <Loader2 className="h-3 w-3 animate-spin text-tertiary" />
            ) : (
              <span
                aria-label="Model readiness"
                className={`inline-block h-2.5 w-2.5 rounded-full ${
                  modelState === "ready"
                    ? "bg-primary"
                    : modelState === "error"
                    ? "bg-error"
                    : "bg-outline"
                }`}
              />
            )}
            <span className="font-mono text-[11px] font-medium text-on-surface-variant tabular-nums">
              {modelState === "ready"
                ? "2,308,147 params · Ready"
                : modelState === "loading"
                ? "Loading 2.35 MB..."
                : modelState === "error"
                ? "Model Error"
                : "Initializing..."}
            </span>
            {modelState === "error" && (
              <button
                type="button"
                onClick={onRetryModel}
                className="ml-1 rounded bg-error-container px-2 py-0.5 text-[11px] font-medium text-on-error-container"
              >
                Retry
              </button>
            )}
          </div>

          {showInstall && (
            <button
              type="button"
              onClick={onInstallApp}
              className="inline-flex items-center gap-1.5 rounded bg-primary px-3 py-2 text-xs font-medium text-on-primary transition-colors duration-150 hover:bg-primary-container"
            >
              <Download className="h-3.5 w-3.5" />
              Install App
            </button>
          )}

          {canSwap && (
            <button
              type="button"
              onClick={onSwapViews}
              className="inline-flex items-center justify-center gap-1.5 rounded border border-outline-variant bg-surface-lowest px-3 py-2 text-xs font-medium text-on-surface transition-colors duration-150 hover:bg-surface-low"
            >
              <ArrowLeftRight className="h-3.5 w-3.5 text-secondary" aria-hidden="true" />
              Swap Views
            </button>
          )}
        </div>
      </div>
    </header>
  );
}
