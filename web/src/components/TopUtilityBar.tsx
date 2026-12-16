"use client";

import { Download, Loader2, Play } from "lucide-react";

interface TopUtilityBarProps {
  modelState: "idle" | "loading" | "ready" | "error";
  onRetryModel: () => void;
  onRunQuery: () => void;
  running: boolean;
  canRunQuery: boolean;
  showInstall: boolean;
  onInstallApp: () => void;
}

export default function TopUtilityBar({
  modelState,
  onRetryModel,
  onRunQuery,
  running,
  canRunQuery,
  showInstall,
  onInstallApp,
}: TopUtilityBarProps) {
  return (
    <header className="border-b border-outline-variant bg-surface-lowest">
      <div className="mx-auto flex max-w-7xl flex-wrap items-center justify-between gap-4 px-4 py-4 sm:px-6">
        <div className="flex items-center gap-4">
          <img
            src="/icons/brand-logo.png"
            alt="Abdullah Re-ID Lab logo"
            className="h-9 w-9 shrink-0 rounded border border-outline-variant bg-surface-lowest object-cover"
          />
          <div className="flex flex-col">
            <div className="flex flex-wrap items-center gap-2">
              <h1 className="font-display text-[26px] font-bold leading-none tracking-tight text-on-surface lg:text-[32px]">
                Abdullah Re-ID Lab
              </h1>
              <span className="font-mono text-xs text-on-surface-variant">
                MobileNetV3-Part5 + EdgeFace · ONNX
              </span>
            </div>
            <p className="mt-0.5 text-xs text-on-surface-variant">
              Cross-Camera Person Re-Identification Query &amp; Video Architecture Console
            </p>
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-3">
          <div className="rounded border border-outline-variant bg-surface-low px-3 py-1.5 font-mono text-xs font-semibold text-primary">
            CUHK03 · Unseen Test Split
          </div>

          <div className="flex items-center gap-1.5 rounded border border-outline-variant bg-surface-low px-2.5 py-1.5 font-mono text-xs text-on-surface-variant">
            {modelState === "loading" ? (
              <Loader2 className="h-3.5 w-3.5 animate-spin text-primary" />
            ) : (
              <span
                className={`inline-block h-2 w-2 rounded-full ${
                  modelState === "ready"
                    ? "bg-success"
                    : modelState === "error"
                    ? "bg-error"
                    : "bg-outline"
                }`}
              />
            )}
            <span>
              {modelState === "ready"
                ? "ONNX Ready"
                : modelState === "loading"
                ? "Loading..."
                : modelState === "error"
                ? "Model Error"
                : "Init"}
            </span>
            {modelState === "error" && (
              <button
                type="button"
                onClick={onRetryModel}
                className="ml-1 rounded-sm bg-error-container px-1.5 py-0.5 text-[11px] font-medium text-on-error-container"
              >
                Retry
              </button>
            )}
          </div>

          {showInstall && (
            <button
              type="button"
              onClick={onInstallApp}
              className="inline-flex cursor-pointer items-center gap-1.5 rounded border border-outline-variant bg-surface-lowest px-3 py-2 text-xs font-semibold text-on-surface transition-colors duration-100 hover:border-primary"
            >
              <Download className="h-3.5 w-3.5 text-primary" />
              Install App
            </button>
          )}

          <button
            type="button"
            onClick={onRunQuery}
            disabled={!canRunQuery || running}
            className="inline-flex cursor-pointer items-center justify-center gap-2 rounded border border-primary bg-primary px-4 py-2 text-sm font-semibold text-on-primary transition-colors duration-100 hover:bg-primary-container disabled:cursor-not-allowed disabled:opacity-45"
          >
            {running ? (
              <Loader2 className="h-4 w-4 animate-spin" />
            ) : (
              <Play className="h-4 w-4" aria-hidden="true" />
            )}
            <span>{running ? "Running..." : "Run Query"}</span>
          </button>
        </div>
      </div>
    </header>
  );
}
