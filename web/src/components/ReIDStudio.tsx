"use client";

import React, { useEffect, useState } from "react";
import {
  Camera,
  CheckCircle2,
  Cpu,
  Download,
  ImagePlus,
  Loader2,
  RefreshCw,
  ShieldCheck,
  Sparkles,
  Upload,
  XCircle,
} from "lucide-react";
import {
  createSyntheticTestPair,
  getReIDSession,
  preprocessImageSource,
  ReIDPrediction,
  runPairInference,
} from "@/lib/reidInference";

interface BeforeInstallPromptEvent extends Event {
  prompt: () => Promise<void>;
  userChoice: Promise<{ outcome: "accepted" | "dismissed" }>;
}

interface ViewSlot {
  rawUrl: string | null;
  preview60x160: string | null;
  tensorData: Float32Array | null;
  label: string;
}

const emptySlot = (label: string): ViewSlot => ({
  rawUrl: null,
  preview60x160: null,
  tensorData: null,
  label,
});

export default function ReIDStudio() {
  const [slotA, setSlotA] = useState<ViewSlot>(() => emptySlot("Camera View A"));
  const [slotB, setSlotB] = useState<ViewSlot>(() => emptySlot("Camera View B"));
  const [modelState, setModelState] = useState<"idle" | "loading" | "ready" | "error">("idle");
  const [running, setRunning] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [result, setResult] = useState<ReIDPrediction | null>(null);
  const [installPrompt, setInstallPrompt] = useState<BeforeInstallPromptEvent | null>(null);
  const [isInstalled, setIsInstalled] = useState(false);

  // Register Service Worker for offline PWA + capture Android/Chrome install prompt
  useEffect(() => {
    if ("serviceWorker" in navigator) {
      navigator.serviceWorker.register("/sw.js").catch(() => {});
    }

    const onBeforeInstall = (e: Event) => {
      e.preventDefault();
      setInstallPrompt(e as BeforeInstallPromptEvent);
    };
    const onAppInstalled = () => {
      setIsInstalled(true);
      setInstallPrompt(null);
    };

    window.addEventListener("beforeinstallprompt", onBeforeInstall);
    window.addEventListener("appinstalled", onAppInstalled);

    // Warm up ONNX session in background so first prediction feels instant
    setModelState("loading");
    getReIDSession()
      .then(() => setModelState("ready"))
      .catch((err) => {
        setModelState("error");
        setErrorMsg(err instanceof Error ? err.message : "Failed to load ONNX model");
      });

    return () => {
      window.removeEventListener("beforeinstallprompt", onBeforeInstall);
      window.removeEventListener("appinstalled", onAppInstalled);
    };
  }, []);

  const handleFile = async (file: File | undefined, side: "A" | "B") => {
    if (!file) return;
    setErrorMsg(null);
    setResult(null);
    const url = URL.createObjectURL(file);
    try {
      const pre = await preprocessImageSource(url);
      const next: ViewSlot = {
        rawUrl: url,
        preview60x160: pre.previewDataUrl,
        tensorData: pre.tensorData,
        label: side === "A" ? "Camera View A" : "Camera View B",
      };
      if (side === "A") setSlotA(next);
      else setSlotB(next);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Could not process selected image");
    }
  };

  const loadSample = async (kind: "same" | "different") => {
    setErrorMsg(null);
    setResult(null);
    const pair = createSyntheticTestPair(kind);
    const [preA, preB] = await Promise.all([
      preprocessImageSource(pair.viewA),
      preprocessImageSource(pair.viewB),
    ]);
    setSlotA({
      rawUrl: pair.viewA,
      preview60x160: preA.previewDataUrl,
      tensorData: preA.tensorData,
      label: "Camera View A",
    });
    setSlotB({
      rawUrl: pair.viewB,
      preview60x160: preB.previewDataUrl,
      tensorData: preB.tensorData,
      label: "Camera View B",
    });
  };

  const comparePair = async () => {
    if (!slotA.tensorData || !slotB.tensorData) return;
    setRunning(true);
    setErrorMsg(null);
    try {
      const pred = await runPairInference(slotA.tensorData, slotB.tensorData);
      setModelState("ready");
      setResult(pred);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Inference failed");
    } finally {
      setRunning(false);
    }
  };

  const resetAll = () => {
    setSlotA(emptySlot("Camera View A"));
    setSlotB(emptySlot("Camera View B"));
    setResult(null);
    setErrorMsg(null);
  };

  const triggerInstall = async () => {
    if (!installPrompt) return;
    await installPrompt.prompt();
    const choice = await installPrompt.userChoice;
    if (choice.outcome === "accepted") {
      setInstallPrompt(null);
      setIsInstalled(true);
    }
  };

  const renderSlotCard = (slot: ViewSlot, side: "A" | "B") => (
    <div className="rounded-2xl border border-slate-800 bg-slate-900/70 p-4 shadow-lg">
      <div className="mb-3 flex items-center justify-between">
        <span className="text-sm font-semibold text-slate-200">{slot.label}</span>
        <span className="rounded-full bg-slate-800 px-2.5 py-0.5 text-xs text-slate-400">
          60 × 160 RGB
        </span>
      </div>

      <div className="relative flex h-56 items-center justify-center overflow-hidden rounded-xl border border-dashed border-slate-700 bg-slate-950/70">
        {slot.rawUrl ? (
          <div className="flex h-full w-full items-center justify-center gap-4 p-3">
            <img
              src={slot.rawUrl}
              alt={slot.label}
              className="h-full max-w-[55%] rounded-lg object-contain"
            />
            {slot.preview60x160 && (
              <div className="flex flex-col items-center gap-1.5">
                <img
                  src={slot.preview60x160}
                  alt="Model 60x160 input"
                  className="h-32 w-12 rounded border border-sky-500/40 object-fill"
                />
                <span className="text-[10px] text-sky-400">Net input</span>
              </div>
            )}
          </div>
        ) : (
          <div className="flex flex-col items-center gap-2 px-4 text-center text-slate-400">
            <ImagePlus className="h-8 w-8 text-slate-500" />
            <p className="text-xs">Upload a full-body person photo or take one with your phone camera</p>
          </div>
        )}
      </div>

      <div className="mt-3 grid grid-cols-2 gap-2">
        <label className="flex cursor-pointer items-center justify-center gap-1.5 rounded-xl bg-slate-800 px-3 py-2.5 text-xs font-medium text-slate-200 transition hover:bg-slate-700">
          <Upload className="h-3.5 w-3.5" />
          Gallery
          <input
            type="file"
            accept="image/*"
            className="hidden"
            onChange={(e) => handleFile(e.target.files?.[0], side)}
          />
        </label>
        <label className="flex cursor-pointer items-center justify-center gap-1.5 rounded-xl bg-sky-600/20 px-3 py-2.5 text-xs font-medium text-sky-300 ring-1 ring-sky-500/30 transition hover:bg-sky-600/30">
          <Camera className="h-3.5 w-3.5" />
          Camera
          <input
            type="file"
            accept="image/*"
            capture="environment"
            className="hidden"
            onChange={(e) => handleFile(e.target.files?.[0], side)}
          />
        </label>
      </div>
    </div>
  );

  return (
    <main className="mx-auto max-w-4xl px-4 py-6 sm:py-10">
      {/* Header */}
      <header className="mb-6 flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
        <div>
          <div className="inline-flex items-center gap-2 rounded-full bg-sky-500/10 px-3 py-1 text-xs font-medium text-sky-300 ring-1 ring-sky-500/25">
            <Cpu className="h-3.5 w-3.5" />
            Ahmed et al. (CVPR 2015) · 2.31M Params · On-Device ONNX
          </div>
          <h1 className="mt-2 text-2xl font-bold tracking-tight text-white sm:text-3xl">
            Person Re-Identification
          </h1>
          <p className="mt-1 text-sm text-slate-400">
            Compare two pedestrian views directly on your phone or browser — 100% offline-capable, zero server cost.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          {installPrompt && !isInstalled && (
            <button
              onClick={triggerInstall}
              className="inline-flex items-center gap-1.5 rounded-xl bg-emerald-500 px-3.5 py-2 text-xs font-semibold text-slate-950 shadow transition hover:bg-emerald-400"
            >
              <Download className="h-3.5 w-3.5" />
              Install Free Mobile App
            </button>
          )}
          <span
            className={`inline-flex items-center gap-1.5 rounded-xl px-3 py-2 text-xs font-medium ${
              modelState === "ready"
                ? "bg-emerald-500/10 text-emerald-300 ring-1 ring-emerald-500/25"
                : modelState === "loading"
                ? "bg-amber-500/10 text-amber-300 ring-1 ring-amber-500/25"
                : modelState === "error"
                ? "bg-rose-500/10 text-rose-300 ring-1 ring-rose-500/25"
                : "bg-slate-800 text-slate-300"
            }`}
          >
            {modelState === "loading" && <Loader2 className="h-3.5 w-3.5 animate-spin" />}
            {modelState === "ready" && <ShieldCheck className="h-3.5 w-3.5" />}
            {modelState === "ready"
              ? "ONNX Model Ready"
              : modelState === "loading"
              ? "Loading Model (~8.9 MB)..."
              : modelState === "error"
              ? "Model Load Error"
              : "Idle"}
          </span>
        </div>
      </header>

      {/* Quick Synthetic Demo Buttons */}
      <section className="mb-5 flex flex-wrap items-center gap-2 rounded-2xl border border-slate-800 bg-slate-900/50 p-3">
        <span className="mr-1 flex items-center gap-1.5 text-xs font-medium text-slate-300">
          <Sparkles className="h-3.5 w-3.5 text-sky-400" />
          Quick Demo:
        </span>
        <button
          onClick={() => loadSample("same")}
          className="rounded-lg bg-slate-800 px-3 py-1.5 text-xs font-medium text-slate-200 transition hover:bg-slate-700"
        >
          Load Matching Pair
        </button>
        <button
          onClick={() => loadSample("different")}
          className="rounded-lg bg-slate-800 px-3 py-1.5 text-xs font-medium text-slate-200 transition hover:bg-slate-700"
        >
          Load Different Pair
        </button>
        <button
          onClick={resetAll}
          className="ml-auto inline-flex items-center gap-1 rounded-lg px-2.5 py-1.5 text-xs text-slate-400 transition hover:bg-slate-800 hover:text-slate-200"
        >
          <RefreshCw className="h-3.5 w-3.5" />
          Reset
        </button>
      </section>

      {/* Image Inputs */}
      <section className="grid gap-4 sm:grid-cols-2">
        {renderSlotCard(slotA, "A")}
        {renderSlotCard(slotB, "B")}
      </section>

      {/* Action Button */}
      <div className="mt-5 flex justify-center">
        <button
          onClick={comparePair}
          disabled={!slotA.tensorData || !slotB.tensorData || running || modelState === "error"}
          className="inline-flex w-full items-center justify-center gap-2 rounded-2xl bg-sky-500 px-6 py-3.5 text-sm font-semibold text-slate-950 shadow-lg shadow-sky-500/20 transition hover:bg-sky-400 disabled:cursor-not-allowed disabled:opacity-45 sm:w-auto sm:min-w-[260px]"
        >
          {running ? (
            <>
              <Loader2 className="h-4 w-4 animate-spin" />
              Running Neural Network...
            </>
          ) : (
            "Compare Both Images"
          )}
        </button>
      </div>

      {/* Error */}
      {errorMsg && (
        <div className="mt-4 rounded-xl border border-rose-500/30 bg-rose-500/10 p-3 text-sm text-rose-300">
          {errorMsg}
        </div>
      )}

      {/* Prediction Result */}
      {result && (
        <section
          className={`mt-6 rounded-2xl border p-5 shadow-xl ${
            result.isSamePerson
              ? "border-emerald-500/40 bg-emerald-950/30"
              : "border-rose-500/40 bg-rose-950/30"
          }`}
        >
          <div className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
            <div className="flex items-center gap-3">
              {result.isSamePerson ? (
                <CheckCircle2 className="h-8 w-8 text-emerald-400" />
              ) : (
                <XCircle className="h-8 w-8 text-rose-400" />
              )}
              <div>
                <h2 className="text-lg font-bold text-white">
                  {result.isSamePerson ? "Same Person Detected" : "Different People"}
                </h2>
                <p className="text-xs text-slate-300">
                  On-device inference completed in {result.inferenceMs.toFixed(1)} ms
                </p>
              </div>
            </div>
            <div className="text-left sm:text-right">
              <div className="text-2xl font-extrabold text-white">
                {(result.probSame * 100).toFixed(1)}%
              </div>
              <div className="text-xs text-slate-400">Same-Person Probability</div>
            </div>
          </div>

          <div className="mt-4">
            <div className="mb-1 flex justify-between text-xs text-slate-300">
              <span>Different ({(result.probDifferent * 100).toFixed(1)}%)</span>
              <span>Same ({(result.probSame * 100).toFixed(1)}%)</span>
            </div>
            <div className="h-3 w-full overflow-hidden rounded-full bg-slate-800">
              <div
                className={`h-full transition-all duration-500 ${
                  result.isSamePerson ? "bg-emerald-400" : "bg-rose-400"
                }`}
                style={{ width: `${Math.min(100, Math.max(0, result.probSame * 100))}%` }}
              />
            </div>
          </div>
        </section>
      )}

      {/* Privacy & Mobile Install Info */}
      <footer className="mt-8 rounded-2xl border border-slate-800/80 bg-slate-900/40 p-4 text-xs leading-relaxed text-slate-400">
        <p className="font-semibold text-slate-200">How to save as a Free Mobile App:</p>
        <ul className="mt-1.5 list-disc space-y-1 pl-4">
          <li>
            <strong>Android (Chrome):</strong> Tap the browser menu (⋮) → <em>Add to Home screen</em> / <em>Install app</em>.
          </li>
          <li>
            <strong>iPhone (Safari):</strong> Tap the Share button → <em>Add to Home Screen</em>.
          </li>
          <li>
            <strong>100% Private &amp; Free:</strong> Photos never leave your device — all 2,308,147 neural network weights run locally in WebAssembly.
          </li>
        </ul>
      </footer>
    </main>
  );
}
