"use client";

import React, { useEffect, useRef, useState } from "react";
import {
  Camera,
  CheckCircle2,
  Cpu,
  Download,
  Film,
  ImagePlus,
  Loader2,
  Play,
  RefreshCw,
  ScanSearch,
  ShieldCheck,
  Sparkles,
  Square,
  Upload,
  XCircle,
} from "lucide-react";
import {
  CROP_PRESETS,
  CropPreset,
  createSyntheticDemoVideo,
  createSyntheticTestPair,
  extractPreprocessedTensor,
  getReIDSession,
  preprocessImageSource,
  ReIDPrediction,
  runPairInference,
  scanVideoForPerson,
  VideoScanMatch,
} from "@/lib/reidInference";

interface BeforeInstallPromptEvent extends Event {
  prompt: () => Promise<void>;
  userChoice: Promise<{ outcome: "accepted" | "dismissed" }>;
}

interface MediaSlot {
  kind: "empty" | "image" | "video";
  mediaUrl: string | null;
  crop: CropPreset;
  preview60x160: string | null;
  tensorData: Float32Array | null;
  capturedTimeSec: number | null;
  label: string;
}

const emptySlot = (label: string): MediaSlot => ({
  kind: "empty",
  mediaUrl: null,
  crop: "full",
  preview60x160: null,
  tensorData: null,
  capturedTimeSec: null,
  label,
});

function formatSec(sec: number): string {
  const mins = Math.floor(sec / 60);
  const rem = (sec % 60).toFixed(1).padStart(4, "0");
  return `${String(mins).padStart(2, "0")}:${rem}`;
}

export default function ReIDStudio() {
  const [tab, setTab] = useState<"compare" | "videoSearch">("compare");

  // Compare mode state
  const [slotA, setSlotA] = useState<MediaSlot>(() => emptySlot("View A (Camera 1)"));
  const [slotB, setSlotB] = useState<MediaSlot>(() => emptySlot("View B (Camera 2)"));
  const videoRefA = useRef<HTMLVideoElement | null>(null);
  const videoRefB = useRef<HTMLVideoElement | null>(null);

  // Video Search mode state
  const [targetSlot, setTargetSlot] = useState<MediaSlot>(() => emptySlot("Target Person"));
  const [searchVideoUrl, setSearchVideoUrl] = useState<string | null>(null);
  const [stepSec, setStepSec] = useState<number>(0.5);
  const [smartMultiCrop, setSmartMultiCrop] = useState<boolean>(true);
  const [scanning, setScanning] = useState<boolean>(false);
  const [scanProgress, setScanProgress] = useState<{ done: number; total: number } | null>(null);
  const [videoDuration, setVideoDuration] = useState<number>(0);
  const [timeline, setTimeline] = useState<VideoScanMatch[]>([]);
  const [demoLoading, setDemoLoading] = useState<boolean>(false);
  const searchVideoRef = useRef<HTMLVideoElement | null>(null);
  const scanAbortRef = useRef<AbortController | null>(null);

  // Shared ONNX model & UI state
  const [modelState, setModelState] = useState<"idle" | "loading" | "ready" | "error">("idle");
  const [running, setRunning] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [result, setResult] = useState<ReIDPrediction | null>(null);
  const [installPrompt, setInstallPrompt] = useState<BeforeInstallPromptEvent | null>(null);
  const [isInstalled, setIsInstalled] = useState(false);

  const initModel = () => {
    setModelState("loading");
    setErrorMsg(null);
    getReIDSession()
      .then(() => setModelState("ready"))
      .catch((err) => {
        setModelState("error");
        setErrorMsg(err instanceof Error ? err.message : "Failed to load ONNX model");
      });
  };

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
    initModel();
    return () => {
      window.removeEventListener("beforeinstallprompt", onBeforeInstall);
      window.removeEventListener("appinstalled", onAppInstalled);
    };
  }, []);

  const updateSlotImage = async (
    url: string,
    crop: CropPreset,
    setter: React.Dispatch<React.SetStateAction<MediaSlot>>,
    label: string
  ) => {
    const pre = await preprocessImageSource(url, CROP_PRESETS[crop]);
    setter({
      kind: "image",
      mediaUrl: url,
      crop,
      preview60x160: pre.previewDataUrl,
      tensorData: pre.tensorData,
      capturedTimeSec: null,
      label,
    });
  };

  const handleMediaFile = async (
    file: File | undefined,
    which: "A" | "B" | "target"
  ) => {
    if (!file) return;
    setErrorMsg(null);
    if (which !== "target") setResult(null);

    const url = URL.createObjectURL(file);
    const isVideo = file.type.startsWith("video/");
    const setter = which === "A" ? setSlotA : which === "B" ? setSlotB : setTargetSlot;
    const label =
      which === "A" ? "View A (Camera 1)" : which === "B" ? "View B (Camera 2)" : "Target Person";

    if (isVideo) {
      setter({
        kind: "video",
        mediaUrl: url,
        crop: "center",
        preview60x160: null,
        tensorData: null,
        capturedTimeSec: null,
        label,
      });
      return;
    }

    try {
      await updateSlotImage(url, "full", setter, label);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Could not process selected media");
    }
  };

  const handleCropChange = async (
    crop: CropPreset,
    slot: MediaSlot,
    setter: React.Dispatch<React.SetStateAction<MediaSlot>>,
    videoEl: HTMLVideoElement | null
  ) => {
    setErrorMsg(null);
    if (slot.kind === "image" && slot.mediaUrl) {
      try {
        await updateSlotImage(slot.mediaUrl, crop, setter, slot.label);
      } catch (err) {
        setErrorMsg(err instanceof Error ? err.message : "Crop failed");
      }
    } else if (slot.kind === "video" && videoEl && videoEl.videoWidth > 0) {
      const pre = extractPreprocessedTensor(videoEl, CROP_PRESETS[crop]);
      setter((prev) => ({
        ...prev,
        crop,
        preview60x160: pre.previewDataUrl,
        tensorData: pre.tensorData,
        capturedTimeSec: Number(videoEl.currentTime.toFixed(1)),
      }));
    } else {
      setter((prev) => ({ ...prev, crop }));
    }
  };

  const captureVideoSlotFrame = (
    slot: MediaSlot,
    setter: React.Dispatch<React.SetStateAction<MediaSlot>>,
    videoEl: HTMLVideoElement | null
  ) => {
    if (!videoEl || !videoEl.videoWidth) {
      setErrorMsg("Wait for video to load before capturing a frame.");
      return;
    }
    setErrorMsg(null);
    setResult(null);
    try {
      const pre = extractPreprocessedTensor(videoEl, CROP_PRESETS[slot.crop]);
      setter((prev) => ({
        ...prev,
        preview60x160: pre.previewDataUrl,
        tensorData: pre.tensorData,
        capturedTimeSec: Number(videoEl.currentTime.toFixed(1)),
      }));
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Frame capture failed");
    }
  };

  const loadSampleCompare = async (kind: "same" | "different") => {
    setErrorMsg(null);
    setResult(null);
    const pair = createSyntheticTestPair(kind);
    await Promise.all([
      updateSlotImage(pair.viewA, "full", setSlotA, "View A (Camera 1)"),
      updateSlotImage(pair.viewB, "full", setSlotB, "View B (Camera 2)"),
    ]);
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

  const loadDemoVideo = async () => {
    setDemoLoading(true);
    setErrorMsg(null);
    setTimeline([]);
    try {
      const { targetImageUrl, videoUrl } = await createSyntheticDemoVideo();
      await updateSlotImage(targetImageUrl, "full", setTargetSlot, "Target Person");
      setSearchVideoUrl(videoUrl);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Could not generate demo video");
    } finally {
      setDemoLoading(false);
    }
  };

  const startVideoScan = async () => {
    if (!targetSlot.tensorData || !searchVideoUrl) return;
    setScanning(true);
    setErrorMsg(null);
    setTimeline([]);
    setScanProgress({ done: 0, total: 1 });

    const ctrl = new AbortController();
    scanAbortRef.current = ctrl;
    try {
      const out = await scanVideoForPerson({
        videoUrl: searchVideoUrl,
        targetTensor: targetSlot.tensorData,
        stepSec,
        smartMultiCrop,
        onProgress: (done, total) => setScanProgress({ done, total }),
        signal: ctrl.signal,
      });
      setModelState("ready");
      setVideoDuration(out.duration);
      setTimeline(out.timeline);
    } catch (err) {
      if (!ctrl.signal.aborted) {
        setErrorMsg(err instanceof Error ? err.message : "Video scan failed");
      }
    } finally {
      setScanning(false);
      scanAbortRef.current = null;
    }
  };

  const seekSearchVideo = (timeSec: number) => {
    if (!searchVideoRef.current) return;
    searchVideoRef.current.currentTime = timeSec;
    searchVideoRef.current.pause();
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

  const renderSlotCard = (
    slot: MediaSlot,
    which: "A" | "B" | "target",
    setter: React.Dispatch<React.SetStateAction<MediaSlot>>,
    videoRef: React.RefObject<HTMLVideoElement | null>
  ) => (
    <div className="flex flex-col rounded-2xl border border-slate-800 bg-slate-900/75 p-4 shadow-xl backdrop-blur">
      <div className="mb-3 flex items-center justify-between gap-2">
        <span className="text-sm font-semibold text-slate-100">{slot.label}</span>
        <div className="flex items-center gap-1 rounded-lg bg-slate-800/80 p-0.5">
          {(["full", "center", "left", "right"] as CropPreset[]).map((preset) => (
            <button
              key={preset}
              type="button"
              onClick={() => handleCropChange(preset, slot, setter, videoRef.current)}
              className={`rounded-md px-2 py-0.5 text-[10px] font-medium capitalize transition ${
                slot.crop === preset
                  ? "bg-sky-500 text-slate-950"
                  : "text-slate-400 hover:text-slate-200"
              }`}
            >
              {preset}
            </button>
          ))}
        </div>
      </div>

      <div className="relative flex h-56 items-center justify-center overflow-hidden rounded-xl border border-dashed border-slate-700/80 bg-slate-950/80">
        {slot.kind === "image" && slot.mediaUrl ? (
          <div className="flex h-full w-full items-center justify-center gap-4 p-3">
            <img
              src={slot.mediaUrl}
              alt={slot.label}
              className="h-full max-w-[60%] rounded-lg object-contain"
            />
            {slot.preview60x160 && (
              <div className="flex flex-col items-center gap-1">
                <img
                  src={slot.preview60x160}
                  alt="60x160 model crop"
                  className="h-32 w-12 rounded border border-sky-400/50 object-fill shadow"
                />
                <span className="text-[10px] font-medium text-sky-400">60×160</span>
              </div>
            )}
          </div>
        ) : slot.kind === "video" && slot.mediaUrl ? (
          <div className="flex h-full w-full items-center justify-center gap-3 p-2.5">
            <video
              ref={videoRef}
              src={slot.mediaUrl}
              controls
              playsInline
              muted
              onLoadedData={() => captureVideoSlotFrame(slot, setter, videoRef.current)}
              className="h-full max-w-[68%] rounded-lg bg-black object-contain"
            />
            <div className="flex flex-col items-center gap-1.5">
              {slot.preview60x160 ? (
                <img
                  src={slot.preview60x160}
                  alt="Captured video frame"
                  className="h-28 w-11 rounded border border-emerald-400/60 object-fill"
                />
              ) : (
                <div className="flex h-28 w-11 items-center justify-center rounded border border-slate-700 text-[9px] text-slate-500">
                  No frame
                </div>
              )}
              <button
                type="button"
                onClick={() => captureVideoSlotFrame(slot, setter, videoRef.current)}
                className="rounded-lg bg-emerald-500/20 px-2 py-1 text-[10px] font-semibold text-emerald-300 ring-1 ring-emerald-500/40 hover:bg-emerald-500/30"
              >
                Grab Frame
              </button>
              {slot.capturedTimeSec !== null && (
                <span className="text-[10px] text-slate-400">@ {formatSec(slot.capturedTimeSec)}</span>
              )}
            </div>
          </div>
        ) : (
          <div className="flex flex-col items-center gap-2 px-5 text-center text-slate-400">
            <ImagePlus className="h-8 w-8 text-slate-500" />
            <p className="text-xs leading-relaxed">
              Upload a <strong>Photo</strong> or <strong>Video</strong>, or snap one with your phone camera
            </p>
          </div>
        )}
      </div>

      <div className="mt-3 grid grid-cols-3 gap-2">
        <label className="flex cursor-pointer items-center justify-center gap-1.5 rounded-xl bg-slate-800 px-2.5 py-2.5 text-xs font-medium text-slate-200 transition hover:bg-slate-700">
          <Upload className="h-3.5 w-3.5" />
          Photo
          <input
            type="file"
            accept="image/*"
            className="hidden"
            onChange={(e) => handleMediaFile(e.target.files?.[0], which)}
          />
        </label>
        <label className="flex cursor-pointer items-center justify-center gap-1.5 rounded-xl bg-sky-500/15 px-2.5 py-2.5 text-xs font-medium text-sky-300 ring-1 ring-sky-500/30 transition hover:bg-sky-500/25">
          <Camera className="h-3.5 w-3.5" />
          Camera
          <input
            type="file"
            accept="image/*"
            capture="environment"
            className="hidden"
            onChange={(e) => handleMediaFile(e.target.files?.[0], which)}
          />
        </label>
        <label className="flex cursor-pointer items-center justify-center gap-1.5 rounded-xl bg-violet-500/15 px-2.5 py-2.5 text-xs font-medium text-violet-300 ring-1 ring-violet-500/30 transition hover:bg-violet-500/25">
          <Film className="h-3.5 w-3.5" />
          Video
          <input
            type="file"
            accept="video/*"
            className="hidden"
            onChange={(e) => handleMediaFile(e.target.files?.[0], which)}
          />
        </label>
      </div>
    </div>
  );

  const topMatches = [...timeline]
    .sort((a, b) => b.probSame - a.probSame)
    .slice(0, 6);

  return (
    <main className="mx-auto max-w-5xl px-4 py-6 sm:py-9">
      {/* Header */}
      <header className="mb-6 flex flex-col gap-3 rounded-2xl border border-slate-800/90 bg-gradient-to-br from-slate-900 via-slate-900 to-sky-950/40 p-5 shadow-xl sm:flex-row sm:items-center sm:justify-between">
        <div>
          <div className="inline-flex items-center gap-2 rounded-full bg-sky-500/10 px-3 py-1 text-xs font-medium text-sky-300 ring-1 ring-sky-500/25">
            <Cpu className="h-3.5 w-3.5" />
            Ahmed et al. (CVPR 2015) · 2.35 MB INT8 ONNX · On-Device
          </div>
          <h1 className="mt-2 text-2xl font-bold tracking-tight text-white sm:text-3xl">
            Person Re-Identification Studio
          </h1>
          <p className="mt-1 text-xs text-slate-400 sm:text-sm">
            Match people across <strong>photos</strong> and <strong>videos</strong> directly in your browser — offline-capable, zero server cost.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          {installPrompt && !isInstalled && (
            <button
              onClick={triggerInstall}
              className="inline-flex items-center gap-1.5 rounded-xl bg-emerald-500 px-3.5 py-2 text-xs font-semibold text-slate-950 shadow transition hover:bg-emerald-400"
            >
              <Download className="h-3.5 w-3.5" />
              Install Free App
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
              ? "Loading Model (2.35 MB)..."
              : modelState === "error"
              ? "Model Load Error"
              : "Idle"}
          </span>
          {modelState === "error" && (
            <button
              onClick={initModel}
              className="rounded-xl bg-slate-800 px-3 py-2 text-xs font-medium text-slate-200 hover:bg-slate-700"
            >
              Retry
            </button>
          )}
        </div>
      </header>

      {/* Mode Switcher */}
      <nav className="mb-5 grid grid-cols-2 gap-2 rounded-2xl border border-slate-800 bg-slate-900/70 p-1.5">
        <button
          onClick={() => setTab("compare")}
          className={`flex items-center justify-center gap-2 rounded-xl px-4 py-2.5 text-xs font-semibold transition sm:text-sm ${
            tab === "compare"
              ? "bg-sky-500 text-slate-950 shadow"
              : "text-slate-300 hover:bg-slate-800/80"
          }`}
        >
          <ImagePlus className="h-4 w-4" />
          Compare Photos / Video Frames
        </button>
        <button
          onClick={() => setTab("videoSearch")}
          className={`flex items-center justify-center gap-2 rounded-xl px-4 py-2.5 text-xs font-semibold transition sm:text-sm ${
            tab === "videoSearch"
              ? "bg-sky-500 text-slate-950 shadow"
              : "text-slate-300 hover:bg-slate-800/80"
          }`}
        >
          <ScanSearch className="h-4 w-4" />
          Search Person in Video
        </button>
      </nav>

      {/* Global Error */}
      {errorMsg && (
        <div className="mb-4 rounded-xl border border-rose-500/30 bg-rose-500/10 p-3 text-xs text-rose-300 sm:text-sm">
          {errorMsg}
        </div>
      )}

      {tab === "compare" ? (
        <>
          <section className="mb-4 flex flex-wrap items-center gap-2 rounded-2xl border border-slate-800 bg-slate-900/50 p-3">
            <span className="mr-1 flex items-center gap-1.5 text-xs font-medium text-slate-300">
              <Sparkles className="h-3.5 w-3.5 text-sky-400" />
              Quick Demo:
            </span>
            <button
              onClick={() => loadSampleCompare("same")}
              className="rounded-lg bg-slate-800 px-3 py-1.5 text-xs font-medium text-slate-200 transition hover:bg-slate-700"
            >
              Load Matching Pair
            </button>
            <button
              onClick={() => loadSampleCompare("different")}
              className="rounded-lg bg-slate-800 px-3 py-1.5 text-xs font-medium text-slate-200 transition hover:bg-slate-700"
            >
              Load Different Pair
            </button>
            <button
              onClick={() => {
                setSlotA(emptySlot("View A (Camera 1)"));
                setSlotB(emptySlot("View B (Camera 2)"));
                setResult(null);
                setErrorMsg(null);
              }}
              className="ml-auto inline-flex items-center gap-1 rounded-lg px-2.5 py-1.5 text-xs text-slate-400 transition hover:bg-slate-800 hover:text-slate-200"
            >
              <RefreshCw className="h-3.5 w-3.5" />
              Reset
            </button>
          </section>

          <section className="grid gap-4 sm:grid-cols-2">
            {renderSlotCard(slotA, "A", setSlotA, videoRefA)}
            {renderSlotCard(slotB, "B", setSlotB, videoRefB)}
          </section>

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
                "Compare Both Views"
              )}
            </button>
          </div>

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
        </>
      ) : (
        /* Search Person in Video Tab */
        <section className="space-y-5">
          <div className="flex flex-wrap items-center gap-2 rounded-2xl border border-slate-800 bg-slate-900/50 p-3">
            <span className="flex items-center gap-1.5 text-xs font-medium text-slate-300">
              <Sparkles className="h-3.5 w-3.5 text-sky-400" />
              Video Demo:
            </span>
            <button
              onClick={loadDemoVideo}
              disabled={demoLoading}
              className="inline-flex items-center gap-1.5 rounded-lg bg-slate-800 px-3 py-1.5 text-xs font-medium text-slate-200 transition hover:bg-slate-700 disabled:opacity-50"
            >
              {demoLoading ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <Play className="h-3.5 w-3.5" />}
              {demoLoading ? "Generating 4s Demo Video..." : "Load Demo Target & Video"}
            </button>
            <div className="ml-auto flex flex-wrap items-center gap-3 text-xs text-slate-300">
              <label className="flex items-center gap-1.5">
                Step:
                <select
                  value={stepSec}
                  onChange={(e) => setStepSec(Number(e.target.value))}
                  className="rounded-lg border border-slate-700 bg-slate-800 px-2 py-1 text-xs text-slate-100"
                >
                  <option value={0.5}>0.5s</option>
                  <option value={1}>1.0s</option>
                  <option value={2}>2.0s</option>
                </select>
              </label>
              <label className="flex cursor-pointer items-center gap-1.5">
                <input
                  type="checkbox"
                  checked={smartMultiCrop}
                  onChange={(e) => setSmartMultiCrop(e.target.checked)}
                  className="accent-sky-500"
                />
                Smart Multi-Crop
              </label>
            </div>
          </div>

          <div className="grid gap-4 sm:grid-cols-2">
            {renderSlotCard(targetSlot, "target", setTargetSlot, videoRefA)}

            {/* Video to Search */}
            <div className="flex flex-col rounded-2xl border border-slate-800 bg-slate-900/75 p-4 shadow-xl">
              <div className="mb-3 flex items-center justify-between">
                <span className="text-sm font-semibold text-slate-100">Search Video</span>
                <span className="rounded-full bg-slate-800 px-2.5 py-0.5 text-xs text-slate-400">
                  MP4 / WebM / MOV
                </span>
              </div>

              <div className="relative flex h-56 items-center justify-center overflow-hidden rounded-xl border border-dashed border-slate-700/80 bg-slate-950/80">
                {searchVideoUrl ? (
                  <video
                    ref={searchVideoRef}
                    src={searchVideoUrl}
                    controls
                    playsInline
                    className="h-full w-full rounded-lg bg-black object-contain"
                  />
                ) : (
                  <div className="flex flex-col items-center gap-2 px-5 text-center text-slate-400">
                    <Film className="h-8 w-8 text-slate-500" />
                    <p className="text-xs leading-relaxed">
                      Upload any surveillance or phone video to scan where the Target Person appears
                    </p>
                  </div>
                )}
              </div>

              <div className="mt-3 grid grid-cols-2 gap-2">
                <label className="flex cursor-pointer items-center justify-center gap-1.5 rounded-xl bg-violet-500/15 px-3 py-2.5 text-xs font-medium text-violet-300 ring-1 ring-violet-500/30 transition hover:bg-violet-500/25">
                  <Film className="h-3.5 w-3.5" />
                  Select Video
                  <input
                    type="file"
                    accept="video/*"
                    className="hidden"
                    onChange={(e) => {
                      const f = e.target.files?.[0];
                      if (!f) return;
                      setTimeline([]);
                      setSearchVideoUrl(URL.createObjectURL(f));
                    }}
                  />
                </label>
                {scanning ? (
                  <button
                    onClick={() => scanAbortRef.current?.abort()}
                    className="flex items-center justify-center gap-1.5 rounded-xl bg-rose-500/20 px-3 py-2.5 text-xs font-semibold text-rose-300 ring-1 ring-rose-500/40 hover:bg-rose-500/30"
                  >
                    <Square className="h-3.5 w-3.5" />
                    Stop Scan
                  </button>
                ) : (
                  <button
                    onClick={startVideoScan}
                    disabled={!targetSlot.tensorData || !searchVideoUrl || modelState === "error"}
                    className="flex items-center justify-center gap-1.5 rounded-xl bg-sky-500 px-3 py-2.5 text-xs font-semibold text-slate-950 transition hover:bg-sky-400 disabled:cursor-not-allowed disabled:opacity-45"
                  >
                    <ScanSearch className="h-3.5 w-3.5" />
                    Scan Video
                  </button>
                )}
              </div>
            </div>
          </div>

          {scanning && scanProgress && (
            <div className="rounded-2xl border border-sky-500/30 bg-sky-950/20 p-4">
              <div className="mb-2 flex justify-between text-xs text-sky-200">
                <span>Scanning video frames on-device...</span>
                <span>
                  {scanProgress.done} / {scanProgress.total}
                </span>
              </div>
              <div className="h-2.5 w-full overflow-hidden rounded-full bg-slate-800">
                <div
                  className="h-full bg-sky-400 transition-all duration-200"
                  style={{ width: `${(scanProgress.done / Math.max(1, scanProgress.total)) * 100}%` }}
                />
              </div>
            </div>
          )}

          {timeline.length > 0 && (
            <div className="space-y-4 rounded-2xl border border-slate-800 bg-slate-900/70 p-4 shadow-xl">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <h2 className="text-sm font-bold text-white sm:text-base">
                  Video Timeline Heatmap ({timeline.length} sampled timestamps · {videoDuration.toFixed(1)}s)
                </h2>
                <span className="text-xs text-slate-400">Tap any bar or card to jump video</span>
              </div>

              {/* Timeline Bars */}
              <div className="flex h-12 items-end gap-1 rounded-xl bg-slate-950/80 p-2">
                {timeline.map((item) => {
                  const pct = Math.round(item.probSame * 100);
                  const isMatch = item.probSame >= 0.5;
                  return (
                    <button
                      key={item.timeSec}
                      onClick={() => seekSearchVideo(item.timeSec)}
                      title={`${formatSec(item.timeSec)} — ${pct}% (${item.cropLabel})`}
                      className={`flex-1 rounded-sm transition hover:opacity-80 ${
                        isMatch ? "bg-emerald-400" : "bg-slate-600"
                      }`}
                      style={{ height: `${Math.max(14, pct)}%` }}
                    />
                  );
                })}
              </div>

              {/* Top Matches Grid */}
              <div className="grid gap-3 sm:grid-cols-3">
                {topMatches.map((m) => {
                  const isMatch = m.probSame >= 0.5;
                  return (
                    <button
                      key={m.timeSec}
                      onClick={() => seekSearchVideo(m.timeSec)}
                      className={`flex items-center gap-3 rounded-xl border p-2.5 text-left transition hover:bg-slate-800/70 ${
                        isMatch
                          ? "border-emerald-500/40 bg-emerald-950/20"
                          : "border-slate-800 bg-slate-950/50"
                      }`}
                    >
                      <img
                        src={m.snapshotDataUrl}
                        alt={`Frame at ${m.timeSec}s`}
                        className="h-14 w-20 rounded-lg object-cover"
                      />
                      <div className="min-w-0 flex-1">
                        <div className="flex items-center justify-between">
                          <span className="text-xs font-bold text-white">{formatSec(m.timeSec)}</span>
                          <span
                            className={`rounded-full px-2 py-0.5 text-[10px] font-bold ${
                              isMatch
                                ? "bg-emerald-500/20 text-emerald-300"
                                : "bg-slate-800 text-slate-400"
                            }`}
                          >
                            {(m.probSame * 100).toFixed(1)}%
                          </span>
                        </div>
                        <p className="mt-1 text-[11px] text-slate-400">Region: {m.cropLabel}</p>
                        <p className="text-[10px] text-sky-400">Click to jump here</p>
                      </div>
                    </button>
                  );
                })}
              </div>
            </div>
          )}
        </section>
      )}

      {/* Footer */}
      <footer className="mt-8 rounded-2xl border border-slate-800/80 bg-slate-900/40 p-4 text-xs leading-relaxed text-slate-400">
        <p className="font-semibold text-slate-200">Save as a Permanently Free Mobile App ($0):</p>
        <ul className="mt-1.5 list-disc space-y-1 pl-4">
          <li>
            <strong>Android (Chrome):</strong> Tap the browser menu (three dots) → <em>Add to Home screen / Install app</em>.
          </li>
          <li>
            <strong>iPhone (Safari):</strong> Tap <em>Share</em> → <em>Add to Home Screen</em>.
          </li>
          <li>
            <strong>100% Private &amp; Free:</strong> Photos and videos are processed strictly on your device using the quantized 2.35 MB ONNX model.
          </li>
        </ul>
      </footer>
    </main>
  );
}
