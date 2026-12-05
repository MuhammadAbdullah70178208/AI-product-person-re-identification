"use client";

import React, { useEffect, useMemo, useRef, useState } from "react";
import {
  Activity,
  AlertTriangle,
  Camera,
  CheckCircle2,
  ClipboardCheck,
  Copy,
  Cpu,
  Download,
  FileDown,
  Film,
  ImagePlus,
  Loader2,
  Play,
  RefreshCw,
  ScanSearch,
  ShieldCheck,
  Sparkles,
  Square,
  ThumbsDown,
  ThumbsUp,
  Upload,
  XCircle,
} from "lucide-react";
import {
  downloadPhotoComparisonPdf,
  downloadVideoScanPdf,
} from "@/lib/pdfReport";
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
  snapshotUrl: string | null;
  crop: CropPreset;
  preview60x160: string | null;
  tensorData: Float32Array | null;
  capturedTimeSec: number | null;
  label: string;
}

interface HistoryEntry {
  id: string;
  createdAt: string;
  mode: "photo" | "video_frame" | "video_scan";
  probSame: number;
  inferenceMs: number;
  isHelpful?: boolean;
}

const HISTORY_STORAGE_KEY = "ahmed_reid_history_v1";

const emptySlot = (label: string): MediaSlot => ({
  kind: "empty",
  mediaUrl: null,
  snapshotUrl: null,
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

/** Lab 16 Listing 16.2: Population Stability Index over 5 probability bins against balanced baseline. */
function computePsi(scores: number[]): { psi: number; status: "Stable" | "Moderate Shift" | "Significant Drift" } {
  if (scores.length < 3) return { psi: 0, status: "Stable" };
  const bins = 5;
  const counts = new Array(bins).fill(0);
  for (const s of scores) {
    const idx = Math.min(bins - 1, Math.max(0, Math.floor(s * bins)));
    counts[idx] += 1;
  }
  const expected = 1 / bins; // balanced 50/50 baseline spread
  let psi = 0;
  for (let i = 0; i < bins; i++) {
    const actual = Math.max(1e-6, counts[i] / scores.length);
    psi += (actual - expected) * Math.log(actual / expected);
  }
  const rounded = Number(psi.toFixed(4));
  const status = rounded < 0.1 ? "Stable" : rounded <= 0.25 ? "Moderate Shift" : "Significant Drift";
  return { psi: rounded, status };
}

export default function ReIDStudio() {
  const [tab, setTab] = useState<"compare" | "videoSearch" | "monitor">("compare");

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

  // Shared ONNX model, Lab 11-12 5-state UI, telemetry & history
  const [modelState, setModelState] = useState<"idle" | "loading" | "ready" | "error">("idle");
  const [running, setRunning] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [result, setResult] = useState<(ReIDPrediction & { predictionId?: string; feedback?: boolean }) | null>(null);
  const [copied, setCopied] = useState(false);
  const [pdfBusy, setPdfBusy] = useState(false);
  const [history, setHistory] = useState<HistoryEntry[]>([]);
  const [installPrompt, setInstallPrompt] = useState<BeforeInstallPromptEvent | null>(null);
  const [isInstalled, setIsInstalled] = useState(false);

  // Live Webcam / Phone Camera modal state (works on laptop webcams + mobile)
  const [cameraTarget, setCameraTarget] = useState<"A" | "B" | "target" | null>(null);
  const [cameraFacing, setCameraFacing] = useState<"user" | "environment">("environment");
  const [cameraErr, setCameraErr] = useState<string | null>(null);
  const liveVideoRef = useRef<HTMLVideoElement | null>(null);
  const liveStreamRef = useRef<MediaStream | null>(null);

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
      navigator.serviceWorker
        .register("/sw.js")
        .then((reg) => reg.update().catch(() => {}))
        .catch(() => {});
    }
    try {
      const saved = localStorage.getItem(HISTORY_STORAGE_KEY);
      if (saved) setHistory(JSON.parse(saved));
    } catch {}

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
      if (liveStreamRef.current) {
        liveStreamRef.current.getTracks().forEach((t) => t.stop());
      }
    };
  }, []);

  const stopLiveCamera = () => {
    if (liveStreamRef.current) {
      liveStreamRef.current.getTracks().forEach((t) => t.stop());
      liveStreamRef.current = null;
    }
    setCameraTarget(null);
    setCameraErr(null);
  };

  const startLiveStream = async (facing: "user" | "environment") => {
    setCameraErr(null);
    if (liveStreamRef.current) {
      liveStreamRef.current.getTracks().forEach((t) => t.stop());
      liveStreamRef.current = null;
    }
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      setCameraErr("Live webcam API is unavailable in this browser. Use Photo upload instead.");
      return;
    }
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: { ideal: facing }, width: { ideal: 1280 }, height: { ideal: 720 } },
        audio: false,
      });
      liveStreamRef.current = stream;
      if (liveVideoRef.current) {
        liveVideoRef.current.srcObject = stream;
        await liveVideoRef.current.play().catch(() => {});
      }
    } catch (err) {
      setCameraErr(
        err instanceof Error
          ? `Camera access failed: ${err.message}. Allow camera permission in browser settings.`
          : "Could not access laptop/phone camera."
      );
    }
  };

  const openLiveCamera = (which: "A" | "B" | "target") => {
    setCameraTarget(which);
    void startLiveStream(cameraFacing);
  };

  const toggleCameraFacing = () => {
    const next = cameraFacing === "environment" ? "user" : "environment";
    setCameraFacing(next);
    void startLiveStream(next);
  };

  const captureFromLiveCamera = async () => {
    const video = liveVideoRef.current;
    if (!video || !video.videoWidth || !cameraTarget) return;
    const c = document.createElement("canvas");
    c.width = video.videoWidth;
    c.height = video.videoHeight;
    const ctx = c.getContext("2d");
    if (!ctx) return;
    ctx.drawImage(video, 0, 0, c.width, c.height);
    const dataUrl = c.toDataURL("image/png");

    const which = cameraTarget;
    stopLiveCamera();
    setErrorMsg(null);
    if (which !== "target") setResult(null);
    const setter = which === "A" ? setSlotA : which === "B" ? setSlotB : setTargetSlot;
    const label =
      which === "A" ? "View A (Camera 1)" : which === "B" ? "View B (Camera 2)" : "Target Person";
    await updateSlotImage(dataUrl, "center", setter, label);
  };

  const persistHistory = (next: HistoryEntry[]) => {
    setHistory(next);
    try {
      localStorage.setItem(HISTORY_STORAGE_KEY, JSON.stringify(next.slice(0, 50)));
    } catch {}
  };

  const logPrediction = async (
    mode: "photo" | "video_frame" | "video_scan",
    probSame: number,
    inferenceMs: number
  ): Promise<string> => {
    let id = `local_${Date.now()}`;
    try {
      const resp = await fetch("/api/telemetry", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ mode, probSame, latencyMs: inferenceMs }),
      });
      if (resp.ok) {
        const data = await resp.json();
        if (data?.id) id = data.id;
      }
    } catch {
      // Offline PWA mode still keeps local history
    }
    const entry: HistoryEntry = {
      id,
      createdAt: new Date().toISOString(),
      mode,
      probSame,
      inferenceMs,
    };
    persistHistory([entry, ...history].slice(0, 50));
    return id;
  };

  const sendFeedback = async (isHelpful: boolean) => {
    if (!result?.predictionId) return;
    setResult((prev) => (prev ? { ...prev, feedback: isHelpful } : prev));
    persistHistory(
      history.map((h) => (h.id === result.predictionId ? { ...h, isHelpful } : h))
    );
    try {
      await fetch("/api/telemetry", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          type: "feedback",
          predictionId: result.predictionId,
          isHelpful,
        }),
      });
    } catch {}
  };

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
      snapshotUrl: url,
      crop,
      preview60x160: pre.previewDataUrl,
      tensorData: pre.tensorData,
      capturedTimeSec: null,
      label,
    });
  };

  const handleMediaFile = async (file: File | undefined, which: "A" | "B" | "target") => {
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
        snapshotUrl: null,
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

  const grabVideoSnapshotUrl = (videoEl: HTMLVideoElement): string | null => {
    try {
      const c = document.createElement("canvas");
      c.width = Math.min(480, videoEl.videoWidth || 320);
      c.height = Math.round((c.width * (videoEl.videoHeight || 240)) / Math.max(1, videoEl.videoWidth || 320));
      const ctx = c.getContext("2d");
      if (!ctx) return null;
      ctx.drawImage(videoEl, 0, 0, c.width, c.height);
      return c.toDataURL("image/jpeg", 0.85);
    } catch {
      return null;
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
      const snap = grabVideoSnapshotUrl(videoEl);
      setter((prev) => ({
        ...prev,
        crop,
        snapshotUrl: snap,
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
      setErrorMsg("Wait for video metadata to finish loading before capturing a frame.");
      return;
    }
    setErrorMsg(null);
    setResult(null);
    try {
      const pre = extractPreprocessedTensor(videoEl, CROP_PRESETS[slot.crop]);
      const snap = grabVideoSnapshotUrl(videoEl);
      setter((prev) => ({
        ...prev,
        snapshotUrl: snap,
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
    if (!slotA.tensorData || !slotB.tensorData) {
      setErrorMsg("Please select both View A and View B before comparing.");
      return;
    }
    setRunning(true);
    setErrorMsg(null);
    setResult(null);
    try {
      const pred = await runPairInference(slotA.tensorData, slotB.tensorData);
      setModelState("ready");
      const mode = slotA.kind === "video" || slotB.kind === "video" ? "video_frame" : "photo";
      const predictionId = await logPrediction(mode, pred.probSame, pred.inferenceMs);
      setResult({ ...pred, predictionId });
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
    if (!targetSlot.tensorData || !searchVideoUrl) {
      setErrorMsg("Please provide both a Target Person and a Search Video.");
      return;
    }
    setScanning(true);
    setErrorMsg(null);
    setTimeline([]);
    setScanProgress({ done: 0, total: 1 });

    const ctrl = new AbortController();
    scanAbortRef.current = ctrl;
    const tStart = performance.now();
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
      if (out.timeline.length > 0) {
        const bestProb = Math.max(...out.timeline.map((m) => m.probSame));
        await logPrediction("video_scan", bestProb, performance.now() - tStart);
      }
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

  const copyResultText = async () => {
    if (!result) return;
    const conf = (Math.max(result.probSame, result.probDifferent) * 100).toFixed(1);
    const txt = `Person Re-ID Result: ${
      result.isSamePerson ? "Same Person" : "Different People"
    } (${conf}% confidence, P(Same)=${(result.probSame * 100).toFixed(1)}%, ${result.inferenceMs.toFixed(1)} ms)`;
    try {
      await navigator.clipboard.writeText(txt);
      setCopied(true);
      setTimeout(() => setCopied(false), 1800);
    } catch {}
  };

  const handleDownloadPhotoPdf = async () => {
    if (!result) return;
    setPdfBusy(true);
    try {
      await downloadPhotoComparisonPdf({
        slotALabel: slotA.label,
        slotAImageUrl: slotA.snapshotUrl,
        slotACropUrl: slotA.preview60x160,
        slotACropPreset: slotA.crop,
        slotBLabel: slotB.label,
        slotBImageUrl: slotB.snapshotUrl,
        slotBCropUrl: slotB.preview60x160,
        slotBCropPreset: slotB.crop,
        result,
      });
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Could not generate PDF report");
    } finally {
      setPdfBusy(false);
    }
  };

  const handleDownloadVideoPdf = async () => {
    if (timeline.length === 0) return;
    setPdfBusy(true);
    try {
      await downloadVideoScanPdf({
        targetImageUrl: targetSlot.snapshotUrl,
        targetCropUrl: targetSlot.preview60x160,
        targetCropPreset: targetSlot.crop,
        videoDurationSec: videoDuration,
        stepSec,
        smartMultiCrop,
        timeline,
      });
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Could not generate video PDF report");
    } finally {
      setPdfBusy(false);
    }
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
        <div className="flex items-center gap-1 rounded-lg bg-slate-800/80 p-0.5" role="group" aria-label={`Crop preset for ${slot.label}`}>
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
        <button
          type="button"
          onClick={() => openLiveCamera(which)}
          className="flex cursor-pointer items-center justify-center gap-1.5 rounded-xl bg-sky-500/15 px-2.5 py-2.5 text-xs font-medium text-sky-300 ring-1 ring-sky-500/30 transition hover:bg-sky-500/25"
        >
          <Camera className="h-3.5 w-3.5" />
          Camera
        </button>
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

  // Derived Lab 11-12 confidence verbal anchor & Lab 16 PSI metrics
  const confidenceScore = result ? Math.max(result.probSame, result.probDifferent) : 0;
  const isCloseCall = result !== null && confidenceScore < 0.65;
  const verbalConfidence =
    confidenceScore >= 0.8
      ? "High confidence"
      : confidenceScore >= 0.65
      ? "Fairly confident"
      : "Close call (low confidence)";

  const topMatches = [...timeline].sort((a, b) => b.probSame - a.probSame).slice(0, 6);

  const monitorStats = useMemo(() => {
    const total = history.length;
    const sameRate = total > 0 ? history.filter((h) => h.probSame >= 0.5).length / total : null;
    const avgMs = total > 0 ? Math.round(history.reduce((s, h) => s + h.inferenceMs, 0) / total) : null;
    const rated = history.filter((h) => typeof h.isHelpful === "boolean");
    const helpfulRate =
      rated.length > 0 ? rated.filter((h) => h.isHelpful === true).length / rated.length : null;
    const psiInfo = computePsi(history.map((h) => h.probSame));
    return { total, sameRate, avgMs, ratedCount: rated.length, helpfulRate, psiInfo };
  }, [history]);

  return (
    <main className="mx-auto max-w-5xl px-4 py-6 sm:py-9">
      {/* Header */}
      <header className="mb-6 flex flex-col gap-3 rounded-2xl border border-slate-800/90 bg-gradient-to-br from-slate-900 via-slate-900 to-sky-950/40 p-5 shadow-xl sm:flex-row sm:items-center sm:justify-between">
        <div>
          <div className="inline-flex items-center gap-2 rounded-full bg-sky-500/10 px-3 py-1 text-xs font-medium text-sky-300 ring-1 ring-sky-500/25">
            <Cpu className="h-3.5 w-3.5" />
            Ahmed et al. (CVPR 2015) · 2.35 MB INT8 ONNX · Labs 11–16
          </div>
          <h1 className="mt-2 text-2xl font-bold tracking-tight text-white sm:text-3xl">
            Person Re-Identification Studio
          </h1>
          <p className="mt-1 text-xs text-slate-400 sm:text-sm">
            Upload or capture two person photos — or scan any video — to verify identity on-device at $0 server cost.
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

      {/* Navigation Tabs */}
      <nav className="mb-5 grid grid-cols-3 gap-2 rounded-2xl border border-slate-800 bg-slate-900/70 p-1.5">
        <button
          onClick={() => setTab("compare")}
          className={`flex items-center justify-center gap-1.5 rounded-xl px-3 py-2.5 text-xs font-semibold transition sm:text-sm ${
            tab === "compare" ? "bg-sky-500 text-slate-950 shadow" : "text-slate-300 hover:bg-slate-800/80"
          }`}
        >
          <ImagePlus className="h-4 w-4 shrink-0" />
          <span>Compare Pair</span>
        </button>
        <button
          onClick={() => setTab("videoSearch")}
          className={`flex items-center justify-center gap-1.5 rounded-xl px-3 py-2.5 text-xs font-semibold transition sm:text-sm ${
            tab === "videoSearch" ? "bg-sky-500 text-slate-950 shadow" : "text-slate-300 hover:bg-slate-800/80"
          }`}
        >
          <ScanSearch className="h-4 w-4 shrink-0" />
          <span>Search in Video</span>
        </button>
        <button
          onClick={() => setTab("monitor")}
          className={`flex items-center justify-center gap-1.5 rounded-xl px-3 py-2.5 text-xs font-semibold transition sm:text-sm ${
            tab === "monitor" ? "bg-sky-500 text-slate-950 shadow" : "text-slate-300 hover:bg-slate-800/80"
          }`}
        >
          <Activity className="h-4 w-4 shrink-0" />
          <span>Monitor &amp; Model Card</span>
        </button>
      </nav>

      {/* State 5: Error Banner (preserves all inputs) */}
      {errorMsg && (
        <div
          role="alert"
          className="mb-4 flex flex-wrap items-center justify-between gap-2 rounded-xl border border-rose-500/35 bg-rose-500/10 p-3.5 text-xs text-rose-200 sm:text-sm"
        >
          <span>{errorMsg}</span>
          <button
            onClick={() => (modelState === "error" ? initModel() : setErrorMsg(null))}
            className="rounded-lg bg-rose-500/20 px-3 py-1 text-xs font-semibold text-rose-100 hover:bg-rose-500/30"
          >
            {modelState === "error" ? "Retry Model Load" : "Dismiss"}
          </button>
        </div>
      )}

      {tab === "compare" && (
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
              disabled={!slotA.tensorData || !slotB.tensorData || running || modelState !== "ready"}
              className="inline-flex w-full items-center justify-center gap-2 rounded-2xl bg-sky-500 px-6 py-3.5 text-sm font-semibold text-slate-950 shadow-lg shadow-sky-500/20 transition hover:bg-sky-400 disabled:cursor-not-allowed disabled:opacity-45 sm:w-auto sm:min-w-[260px]"
            >
              {running ? (
                <>
                  <Loader2 className="h-4 w-4 animate-spin" />
                  Analysing Features...
                </>
              ) : (
                "Compare Both Views"
              )}
            </button>
          </div>

          {/* Lab 11/12 5-State Result Panel */}
          <div aria-live="polite" className="mt-6">
            {/* State 1: Empty */}
            {!running && !result && (
              <p className="text-center text-xs text-slate-400">
                Select two photos or video frames above, then click <strong>Compare Both Views</strong> to estimate whether they show the same person.
              </p>
            )}

            {/* State 2: Skeleton Loading */}
            {running && (
              <section
                aria-busy="true"
                className="animate-pulse space-y-3 rounded-2xl border border-slate-800 bg-slate-900/70 p-5"
              >
                <div className="h-7 w-1/2 rounded-lg bg-slate-800" />
                <div className="h-3 w-full rounded bg-slate-800" />
                <div className="h-4 w-4/5 rounded bg-slate-800" />
              </section>
            )}

            {/* States 3 & 4: Success & Low Confidence */}
            {!running && result && (
              <section
                className={`rounded-2xl border p-5 shadow-xl ${
                  isCloseCall
                    ? "border-amber-500/45 bg-amber-950/25"
                    : result.isSamePerson
                    ? "border-emerald-500/40 bg-emerald-950/30"
                    : "border-rose-500/40 bg-rose-950/30"
                }`}
              >
                <div className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
                  <div className="flex items-center gap-3">
                    {isCloseCall ? (
                      <AlertTriangle className="h-8 w-8 text-amber-400" />
                    ) : result.isSamePerson ? (
                      <CheckCircle2 className="h-8 w-8 text-emerald-400" />
                    ) : (
                      <XCircle className="h-8 w-8 text-rose-400" />
                    )}
                    <div>
                      <h2 className="text-lg font-bold text-white">
                        {result.isSamePerson ? "Same Person Detected" : "Different People"}
                      </h2>
                      <p className="text-xs text-slate-300">
                        {isCloseCall
                          ? "This one is a close call — the model is not confident."
                          : `${verbalConfidence} (${(confidenceScore * 100).toFixed(1)}%) · ${result.inferenceMs.toFixed(1)} ms`}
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

                {/* Labelled Confidence Bar */}
                <div className="mt-4">
                  <div className="mb-1 flex justify-between text-xs text-slate-300">
                    <span>Different ({(result.probDifferent * 100).toFixed(1)}%)</span>
                    <span>Same ({(result.probSame * 100).toFixed(1)}%)</span>
                  </div>
                  <div className="h-3 w-full overflow-hidden rounded-full bg-slate-800">
                    <div
                      className={`h-full transition-all duration-500 ${
                        isCloseCall
                          ? "bg-amber-400"
                          : result.isSamePerson
                          ? "bg-emerald-400"
                          : "bg-rose-400"
                      }`}
                      style={{ width: `${Math.min(100, Math.max(0, result.probSame * 100))}%` }}
                    />
                  </div>
                  <p className="mt-2 text-xs text-slate-300">
                    {result.isSamePerson
                      ? "Why: Cross-input neighborhood differences found matching local clothing/silhouette features across both 60×160 crops."
                      : "Why: Cross-input patch summaries detected strong appearance differences across upper and lower body regions."}
                  </p>
                </div>

                {/* Lab 12 Copy Result + Lab 11/14 Feedback Controls */}
                <div className="mt-4 flex flex-wrap items-center justify-between gap-3 border-t border-slate-800/80 pt-3">
                  <div className="flex items-center gap-2 text-xs text-slate-300">
                    <span>Helpful?</span>
                    <button
                      onClick={() => sendFeedback(true)}
                      className={`inline-flex items-center gap-1 rounded-lg px-2.5 py-1 transition ${
                        result.feedback === true
                          ? "bg-emerald-500 text-slate-950 font-semibold"
                          : "bg-slate-800 hover:bg-slate-700"
                      }`}
                    >
                      <ThumbsUp className="h-3.5 w-3.5" /> Yes
                    </button>
                    <button
                      onClick={() => sendFeedback(false)}
                      className={`inline-flex items-center gap-1 rounded-lg px-2.5 py-1 transition ${
                        result.feedback === false
                          ? "bg-rose-500 text-white font-semibold"
                          : "bg-slate-800 hover:bg-slate-700"
                      }`}
                    >
                      <ThumbsDown className="h-3.5 w-3.5" /> No
                    </button>
                  </div>

                  <div className="flex flex-wrap items-center gap-2">
                    <button
                      onClick={copyResultText}
                      className="inline-flex items-center gap-1.5 rounded-lg bg-slate-800 px-3 py-1.5 text-xs font-medium text-slate-200 transition hover:bg-slate-700"
                    >
                      {copied ? <ClipboardCheck className="h-3.5 w-3.5 text-emerald-400" /> : <Copy className="h-3.5 w-3.5" />}
                      {copied ? "Copied!" : "Copy Result"}
                    </button>
                    <button
                      onClick={handleDownloadPhotoPdf}
                      disabled={pdfBusy}
                      className="inline-flex items-center gap-1.5 rounded-lg bg-sky-500 px-3 py-1.5 text-xs font-semibold text-slate-950 transition hover:bg-sky-400 disabled:opacity-50"
                    >
                      {pdfBusy ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <FileDown className="h-3.5 w-3.5" />}
                      Download PDF Report
                    </button>
                  </div>
                </div>
              </section>
            )}
          </div>

          {/* Lab 12 Recent Session History */}
          {history.length > 0 && (
            <section className="mt-6 rounded-2xl border border-slate-800/80 bg-slate-900/50 p-4">
              <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-400">
                Recent Comparisons (Last 5)
              </h3>
              <div className="mt-2.5 grid gap-2 sm:grid-cols-5">
                {history.slice(0, 5).map((h) => (
                  <div
                    key={h.id}
                    className="rounded-xl border border-slate-800 bg-slate-950/70 p-2.5 text-xs"
                  >
                    <div className="flex items-center justify-between font-semibold">
                      <span className={h.probSame >= 0.5 ? "text-emerald-300" : "text-rose-300"}>
                        {h.probSame >= 0.5 ? "Same" : "Diff"}
                      </span>
                      <span className="text-slate-200">{(h.probSame * 100).toFixed(0)}%</span>
                    </div>
                    <div className="mt-1 text-[10px] text-slate-400">
                      {h.mode.replace("_", " ")} · {h.inferenceMs.toFixed(0)} ms
                    </div>
                  </div>
                ))}
              </div>
            </section>
          )}
        </>
      )}

      {tab === "videoSearch" && (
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
              <label htmlFor="step-select" className="flex items-center gap-1.5">
                Step:
                <select
                  id="step-select"
                  value={stepSec}
                  onChange={(e) => setStepSec(Number(e.target.value))}
                  className="rounded-lg border border-slate-700 bg-slate-800 px-2 py-1 text-xs text-slate-100"
                >
                  <option value={0.5}>0.5s</option>
                  <option value={1}>1.0s</option>
                  <option value={2}>2.0s</option>
                </select>
              </label>
              <label htmlFor="multicrop-toggle" className="flex cursor-pointer items-center gap-1.5">
                <input
                  id="multicrop-toggle"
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
                    disabled={!targetSlot.tensorData || !searchVideoUrl || modelState !== "ready"}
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
            <div aria-busy="true" className="rounded-2xl border border-sky-500/30 bg-sky-950/20 p-4">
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
            <div aria-live="polite" className="space-y-4 rounded-2xl border border-slate-800 bg-slate-900/70 p-4 shadow-xl">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div>
                  <h2 className="text-sm font-bold text-white sm:text-base">
                    Video Timeline Heatmap ({timeline.length} sampled timestamps · {videoDuration.toFixed(1)}s)
                  </h2>
                  <span className="text-xs text-slate-400">Tap any bar or card to jump video</span>
                </div>
                <button
                  onClick={handleDownloadVideoPdf}
                  disabled={pdfBusy}
                  className="inline-flex items-center gap-1.5 rounded-xl bg-sky-500 px-3.5 py-2 text-xs font-semibold text-slate-950 shadow transition hover:bg-sky-400 disabled:opacity-50"
                >
                  {pdfBusy ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <FileDown className="h-3.5 w-3.5" />}
                  Download PDF Report
                </button>
              </div>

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

      {tab === "monitor" && (
        <section className="space-y-5">
          {/* Lab 14/16 Operational Telemetry & PSI Drift */}
          <div className="grid gap-3 sm:grid-cols-4">
            <div className="rounded-2xl border border-slate-800 bg-slate-900/70 p-4">
              <div className="text-xs text-slate-400">Total Comparisons</div>
              <div className="mt-1 text-2xl font-bold text-white">{monitorStats.total}</div>
            </div>
            <div className="rounded-2xl border border-slate-800 bg-slate-900/70 p-4">
              <div className="text-xs text-slate-400">Same-Person Rate</div>
              <div className="mt-1 text-2xl font-bold text-white">
                {monitorStats.sameRate !== null ? `${(monitorStats.sameRate * 100).toFixed(1)}%` : "—"}
              </div>
            </div>
            <div className="rounded-2xl border border-slate-800 bg-slate-900/70 p-4">
              <div className="text-xs text-slate-400">Mean Latency</div>
              <div className="mt-1 text-2xl font-bold text-white">
                {monitorStats.avgMs !== null ? `${monitorStats.avgMs} ms` : "—"}
              </div>
            </div>
            <div className="rounded-2xl border border-slate-800 bg-slate-900/70 p-4">
              <div className="text-xs text-slate-400">Score Drift (PSI)</div>
              <div className="mt-1 text-lg font-bold text-sky-300">
                {monitorStats.psiInfo.psi} · {monitorStats.psiInfo.status}
              </div>
            </div>
          </div>

          {/* Lab 16 Model Card */}
          <div className="rounded-2xl border border-slate-800 bg-slate-900/70 p-5 text-xs leading-relaxed text-slate-300">
            <h2 className="text-base font-bold text-white">Model Card — AhmedReIDNet (CVPR 2015)</h2>
            <div className="mt-3 grid gap-3 sm:grid-cols-2">
              <div>
                <p><strong>Architecture:</strong> Tied Conv1/Conv2 → Cross-Input Neighborhood Differences (5×5) → Patch Summary → Across-Patch → FC(500) → Softmax(2)</p>
                <p className="mt-1.5"><strong>Parameters &amp; Size:</strong> 2,308,147 weights · 2.35 MB INT8 ONNX</p>
                <p className="mt-1.5"><strong>Dataset &amp; Split:</strong> CUHK03 (<code>pairs.csv</code>), strictly identity-disjoint 80/10/10 split</p>
              </div>
              <div>
                <p><strong>Test Metrics (N=8,440 unseen pairs):</strong> Accuracy <strong>80.28%</strong> · Precision <strong>77.81%</strong> · Recall <strong>84.74%</strong> · F1 <strong>81.13%</strong></p>
                <p className="mt-1.5"><strong>Intended Use:</strong> Educational &amp; research demo comparing cropped pedestrian images or scanning short video clips.</p>
                <p className="mt-1.5"><strong>Out-of-Scope:</strong> Not for law-enforcement identification, access control, or automated punitive decisions.</p>
              </div>
            </div>
          </div>

          {/* Lab 16 Responsible AI Risk Register */}
          <div className="overflow-x-auto rounded-2xl border border-slate-800 bg-slate-900/70 p-5 text-xs text-slate-300">
            <h2 className="mb-3 text-base font-bold text-white">Responsible AI Risk Register (Lab 16)</h2>
            <table className="w-full text-left">
              <thead className="border-b border-slate-800 text-slate-400">
                <tr>
                  <th className="py-2 pr-4">Risk</th>
                  <th className="py-2 pr-4">Concern</th>
                  <th className="py-2">Implemented Mitigation</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/70">
                <tr>
                  <td className="py-2 pr-4 font-semibold text-white">Privacy</td>
                  <td className="py-2 pr-4">Uploading personal photos/videos</td>
                  <td className="py-2">100% on-device WebAssembly inference; media never leaves browser; CUHK03 excluded from Git/Vercel.</td>
                </tr>
                <tr>
                  <td className="py-2 pr-4 font-semibold text-white">Misinformation</td>
                  <td className="py-2 pr-4">Uncertain predictions read as certain</td>
                  <td className="py-2">Verbal confidence anchors + amber low-confidence warning when confidence &lt; 65%.</td>
                </tr>
                <tr>
                  <td className="py-2 pr-4 font-semibold text-white">Bias &amp; Drift</td>
                  <td className="py-2 pr-4">Domain shift vs CUHK03 campus lighting</td>
                  <td className="py-2">Identity-disjoint evaluation + live PSI drift tracking in Monitor tab + user feedback control.</td>
                </tr>
                <tr>
                  <td className="py-2 pr-4 font-semibold text-white">Autonomy</td>
                  <td className="py-2 pr-4">Automated identity decisions</td>
                  <td className="py-2">Human-in-the-loop visual verification (60×160 preview + clickable video timestamps).</td>
                </tr>
              </tbody>
            </table>
          </div>
        </section>
      )}

      {/* Live Laptop / Phone Camera Modal */}
      {cameraTarget && (
        <div
          role="dialog"
          aria-modal="true"
          aria-label="Live Camera Capture"
          className="fixed inset-0 z-50 flex items-center justify-center bg-slate-950/85 p-4 backdrop-blur-sm"
        >
          <div className="w-full max-w-lg rounded-2xl border border-slate-700 bg-slate-900 p-4 shadow-2xl">
            <div className="mb-3 flex items-center justify-between">
              <h2 className="flex items-center gap-2 text-sm font-bold text-white">
                <Camera className="h-4 w-4 text-sky-400" />
                Live Camera ({cameraTarget === "target" ? "Target Person" : `View ${cameraTarget}`})
              </h2>
              <button
                type="button"
                onClick={stopLiveCamera}
                className="rounded-lg bg-slate-800 px-2.5 py-1 text-xs text-slate-300 hover:bg-slate-700"
              >
                Close
              </button>
            </div>

            {cameraErr ? (
              <div className="rounded-xl border border-rose-500/35 bg-rose-500/10 p-4 text-xs text-rose-200">
                <p>{cameraErr}</p>
                <label className="mt-3 inline-flex cursor-pointer items-center gap-1.5 rounded-lg bg-slate-800 px-3 py-2 text-xs font-medium text-slate-100 hover:bg-slate-700">
                  <Upload className="h-3.5 w-3.5" />
                  Choose Image File Instead
                  <input
                    type="file"
                    accept="image/*"
                    className="hidden"
                    onChange={(e) => {
                      const f = e.target.files?.[0];
                      const target = cameraTarget;
                      stopLiveCamera();
                      if (f && target) void handleMediaFile(f, target);
                    }}
                  />
                </label>
              </div>
            ) : (
              <>
                <div className="overflow-hidden rounded-xl bg-black">
                  <video
                    ref={liveVideoRef}
                    autoPlay
                    playsInline
                    muted
                    className="max-h-72 w-full object-contain"
                  />
                </div>
                <p className="mt-2 text-[11px] text-slate-400">
                  Tip: Automatically applies the Center 60×160 pedestrian crop when captured (adjustable anytime).
                </p>
                <div className="mt-3 flex flex-wrap items-center justify-between gap-2">
                  <button
                    type="button"
                    onClick={toggleCameraFacing}
                    className="inline-flex items-center gap-1.5 rounded-xl bg-slate-800 px-3 py-2 text-xs font-medium text-slate-200 hover:bg-slate-700"
                  >
                    <RefreshCw className="h-3.5 w-3.5" />
                    Switch Camera
                  </button>
                  <button
                    type="button"
                    onClick={captureFromLiveCamera}
                    className="inline-flex items-center gap-1.5 rounded-xl bg-sky-500 px-4 py-2 text-xs font-semibold text-slate-950 hover:bg-sky-400"
                  >
                    <Camera className="h-3.5 w-3.5" />
                    Capture Photo
                  </button>
                </div>
              </>
            )}
          </div>
        </div>
      )}

      {/* Footer */}
      <footer className="mt-8 rounded-2xl border border-slate-800/80 bg-slate-900/40 p-4 text-xs leading-relaxed text-slate-400">
        <p className="font-semibold text-slate-200">
          Educational research model trained on CUHK03 (80.28% test accuracy). Save as a Free Mobile App ($0):
        </p>
        <ul className="mt-1.5 list-disc space-y-1 pl-4">
          <li>
            <strong>Android (Chrome):</strong> Tap menu (three dots) → <em>Add to Home screen / Install app</em>.
          </li>
          <li>
            <strong>iPhone (Safari):</strong> Tap <em>Share</em> → <em>Add to Home Screen</em>.
          </li>
          <li>
            <strong>100% Private &amp; Free:</strong> Photos and videos run locally in WebAssembly on the 2.35 MB INT8 ONNX model.
          </li>
        </ul>
      </footer>
    </main>
  );
}
