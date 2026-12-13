"use client";

import React, { useEffect, useMemo, useRef, useState } from "react";
import { ArrowLeftRight, RefreshCw } from "lucide-react";
import {
  computePsi,
  type EvalDataset,
  type HistoryEntry,
  type MediaSlot,
  REAL_GALLERY_PROBES,
  REAL_SAMPLE_PAIRS,
} from "@/data/reidArchitecture";
import { downloadPhotoComparisonPdf, downloadVideoScanPdf } from "@/lib/pdfReport";
import {
  CALIBRATED_PAIR_THRESHOLD,
  CALIBRATED_VIDEO_THRESHOLD,
  CROP_PRESETS,
  type CropPreset,
  extractPreprocessedTensor,
  extractPrimaryFaceEmbedding,
  getReIDSession,
  preloadExperimentalCIModels,
  preprocessImageSource,
  type ReIDPrediction,
  runPairInference,
  scanVideoForPerson,
  type VideoScanMatch,
} from "@/lib/reidInference";
import BottomEvaluationStrip from "./BottomEvaluationStrip";
import DatasetMetricsStrip from "./DatasetMetricsStrip";
import ImagePairUploader from "./ImagePairUploader";
import LiveCameraModal from "./LiveCameraModal";
import NeighborhoodDiffGrid from "./NeighborhoodDiffGrid";
import RankedGalleryPanel, { type GalleryCandidateItem } from "./RankedGalleryPanel";
import SimilarityScoreCard from "./SimilarityScoreCard";
import TopUtilityBar from "./TopUtilityBar";
import VideoSearchPanel from "./VideoSearchPanel";

interface BeforeInstallPromptEvent extends Event {
  prompt: () => Promise<void>;
  userChoice: Promise<{ outcome: "accepted" | "dismissed" }>;
}

const HISTORY_STORAGE_KEY = "abdullah_reid_history_v1";
const LEGACY_HISTORY_STORAGE_KEY = "ahmed_reid_history_v1";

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

export default function ReIDStudio() {
  const [dataset, setDataset] = useState<EvalDataset>("CUHK03");
  const [swapped, setSwapped] = useState(false);

  const [slotA, setSlotA] = useState<MediaSlot>(() => emptySlot("View 01"));
  const [slotB, setSlotB] = useState<MediaSlot>(() => emptySlot("Candidate 01"));
  const videoRefA = useRef<HTMLVideoElement | null>(null);
  const videoRefB = useRef<HTMLVideoElement | null>(null);

  const [targetSlot, setTargetSlot] = useState<MediaSlot>(() => emptySlot("Reference"));
  const targetVideoRef = useRef<HTMLVideoElement | null>(null);
  const [searchVideoUrl, setSearchVideoUrl] = useState<string | null>(null);
  const [stepSec, setStepSec] = useState<number>(1);
  const [matchThreshold, setMatchThreshold] = useState<number>(CALIBRATED_VIDEO_THRESHOLD);
  const [smartMultiCrop, setSmartMultiCrop] = useState<boolean>(true);
  const [scanning, setScanning] = useState<boolean>(false);
  const [scanProgress, setScanProgress] = useState<{ done: number; total: number } | null>(null);
  const [videoDuration, setVideoDuration] = useState<number>(0);
  const [videoScanNote, setVideoScanNote] = useState<string | null>(null);
  const [timeline, setTimeline] = useState<VideoScanMatch[]>([]);
  const searchVideoRef = useRef<HTMLVideoElement | null>(null);
  const scanAbortRef = useRef<AbortController | null>(null);

  const [modelState, setModelState] = useState<"idle" | "loading" | "ready" | "error">("idle");
  const [ciMode, setCiMode] = useState<boolean>(false);
  const [ciLoading, setCiLoading] = useState<boolean>(false);
  const [running, setRunning] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [result, setResult] = useState<
    (ReIDPrediction & { predictionId?: string; feedback?: boolean }) | null
  >(null);
  const [copied, setCopied] = useState(false);
  const [pdfBusy, setPdfBusy] = useState(false);
  const [history, setHistory] = useState<HistoryEntry[]>([]);
  const [installPrompt, setInstallPrompt] = useState<BeforeInstallPromptEvent | null>(null);
  const [isInstalled, setIsInstalled] = useState(false);

  const [cameraTarget, setCameraTarget] = useState<"A" | "B" | "target" | null>(null);
  const [cameraFacing, setCameraFacing] = useState<"user" | "environment">("environment");
  const [cameraErr, setCameraErr] = useState<string | null>(null);
  const liveVideoRef = useRef<HTMLVideoElement | null>(null);
  const liveStreamRef = useRef<MediaStream | null>(null);

  const [gallery, setGallery] = useState<GalleryCandidateItem[]>([]);
  const [selectedGalleryId, setSelectedGalleryId] = useState<string | null>(null);
  const [rankingBusy, setRankingBusy] = useState(false);

  const stopMediaStream = () => {
    if (liveStreamRef.current) {
      liveStreamRef.current.getTracks().forEach((t) => t.stop());
      liveStreamRef.current = null;
    }
  };

  const getSlotMeta = (which: "A" | "B" | "target") => ({
    setter: which === "A" ? setSlotA : which === "B" ? setSlotB : setTargetSlot,
    label: which === "A" ? "Probe Cam A" : which === "B" ? "Gallery Cam B" : "Target Person",
  });

  const scoreGallery = async (
    queryTensor: Float32Array,
    items: GalleryCandidateItem[],
    selectBest = false,
    queryFaceEmb?: Float32Array | null,
    useCiMode = ciMode
  ) => {
    if (items.length === 0) return;
    setRankingBusy(true);
    try {
      const scored = await Promise.all(
        items.map(async (item) => ({
          ...item,
          prediction: await runPairInference(
            queryTensor,
            item.tensorData,
            queryFaceEmb,
            item.faceEmb,
            useCiMode
          ),
        }))
      );
      scored.sort((a, b) => (b.prediction?.probSame ?? 0) - (a.prediction?.probSame ?? 0));
      setGallery(scored);
      const active =
        selectBest || !selectedGalleryId
          ? scored[0]
          : scored.find((s) => s.id === selectedGalleryId) ?? scored[0];
      if (active?.prediction) {
        setSelectedGalleryId(active.id);
        setSlotB({
          kind: "image",
          mediaUrl: active.imageUrl,
          snapshotUrl: active.imageUrl,
          crop: "full",
          preview60x160: active.preview60x160,
          tensorData: active.tensorData,
          faceEmb: active.faceEmb ?? null,
          capturedTimeSec: null,
          label: active.label,
        });
        setResult(active.prediction);
      }
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Gallery ranking failed");
    } finally {
      setRankingBusy(false);
    }
  };

  const initModel = () => {
    setModelState("loading");
    setErrorMsg(null);
    return getReIDSession()
      .then(() => {
        setModelState("ready");
        return true;
      })
      .catch((err) => {
        setModelState("error");
        setErrorMsg(err instanceof Error ? err.message : "Failed to load ONNX model");
        return false;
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
      const saved =
        localStorage.getItem(HISTORY_STORAGE_KEY) ?? localStorage.getItem(LEGACY_HISTORY_STORAGE_KEY);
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

    let cancelled = false;
    (async () => {
      const probes = REAL_GALLERY_PROBES;
      const [queryPre, ...candPres] = await Promise.all([
        preprocessImageSource(probes.queryUrl, CROP_PRESETS.full),
        ...probes.candidates.map((c) => preprocessImageSource(c.imageUrl, CROP_PRESETS.full)),
      ]);
      if (cancelled) return;

      const builtGallery: GalleryCandidateItem[] = probes.candidates.map((c, idx) => ({
        id: c.id,
        label: c.label,
        imageUrl: c.imageUrl,
        preview60x160: candPres[idx].previewDataUrl,
        tensorData: candPres[idx].tensorData,
        faceEmb: candPres[idx].faceEmb ?? null,
        prediction: null,
      }));
      setGallery(builtGallery);
      setSelectedGalleryId(builtGallery[0].id);
      setSlotA({
        kind: "image",
        mediaUrl: probes.queryUrl,
        snapshotUrl: probes.queryUrl,
        crop: "full",
        preview60x160: queryPre.previewDataUrl,
        tensorData: queryPre.tensorData,
        faceEmb: queryPre.faceEmb ?? null,
        capturedTimeSec: null,
        label: probes.queryLabel,
      });
      setSlotB({
        kind: "image",
        mediaUrl: builtGallery[0].imageUrl,
        snapshotUrl: builtGallery[0].imageUrl,
        crop: "full",
        preview60x160: builtGallery[0].preview60x160,
        tensorData: builtGallery[0].tensorData,
        faceEmb: builtGallery[0].faceEmb ?? null,
        capturedTimeSec: null,
        label: builtGallery[0].label,
      });

      const ok = await initModel();
      if (ok && !cancelled) {
        await scoreGallery(queryPre.tensorData, builtGallery, true, queryPre.faceEmb ?? null);
      }
    })();

    return () => {
      cancelled = true;
      window.removeEventListener("beforeinstallprompt", onBeforeInstall);
      window.removeEventListener("appinstalled", onAppInstalled);
      stopMediaStream();
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const stopLiveCamera = () => {
    stopMediaStream();
    setCameraTarget(null);
    setCameraErr(null);
  };

  const startLiveStream = async (facing: "user" | "environment") => {
    setCameraErr(null);
    stopMediaStream();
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
    } catch {}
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
      faceEmb: pre.faceEmb ?? null,
      capturedTimeSec: null,
      label,
    });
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
    const { setter, label } = getSlotMeta(which);
    await updateSlotImage(dataUrl, "center", setter, label);
  };

  const handleMediaFile = async (file: File | undefined, which: "A" | "B" | "target") => {
    if (!file) return;
    setErrorMsg(null);
    if (which !== "target") setResult(null);

    const url = URL.createObjectURL(file);
    const { setter, label } = getSlotMeta(which);
    if (file.type.startsWith("video/")) {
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
      await updateSlotImage(url, "full", setter, file.name.replace(/\.[^.]+$/, "").slice(0, 18) || label);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Could not process selected media");
    }
  };

  const grabVideoSnapshotUrl = (videoEl: HTMLVideoElement): string | null => {
    try {
      const c = document.createElement("canvas");
      c.width = Math.min(480, videoEl.videoWidth || 320);
      c.height = Math.round(
        (c.width * (videoEl.videoHeight || 240)) / Math.max(1, videoEl.videoWidth || 320)
      );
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
      const faceEmb = await extractPrimaryFaceEmbedding(videoEl, CROP_PRESETS[crop]);
      setter((prev) => ({
        ...prev,
        crop,
        snapshotUrl: snap,
        preview60x160: pre.previewDataUrl,
        tensorData: pre.tensorData,
        faceEmb,
        capturedTimeSec: Number(videoEl.currentTime.toFixed(1)),
      }));
    } else {
      setter((prev) => ({ ...prev, crop }));
    }
  };

  const captureVideoSlotFrame = async (
    slot: MediaSlot,
    setter: React.Dispatch<React.SetStateAction<MediaSlot>>,
    videoEl: HTMLVideoElement | null
  ) => {
    if (!videoEl || !videoEl.videoWidth) {
      setErrorMsg("Wait for video metadata to load before capturing a frame.");
      return;
    }
    setErrorMsg(null);
    if (setter !== setTargetSlot) setResult(null);
    try {
      const pre = extractPreprocessedTensor(videoEl, CROP_PRESETS[slot.crop]);
      const snap = grabVideoSnapshotUrl(videoEl);
      const faceEmb = await extractPrimaryFaceEmbedding(videoEl, CROP_PRESETS[slot.crop]);
      setter((prev) => ({
        ...prev,
        snapshotUrl: snap,
        preview60x160: pre.previewDataUrl,
        tensorData: pre.tensorData,
        faceEmb,
        capturedTimeSec: Number(videoEl.currentTime.toFixed(1)),
      }));
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Frame capture failed");
    }
  };

  const loadSampleCompare = async (kind: "same" | "different") => {
    setErrorMsg(null);
    setResult(null);
    const pair = REAL_SAMPLE_PAIRS[kind];
    await Promise.all([
      updateSlotImage(pair.urlA, "full", setSlotA, pair.labelA),
      updateSlotImage(pair.urlB, "full", setSlotB, pair.labelB),
    ]);
  };

  const handleToggleCiMode = async (enabled: boolean) => {
    setErrorMsg(null);
    if (enabled) {
      setCiLoading(true);
      try {
        await preloadExperimentalCIModels();
        setCiMode(true);
        if (slotA.tensorData && gallery.length > 0 && modelState === "ready") {
          void scoreGallery(slotA.tensorData, gallery, false, slotA.faceEmb, true);
        }
      } catch (err) {
        setCiMode(false);
        setErrorMsg(err instanceof Error ? err.message : "Failed to load experimental CI models");
      } finally {
        setCiLoading(false);
      }
    } else {
      setCiMode(false);
      if (slotA.tensorData && gallery.length > 0 && modelState === "ready") {
        void scoreGallery(slotA.tensorData, gallery, false, slotA.faceEmb, false);
      }
    }
  };

  const comparePair = async () => {
    if (!slotA.tensorData || !slotB.tensorData) {
      setErrorMsg("Please select both Probe (Cam A) and Candidate (Cam B) before running query.");
      return;
    }
    setRunning(true);
    setErrorMsg(null);
    setResult(null);
    try {
      const left = swapped ? slotB : slotA;
      const right = swapped ? slotA : slotB;
      const [faceA, faceB] = await Promise.all([
        left.faceEmb !== undefined
          ? left.faceEmb
          : left.snapshotUrl
          ? extractPrimaryFaceEmbedding(left.snapshotUrl, CROP_PRESETS[left.crop])
          : null,
        right.faceEmb !== undefined
          ? right.faceEmb
          : right.snapshotUrl
          ? extractPrimaryFaceEmbedding(right.snapshotUrl, CROP_PRESETS[right.crop])
          : null,
      ]);
      const pred = await runPairInference(left.tensorData!, right.tensorData!, faceA, faceB, ciMode);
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

  const handleSelectGalleryCandidate = async (item: GalleryCandidateItem) => {
    setSelectedGalleryId(item.id);
    setErrorMsg(null);
    setSlotB({
      kind: "image",
      mediaUrl: item.imageUrl,
      snapshotUrl: item.imageUrl,
      crop: "full",
      preview60x160: item.preview60x160,
      tensorData: item.tensorData,
      faceEmb: item.faceEmb ?? null,
      capturedTimeSec: null,
      label: item.label,
    });
    if (slotA.tensorData && modelState === "ready") {
      setRunning(true);
      try {
        const pred = await runPairInference(
          swapped ? item.tensorData : slotA.tensorData,
          swapped ? slotA.tensorData : item.tensorData,
          swapped ? item.faceEmb : slotA.faceEmb,
          swapped ? slotA.faceEmb : item.faceEmb,
          ciMode
        );
        setResult(pred);
      } catch (err) {
        setErrorMsg(err instanceof Error ? err.message : "Inference failed");
      } finally {
        setRunning(false);
      }
    } else if (item.prediction) {
      setResult(item.prediction);
    }
  };

  const handleAddGalleryPhotos = async (files: FileList | null) => {
    if (!files || files.length === 0) return;
    setErrorMsg(null);
    try {
      const newItems: GalleryCandidateItem[] = await Promise.all(
        Array.from(files).map(async (f, i) => {
          const url = URL.createObjectURL(f);
          const pre = await preprocessImageSource(url, CROP_PRESETS.full);
          return {
            id: `cand_up_${Date.now()}_${i}`,
            label: f.name.replace(/\.[^.]+$/, "").slice(0, 18),
            imageUrl: url,
            preview60x160: pre.previewDataUrl,
            tensorData: pre.tensorData,
            faceEmb: pre.faceEmb ?? null,
            prediction: null,
          };
        })
      );
      const next = [...gallery, ...newItems];
      setGallery(next);
      if (slotA.tensorData && modelState === "ready") {
        await scoreGallery(slotA.tensorData, next, false, slotA.faceEmb);
      }
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Could not add gallery photo");
    }
  };

  const handleSelectSearchVideoFile = (file: File | undefined) => {
    if (!file) return;
    setErrorMsg(null);
    setTimeline([]);
    setVideoDuration(0);
    setVideoScanNote(null);

    const maxBytes = 250 * 1024 * 1024;
    if (file.size > maxBytes) {
      setErrorMsg("Video exceeds 250 MB browser memory limit. Trim or compress the clip before scanning.");
      return;
    }
    const validMime =
      file.type.startsWith("video/") || /\.(mp4|webm|mov|m4v)$/i.test(file.name);
    if (!validMime) {
      setErrorMsg("Unsupported video format. Upload an MP4 (H.264), WebM, or MOV file.");
      return;
    }
    if (searchVideoUrl && searchVideoUrl.startsWith("blob:")) {
      URL.revokeObjectURL(searchVideoUrl);
    }
    setSearchVideoUrl(URL.createObjectURL(file));
  };

  const startVideoScan = async () => {
    if (!targetSlot.tensorData || !searchVideoUrl) {
      setErrorMsg("Please provide both a Target Query Person and a Search Video.");
      return;
    }
    setScanning(true);
    setErrorMsg(null);
    setVideoScanNote(null);
    setTimeline([]);
    setScanProgress({ done: 0, total: 1 });

    const ctrl = new AbortController();
    scanAbortRef.current = ctrl;
    const tStart = performance.now();
    try {
      const out = await scanVideoForPerson({
        videoUrl: searchVideoUrl,
        targetTensor: targetSlot.tensorData,
        targetFaceEmb: targetSlot.faceEmb,
        targetSnapshotUrl: targetSlot.snapshotUrl,
        targetCrop: CROP_PRESETS[targetSlot.crop],
        stepSec,
        smartMultiCrop,
        ciMode,
        onProgress: (done, total) => setScanProgress({ done, total }),
        signal: ctrl.signal,
      });
      setModelState("ready");
      setVideoDuration(out.duration);
      setTimeline(out.timeline);
      if (out.capped) {
        setVideoScanNote(
          `Clip duration ${out.duration.toFixed(1)}s exceeded sample cap: auto-sampled ${out.timeline.length} frames every ${out.effectiveStepSec}s.`
        );
      } else {
        setVideoScanNote(
          `Sampled ${out.timeline.length} frames across ${out.duration.toFixed(1)}s at ${out.effectiveStepSec}s interval.`
        );
      }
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
    const txt = `Abdullah Re-ID Result: ${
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
    const left = swapped ? slotB : slotA;
    const right = swapped ? slotA : slotB;
    try {
      await downloadPhotoComparisonPdf({
        slotALabel: left.label,
        slotAImageUrl: left.snapshotUrl,
        slotACropUrl: left.preview60x160,
        slotACropPreset: left.crop,
        slotBLabel: right.label,
        slotBImageUrl: right.snapshotUrl,
        slotBCropUrl: right.preview60x160,
        slotBCropPreset: right.crop,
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
        matchThreshold,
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

  const monitorStats = useMemo(() => {
    const total = history.length;
    const sameRate =
      total > 0 ? history.filter((h) => h.probSame >= CALIBRATED_PAIR_THRESHOLD).length / total : null;
    const avgMs =
      total > 0
        ? Math.round(history.reduce((s, h) => s + h.inferenceMs, 0) / total)
        : null;
    const psiInfo = computePsi(history.map((h) => h.probSame));
    return { total, sameRate, avgMs, psiInfo };
  }, [history]);

  const leftView = swapped ? slotB : slotA;
  const rightView = swapped ? slotA : slotB;
  const leftRef = swapped ? videoRefB : videoRefA;
  const rightRef = swapped ? videoRefA : videoRefB;
  const leftKey: "A" | "B" = swapped ? "B" : "A";
  const rightKey: "A" | "B" = swapped ? "A" : "B";
  const setLeftSlot = swapped ? setSlotB : setSlotA;
  const setRightSlot = swapped ? setSlotA : setSlotB;

  const isCloseCall =
    result !== null &&
    !result.isSamePerson &&
    result.probSame >= 0.5 &&
    result.probSame < CALIBRATED_PAIR_THRESHOLD;
  const topVerdictText = !result
    ? "READY"
    : isCloseCall
    ? "CLOSE CALL"
    : result.isSamePerson
    ? "TRUE POSITIVE"
    : "TRUE NEGATIVE";
  const topVerdictClass = !result
    ? "border-outline-variant bg-surface-container text-on-surface-variant"
    : isCloseCall
    ? "border-secondary bg-secondary-container text-on-secondary-container"
    : result.isSamePerson
    ? "border-success bg-success-container text-on-success-container"
    : "border-error bg-error-container text-on-error-container";

  return (
    <div className="flex min-h-screen flex-col">
      <TopUtilityBar
        dataset={dataset}
        onSelectDataset={setDataset}
        modelState={modelState}
        onRetryModel={initModel}
        ciMode={ciMode}
        ciLoading={ciLoading}
        onToggleCiMode={(enabled) => void handleToggleCiMode(enabled)}
        onRunQuery={comparePair}
        running={running}
        canRunQuery={Boolean(slotA.tensorData && slotB.tensorData && modelState === "ready")}
        showInstall={Boolean(installPrompt && !isInstalled)}
        onInstallApp={triggerInstall}
      />

      <main className="mx-auto flex w-full max-w-7xl flex-1 flex-col gap-6 px-4 py-6 sm:px-6">
        {errorMsg && (
          <div
            role="alert"
            className="flex flex-wrap items-center justify-between gap-2 rounded border border-error/40 bg-error-container px-4 py-3 text-xs text-on-error-container sm:text-sm"
          >
            <span>{errorMsg}</span>
            <button
              type="button"
              onClick={() => (modelState === "error" ? initModel() : setErrorMsg(null))}
              className="rounded-sm border border-error/40 bg-surface-lowest px-3 py-1 font-mono text-xs font-medium text-on-error-container"
            >
              {modelState === "error" ? "Retry Model Load" : "Dismiss"}
            </button>
          </div>
        )}

        <DatasetMetricsStrip
          dataset={dataset}
          totalRuns={monitorStats.total}
          psiStatus={monitorStats.psiInfo.status}
        />

        {/* Video Portion & Camera Feed */}
        <VideoSearchPanel
          targetSlot={targetSlot}
          targetVideoRef={targetVideoRef}
          searchVideoRef={searchVideoRef}
          searchVideoUrl={searchVideoUrl}
          stepSec={stepSec}
          matchThreshold={matchThreshold}
          smartMultiCrop={smartMultiCrop}
          ciMode={ciMode}
          scanning={scanning}
          scanProgress={scanProgress}
          videoDuration={videoDuration}
          videoScanNote={videoScanNote}
          timeline={timeline}
          pdfBusy={pdfBusy}
          modelReady={modelState === "ready"}
          onSelectTargetFile={(f) => handleMediaFile(f, "target")}
          onOpenTargetCamera={() => openLiveCamera("target")}
          onChangeTargetCrop={(preset) =>
            handleCropChange(preset, targetSlot, setTargetSlot, targetVideoRef.current)
          }
          onGrabTargetFrame={() =>
            captureVideoSlotFrame(targetSlot, setTargetSlot, targetVideoRef.current)
          }
          onSelectSearchVideo={handleSelectSearchVideoFile}
          onChangeStepSec={setStepSec}
          onChangeMatchThreshold={setMatchThreshold}
          onToggleMultiCrop={setSmartMultiCrop}
          onStartScan={startVideoScan}
          onStopScan={() => scanAbortRef.current?.abort()}
          onSeekVideo={seekSearchVideo}
          onDownloadPdf={handleDownloadVideoPdf}
        />

        {/* Split-Stage Inspector: Cross-View Pair Comparison (8 cols) + Top-K Gallery Ranking (4 cols) */}
        <section
          aria-label="Cross-camera pair inspector"
          className="grid grid-cols-1 items-stretch gap-6 lg:grid-cols-12"
        >
          <div className="flex flex-col gap-4 lg:col-span-8">
            <article className="flex flex-col gap-5 rounded border border-outline-variant bg-surface-lowest p-5 sm:p-6">
              <div className="flex flex-wrap items-center justify-between gap-2 border-b border-outline-variant pb-3">
                <div className="flex items-center gap-2">
                  <span
                    role="status"
                    aria-label="Pair active"
                    className="inline-block h-2 w-2 rounded-full bg-primary"
                  />
                  <h2 className="font-headline text-xl font-semibold text-on-surface">
                    Cross-View Pair Comparison
                  </h2>
                </div>

                <div className="flex flex-wrap items-center gap-2">
                  <span
                    role="status"
                    className={`inline-flex items-center rounded-sm border px-2 py-0.5 font-mono text-xs ${topVerdictClass}`}
                  >
                    {topVerdictText}
                  </span>
                  <span className="font-mono text-xl font-semibold text-primary tabular-nums">
                    {result ? `${(result.probSame * 100).toFixed(1)}%` : "—"}
                  </span>
                </div>
              </div>

              <div className="flex flex-wrap items-center gap-2">
                <button
                  type="button"
                  onClick={() => loadSampleCompare("same")}
                  className="cursor-pointer rounded-sm border border-outline-variant bg-surface-low px-2.5 py-1 font-mono text-xs text-on-surface transition-colors duration-100 hover:border-primary"
                >
                  Sample Same
                </button>
                <button
                  type="button"
                  onClick={() => loadSampleCompare("different")}
                  className="cursor-pointer rounded-sm border border-outline-variant bg-surface-low px-2.5 py-1 font-mono text-xs text-on-surface transition-colors duration-100 hover:border-primary"
                >
                  Sample Diff
                </button>
                <button
                  type="button"
                  onClick={() => setSwapped((p) => !p)}
                  className="inline-flex cursor-pointer items-center gap-1 rounded-sm border border-outline-variant bg-surface-low px-2.5 py-1 font-mono text-xs text-on-surface transition-colors duration-100 hover:border-primary"
                >
                  <ArrowLeftRight className="h-3 w-3 text-primary" />
                  Swap Views
                </button>
                <button
                  type="button"
                  onClick={() => {
                    setSlotA(emptySlot("View 01"));
                    setSlotB(emptySlot("Candidate 01"));
                    setSelectedGalleryId(null);
                    setSwapped(false);
                    setResult(null);
                    setErrorMsg(null);
                  }}
                  className="ml-auto inline-flex cursor-pointer items-center gap-1 rounded-sm border border-outline-variant bg-surface-low px-2.5 py-1 font-mono text-xs text-on-surface-variant transition-colors duration-100 hover:border-primary hover:text-on-surface"
                >
                  <RefreshCw className="h-3 w-3" />
                  Reset
                </button>
              </div>

              <div className="grid grid-cols-1 items-center gap-4 md:grid-cols-11">
                <div className="md:col-span-4">
                  <ImagePairUploader
                    slot={leftView}
                    headerTag={swapped ? "GALLERY · CAM-B" : "PROBE · CAM-A"}
                    footerTag={swapped ? "Swapped B" : "View 01"}
                    highlighted={swapped}
                    videoRef={leftRef}
                    onSelectFile={(f) => handleMediaFile(f, leftKey)}
                    onOpenCamera={() => openLiveCamera(leftKey)}
                    onChangeCrop={(preset) =>
                      handleCropChange(preset, leftView, setLeftSlot, leftRef.current)
                    }
                    onGrabVideoFrame={() =>
                      captureVideoSlotFrame(leftView, setLeftSlot, leftRef.current)
                    }
                  />
                </div>

                <div className="flex flex-col items-center justify-center gap-2 md:col-span-3">
                  <NeighborhoodDiffGrid
                    probSame={result ? result.probSame : null}
                    swapped={swapped}
                  />
                </div>

                <div className="md:col-span-4">
                  <ImagePairUploader
                    slot={rightView}
                    headerTag={swapped ? "PROBE · CAM-A" : "GALLERY · CAM-B"}
                    footerTag={swapped ? "View 01" : "Candidate"}
                    highlighted={!swapped}
                    videoRef={rightRef}
                    onSelectFile={(f) => handleMediaFile(f, rightKey)}
                    onOpenCamera={() => openLiveCamera(rightKey)}
                    onChangeCrop={(preset) =>
                      handleCropChange(preset, rightView, setRightSlot, rightRef.current)
                    }
                    onGrabVideoFrame={() =>
                      captureVideoSlotFrame(rightView, setRightSlot, rightRef.current)
                    }
                  />
                </div>
              </div>

              <SimilarityScoreCard
                running={running}
                result={result}
                copied={copied}
                pdfBusy={pdfBusy}
                onCopy={copyResultText}
                onDownloadPdf={handleDownloadPhotoPdf}
                onFeedback={sendFeedback}
              />

              {history.length > 0 && (
                <div className="border-t border-outline-variant pt-3">
                  <div className="mb-2 font-mono text-[11px] text-on-surface-variant">
                    RECENT COMPARISONS (LAST 5)
                  </div>
                  <div className="grid grid-cols-2 gap-2 sm:grid-cols-5">
                    {history.slice(0, 5).map((h) => (
                      <div
                        key={h.id}
                        className="rounded-sm border border-outline-variant bg-surface-low p-2 font-mono text-xs tabular-nums"
                      >
                        <div className="flex items-center justify-between font-semibold">
                          <span className={h.probSame >= 0.5 ? "text-success" : "text-error"}>
                            {h.probSame >= 0.5 ? "SAME" : "DIFF"}
                          </span>
                          <span className="text-on-surface">{(h.probSame * 100).toFixed(0)}%</span>
                        </div>
                        <div className="mt-0.5 text-[10px] text-on-surface-variant">
                          {h.mode.replace("_", " ")} · {h.inferenceMs.toFixed(0)}ms
                        </div>
                      </div>
                    ))}
                  </div>
                </div>
              )}

            </article>
          </div>

          <RankedGalleryPanel
            candidates={gallery}
            selectedId={selectedGalleryId}
            rankingBusy={rankingBusy}
            canRank={Boolean(slotA.tensorData && modelState === "ready")}
            onSelectCandidate={handleSelectGalleryCandidate}
            onRankAll={() => {
              if (slotA.tensorData) void scoreGallery(slotA.tensorData, gallery, false, slotA.faceEmb);
            }}
            onAddPhotos={handleAddGalleryPhotos}
          />
        </section>

        <BottomEvaluationStrip monitorStats={monitorStats} />
      </main>

      {cameraTarget && (
        <LiveCameraModal
          targetLabel={
            cameraTarget === "target"
              ? "Target Person"
              : cameraTarget === "A"
              ? "Probe · Cam A"
              : "Gallery · Cam B"
          }
          cameraErr={cameraErr}
          liveVideoRef={liveVideoRef}
          onClose={stopLiveCamera}
          onToggleFacing={toggleCameraFacing}
          onCapture={captureFromLiveCamera}
          onFallbackFile={(f) => {
            const target = cameraTarget;
            stopLiveCamera();
            if (f && target) void handleMediaFile(f, target);
          }}
        />
      )}

      <footer className="border-t border-outline-variant bg-surface-lowest">
        <div className="mx-auto flex max-w-7xl flex-wrap items-center justify-between gap-2 px-4 py-4 font-mono text-xs text-on-surface-variant sm:px-6">
          <span>Abdullah Re-ID Lab · MobileNetV3-Part5 · Calibrated Precision: 99.18% Photo / 99.28% Video (Baseline 0.50: 92.30% acc)</span>
          <span>100% on-device WebAssembly · Install free PWA on Android Chrome / iOS Safari</span>
        </div>
      </footer>
    </div>
  );
}
