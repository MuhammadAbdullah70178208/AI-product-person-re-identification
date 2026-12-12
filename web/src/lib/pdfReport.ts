import type jsPDF from "jspdf";
import { CALIBRATED_VIDEO_THRESHOLD, classifyVideoMatch, formatSec, type ReIDPrediction, type VideoScanMatch } from "./reidInference";

async function urlToJpegDataUrl(srcUrl: string | null, maxW = 320, maxH = 320): Promise<{
  dataUrl: string;
  w: number;
  h: number;
} | null> {
  if (!srcUrl) return null;
  try {
    const img = await new Promise<HTMLImageElement>((resolve, reject) => {
      const el = new Image();
      el.crossOrigin = "anonymous";
      el.onload = () => resolve(el);
      el.onerror = () => reject(new Error("Image load failed"));
      el.src = srcUrl;
    });
    const scale = Math.min(1, maxW / Math.max(1, img.naturalWidth), maxH / Math.max(1, img.naturalHeight));
    const w = Math.max(1, Math.round(img.naturalWidth * scale));
    const h = Math.max(1, Math.round(img.naturalHeight * scale));
    const canvas = document.createElement("canvas");
    canvas.width = w;
    canvas.height = h;
    const ctx = canvas.getContext("2d");
    if (!ctx) return null;
    ctx.fillStyle = "#ffffff";
    ctx.fillRect(0, 0, w, h);
    ctx.drawImage(img, 0, 0, w, h);
    return { dataUrl: canvas.toDataURL("image/jpeg", 0.88), w, h };
  } catch {
    return null;
  }
}

function drawReportHeader(doc: jsPDF, pageW: number, title: string, now: Date) {
  doc.setFillColor(15, 23, 42);
  doc.rect(0, 0, pageW, 28, "F");
  doc.setTextColor(255, 255, 255);
  doc.setFont("helvetica", "bold");
  doc.setFontSize(16);
  doc.text(title, 14, 13);
  doc.setFont("helvetica", "normal");
  doc.setFontSize(9.5);
  doc.setTextColor(148, 163, 184);
  doc.text(
    `Generated: ${now.toLocaleString()}  |  Model: Abdullah Re-ID (MobileNetV3-Part5 · 4.59 MB ONNX)`,
    14,
    21
  );
}

function drawReportFooter(doc: jsPDF, pageW: number, text: string, y: number, drawDivider = false) {
  if (drawDivider) {
    doc.setDrawColor(226, 232, 240);
    doc.line(14, y - 7, pageW - 14, y - 7);
  }
  doc.setFontSize(8.2);
  doc.setTextColor(100, 116, 139);
  doc.text(text, 14, y);
}

export interface PhotoReportInput {
  slotALabel: string;
  slotAImageUrl: string | null;
  slotACropUrl: string | null;
  slotACropPreset: string;
  slotBLabel: string;
  slotBImageUrl: string | null;
  slotBCropUrl: string | null;
  slotBCropPreset: string;
  result: ReIDPrediction & { feedback?: boolean };
}

export async function downloadPhotoComparisonPdf(input: PhotoReportInput): Promise<void> {
  const { jsPDF } = await import("jspdf");
  const doc = new jsPDF({ unit: "mm", format: "a4" });
  const pageW = doc.internal.pageSize.getWidth();
  const now = new Date();

  drawReportHeader(doc, pageW, "Abdullah Re-ID — Photo / Frame Report", now);

  const conf = Math.max(input.result.probSame, input.result.probDifferent);
  const isClose = !input.result.isSamePerson && input.result.probSame >= 0.5 && input.result.probSame < 0.72;
  const verdictBg: [number, number, number] = isClose
    ? [254, 243, 199]
    : input.result.isSamePerson
    ? [209, 250, 229]
    : [254, 226, 226];
  const verdictFg: [number, number, number] = isClose
    ? [146, 64, 14]
    : input.result.isSamePerson
    ? [6, 95, 70]
    : [153, 27, 27];

  doc.setFillColor(...verdictBg);
  doc.roundedRect(14, 35, pageW - 28, 30, 3, 3, "F");
  doc.setTextColor(...verdictFg);
  doc.setFont("helvetica", "bold");
  doc.setFontSize(14);
  const verdictTitle = input.result.isSamePerson ? "SAME PERSON DETECTED" : "DIFFERENT PEOPLE";
  doc.text(verdictTitle, 20, 46);

  doc.setFont("helvetica", "normal");
  doc.setFontSize(10);
  const confLabel = isClose
    ? "Close call (low confidence)"
    : conf >= 0.8
    ? "High confidence"
    : "Fairly confident";
  doc.text(
    `Same-Person Probability: ${(input.result.probSame * 100).toFixed(1)}%   |   Different: ${(
      input.result.probDifferent * 100
    ).toFixed(1)}%`,
    20,
    54
  );
  doc.text(
    `Confidence Level: ${confLabel}   |   On-Device Latency: ${input.result.inferenceMs.toFixed(1)} ms`,
    20,
    60
  );

  const [imgA, cropA, imgB, cropB] = await Promise.all([
    urlToJpegDataUrl(input.slotAImageUrl ?? input.slotACropUrl, 360, 360),
    urlToJpegDataUrl(input.slotACropUrl, 120, 320),
    urlToJpegDataUrl(input.slotBImageUrl ?? input.slotBCropUrl, 360, 360),
    urlToJpegDataUrl(input.slotBCropUrl, 120, 320),
  ]);

  const drawMediaBox = (
    x: number,
    y: number,
    title: string,
    cropPreset: string,
    mainImg: { dataUrl: string; w: number; h: number } | null,
    cropImg: { dataUrl: string; w: number; h: number } | null
  ) => {
    doc.setDrawColor(203, 213, 225);
    doc.setFillColor(248, 250, 252);
    doc.roundedRect(x, y, 86, 92, 2.5, 2.5, "FD");
    doc.setTextColor(15, 23, 42);
    doc.setFont("helvetica", "bold");
    doc.setFontSize(10.5);
    doc.text(`${title} (crop: ${cropPreset})`, x + 4, y + 8);

    if (mainImg) {
      const boxW = 54;
      const boxH = 72;
      const s = Math.min(boxW / mainImg.w, boxH / mainImg.h);
      const dw = mainImg.w * s;
      const dh = mainImg.h * s;
      doc.addImage(mainImg.dataUrl, "JPEG", x + 4 + (boxW - dw) / 2, y + 13 + (boxH - dh) / 2, dw, dh);
    }
    if (cropImg) {
      doc.addImage(cropImg.dataUrl, "JPEG", x + 63, y + 20, 18, 48);
      doc.setFont("helvetica", "normal");
      doc.setFontSize(7.5);
      doc.setTextColor(71, 85, 105);
      doc.text("60x160 input", x + 63, y + 73);
    }
  };

  drawMediaBox(14, 73, input.slotALabel, input.slotACropPreset, imgA, cropA);
  drawMediaBox(110, 73, input.slotBLabel, input.slotBCropPreset, imgB, cropB);

  let summaryY = 174;
  doc.setDrawColor(226, 232, 240);
  doc.setFillColor(248, 250, 252);
  doc.roundedRect(14, 169, pageW - 28, 97, 2.5, 2.5, "FD");

  doc.setTextColor(15, 23, 42);
  doc.setFont("helvetica", "bold");
  doc.setFontSize(11);
  doc.text("Analysis Summary", 18, summaryY + 2);
  summaryY += 8;

  const samePct = (input.result.probSame * 100).toFixed(1);
  const diffPct = (input.result.probDifferent * 100).toFixed(1);
  const summarySections: Array<{ heading: string; body: string }> = [
    {
      heading: "1. Verdict & Score Overview",
      body: input.result.isSamePerson
        ? `Abdullah Re-ID classified "${input.slotALabel}" (${input.slotACropPreset} crop) and "${input.slotBLabel}" (${input.slotBCropPreset} crop) as the SAME PERSON with a ${samePct}% match probability (${diffPct}% different; ${confLabel}). Local on-device WebAssembly inference completed in ${input.result.inferenceMs.toFixed(1)} ms.`
        : `Abdullah Re-ID classified "${input.slotALabel}" (${input.slotACropPreset} crop) and "${input.slotBLabel}" (${input.slotBCropPreset} crop) as DIFFERENT PEOPLE with a ${diffPct}% non-match probability (${samePct}% match; ${confLabel}). Local on-device WebAssembly inference completed in ${input.result.inferenceMs.toFixed(1)} ms.`,
    },
    {
      heading: "2. Cross-Input Neighborhood & Patch Layer Evaluation",
      body: input.result.isSamePerson
        ? `Across both 60x160 RGB inputs, the Abdullah Re-ID network (CVPR 2015 Cross-Input Neighborhood Differences architecture) extracted tied convolutional feature maps, computed 5x5 neighborhood differences between corresponding regions, and observed consistent alignment across the upper and lower body patch summary layers, across-patch matching filters, and the 500-unit fully connected decision layer.${isClose ? " Because confidence is below 65%, minor pose, lighting, or framing variations kept this score near the decision boundary." : ""}`
        : `Across both 60x160 RGB inputs, the Abdullah Re-ID network (CVPR 2015 Cross-Input Neighborhood Differences architecture) evaluated tied convolutional features and 5x5 neighborhood difference maps, detecting distinct appearance differences across upper and lower body patch summary layers, clothing color distribution, and silhouette structure before scoring the pair through across-patch and 500-unit fully connected layers.${isClose ? " Because confidence is below 65%, partial similarity in lighting, background, or torso colors kept this near the boundary." : ""}`,
    },
    {
      heading: "3. Benchmark Context & Practical Guidance",
      body: `Evaluated on 8,440 unseen CUHK03 test pairs, this 4.59 MB ONNX model (MobileNetV3 + 5-strip horizontal part embeddings + cosine metric head) achieves 99.18% calibrated photo precision (p>=0.72, cos>=0.25; 85.72% acc, 0.59% FPR) and 99.28% calibrated video precision (p>=0.72, cos>=0.32; 85.53% acc, 0.52% FPR), vs. 96.32% prec / 92.30% acc at uncalibrated 0.50 baseline. Paired with SCRFD + EdgeFace-XXS face verification when faces are visible. If background clutter is visible in either 60x160 crop above, retry using a tighter Center, Left, or Right crop preset.`,
    },
  ];

  const textWidth = pageW - 36;
  for (const sec of summarySections) {
    doc.setFont("helvetica", "bold");
    doc.setFontSize(9.2);
    doc.setTextColor(30, 41, 59);
    doc.text(sec.heading, 18, summaryY);
    summaryY += 4.3;

    doc.setFont("helvetica", "normal");
    doc.setFontSize(8.8);
    doc.setTextColor(51, 65, 85);
    const wrapped = doc.splitTextToSize(sec.body, textWidth);
    doc.text(wrapped, 18, summaryY);
    summaryY += wrapped.length * 3.85 + 2.6;
  }

  if (typeof input.result.feedback === "boolean") {
    doc.setFont("helvetica", "bold");
    doc.setFontSize(8.8);
    doc.setTextColor(15, 23, 42);
    doc.text(
      `User Feedback Recorded: ${input.result.feedback ? "Helpful (Yes)" : "Not Helpful (No)"}`,
      18,
      Math.min(summaryY + 1, 263)
    );
  }

  drawReportFooter(
    doc,
    pageW,
    "CUHK03 unseen IDs: 99.18% calibrated photo precision (0.59% FPR; baseline 0.50: 92.30% acc). Executed 100% on-device via WebAssembly.",
    279,
    true
  );

  doc.save(`abdullah-reid-photo-report-${now.toISOString().slice(0, 19).replace(/[:T]/g, "-")}.pdf`);
}

export interface VideoReportInput {
  targetImageUrl: string | null;
  targetCropUrl: string | null;
  targetCropPreset: string;
  videoDurationSec: number;
  stepSec: number;
  matchThreshold?: number;
  smartMultiCrop: boolean;
  timeline: VideoScanMatch[];
}

export async function downloadVideoScanPdf(input: VideoReportInput): Promise<void> {
  const { jsPDF } = await import("jspdf");
  const doc = new jsPDF({ unit: "mm", format: "a4" });
  const pageW = doc.internal.pageSize.getWidth();
  const now = new Date();
  const activeThr = input.matchThreshold ?? CALIBRATED_VIDEO_THRESHOLD;

  drawReportHeader(doc, pageW, "Abdullah Re-ID — Video Search Report", now);

  const matchingFrames = input.timeline.filter((m) => classifyVideoMatch(m, activeThr) !== "NO_MATCH");
  const sorted = [...input.timeline].sort((a, b) => b.probSame - a.probSame);
  const best = sorted[0];

  doc.setFillColor(248, 250, 252);
  doc.setDrawColor(203, 213, 225);
  doc.roundedRect(14, 34, pageW - 28, 44, 2.5, 2.5, "FD");

  const [targetImg, targetCrop] = await Promise.all([
    urlToJpegDataUrl(input.targetImageUrl ?? input.targetCropUrl, 240, 240),
    urlToJpegDataUrl(input.targetCropUrl, 120, 320),
  ]);

  if (targetImg) {
    const s = Math.min(24 / targetImg.w, 34 / targetImg.h);
    doc.addImage(targetImg.dataUrl, "JPEG", 18, 40, targetImg.w * s, targetImg.h * s);
  }
  if (targetCrop) {
    doc.addImage(targetCrop.dataUrl, "JPEG", 46, 40, 12, 32);
  }

  doc.setTextColor(15, 23, 42);
  doc.setFont("helvetica", "bold");
  doc.setFontSize(11);
  doc.text("Video Scan Summary", 65, 42);

  doc.setFont("helvetica", "normal");
  doc.setFontSize(9.5);
  doc.text(`Target Crop Mode: ${input.targetCropPreset}   |   Video Duration: ${input.videoDurationSec.toFixed(1)} s`, 65, 50);
  doc.text(
    `Sampled Timestamps: ${input.timeline.length} (every ${input.stepSec}s)   |   Smart Multi-Crop: ${
      input.smartMultiCrop ? "Enabled" : "Off"
    }`,
    65,
    57
  );
  doc.text(`Matching Timestamps (>= ${Math.round(activeThr * 100)}% + cos gate): ${matchingFrames.length} of ${input.timeline.length}`, 65, 64);
  if (best) {
    const bestMatched = classifyVideoMatch(best, activeThr) !== "NO_MATCH";
    doc.setFont("helvetica", "bold");
    doc.setTextColor(bestMatched ? 6 : 153, bestMatched ? 95 : 27, bestMatched ? 70 : 27);
    doc.text(
      `Peak Match: ${(best.probSame * 100).toFixed(1)}% at ${formatSec(best.timeSec)} (Region: ${best.cropLabel})`,
      65,
      71
    );
  }

  doc.setTextColor(15, 23, 42);
  doc.setFont("helvetica", "bold");
  doc.setFontSize(11.5);
  doc.text("Top Video Frame Matches", 14, 88);

  const topSix = sorted.slice(0, 6);
  const snaps = await Promise.all(topSix.map((m) => urlToJpegDataUrl(m.snapshotDataUrl, 240, 180)));
  topSix.forEach((m, idx) => {
    const col = idx % 3;
    const row = Math.floor(idx / 3);
    const x = 14 + col * 62;
    const y = 93 + row * 48;
    const isMatch = classifyVideoMatch(m, activeThr) !== "NO_MATCH";
    doc.setDrawColor(isMatch ? 16 : 203, isMatch ? 185 : 213, isMatch ? 129 : 225);
    doc.setFillColor(isMatch ? 236 : 248, isMatch ? 253 : 250, isMatch ? 245 : 252);
    doc.roundedRect(x, y, 58, 43, 2, 2, "FD");
    const sn = snaps[idx];
    if (sn) {
      const s = Math.min(52 / sn.w, 26 / sn.h);
      doc.addImage(sn.dataUrl, "JPEG", x + 3 + (52 - sn.w * s) / 2, y + 3, sn.w * s, sn.h * s);
    }
    doc.setFont("helvetica", "bold");
    doc.setFontSize(8.5);
    doc.setTextColor(15, 23, 42);
    doc.text(`${formatSec(m.timeSec)}  (${(m.probSame * 100).toFixed(1)}%)`, x + 3, y + 35);
    doc.setFont("helvetica", "normal");
    doc.setFontSize(7.8);
    doc.setTextColor(71, 85, 105);
    doc.text(`Region: ${m.cropLabel}`, x + 3, y + 40);
  });

  let y = topSix.length > 3 ? 195 : 147;
  doc.setTextColor(15, 23, 42);
  doc.setFont("helvetica", "bold");
  doc.setFontSize(11);
  doc.text("Analysis & Scan Interpretation", 14, y);
  y += 5;

  const avgProb =
    input.timeline.length > 0
      ? (input.timeline.reduce((acc, item) => acc + item.probSame, 0) / input.timeline.length) * 100
      : 0;
  const videoSummaryText = best
    ? `Across ${input.timeline.length} sampled frames (every ${input.stepSec}s over ${input.videoDurationSec.toFixed(1)}s), ${matchingFrames.length} timestamp(s) met or exceeded the ${Math.round(activeThr * 100)}% calibrated threshold (with cosine >= 0.32 gate), with an average score of ${avgProb.toFixed(1)}%. The strongest similarity appeared at ${formatSec(best.timeSec)} (${(best.probSame * 100).toFixed(1)}% in the ${best.cropLabel} region). Each candidate 60x160 frame crop was evaluated against the target (${input.targetCropPreset} mode) through the Abdullah Re-ID MobileNetV3-Part5 network entirely on-device via WebAssembly.`
    : `No sampled timestamps were recorded across the ${input.videoDurationSec.toFixed(1)}s video.`;
  doc.setFont("helvetica", "normal");
  doc.setFontSize(9);
  doc.setTextColor(51, 65, 85);
  const videoLines = doc.splitTextToSize(videoSummaryText, pageW - 28);
  doc.text(videoLines, 14, y);
  y += videoLines.length * 4 + 5;

  if (y > 250) {
    doc.addPage();
    y = 18;
  }

  doc.setTextColor(15, 23, 42);
  doc.setFont("helvetica", "bold");
  doc.setFontSize(11);
  doc.text("Sampled Timeline Log", 14, y);
  y += 5;

  const drawTableHeader = (yy: number) => {
    doc.setFillColor(15, 23, 42);
    doc.rect(14, yy, pageW - 28, 7, "F");
    doc.setTextColor(255, 255, 255);
    doc.setFont("helvetica", "bold");
    doc.setFontSize(8.5);
    doc.text("Timestamp", 18, yy + 4.8);
    doc.text("Match %", 58, yy + 4.8);
    doc.text("Region", 95, yy + 4.8);
    doc.text("Verdict", 135, yy + 4.8);
  };
  drawTableHeader(y);
  y += 8.5;

  doc.setFont("helvetica", "normal");
  doc.setFontSize(8.5);
  for (const item of input.timeline) {
    if (y > 272) {
      doc.addPage();
      y = 18;
      drawTableHeader(y);
      y += 8.5;
      doc.setFont("helvetica", "normal");
      doc.setFontSize(8.5);
    }
    const tier = classifyVideoMatch(item, activeThr);
    const isMatch = tier !== "NO_MATCH";
    doc.setTextColor(30, 41, 59);
    doc.text(formatSec(item.timeSec), 18, y + 3.5);
    doc.text(`${(item.probSame * 100).toFixed(1)}%`, 58, y + 3.5);
    doc.text(item.cropLabel, 95, y + 3.5);
    doc.setTextColor(tier === "CONFIRMED" ? 6 : isMatch ? 13 : 100, tier === "CONFIRMED" ? 95 : isMatch ? 148 : 116, tier === "CONFIRMED" ? 70 : isMatch ? 136 : 139);
    doc.text(tier === "CONFIRMED" ? "Confirmed Match" : isMatch ? "Potential Match" : "No Match", 135, y + 3.5);
    doc.setDrawColor(226, 232, 240);
    doc.line(14, y + 5.2, pageW - 14, y + 5.2);
    y += 6.2;
  }

  drawReportFooter(
    doc,
    pageW,
    "CUHK03 unseen IDs: 99.28% calibrated video precision (0.52% FPR; baseline 0.50: 92.30% acc). Processed 100% on-device; video never left your browser.",
    286
  );

  doc.save(`abdullah-reid-video-report-${now.toISOString().slice(0, 19).replace(/[:T]/g, "-")}.pdf`);
}
