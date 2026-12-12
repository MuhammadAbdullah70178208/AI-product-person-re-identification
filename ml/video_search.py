"""
OpenCV video pedestrian extraction and Image-to-Video Person Re-Identification search
using the trained ONNX split encoder (reid_encoder.onnx) and pair metric head (reid_pair_head.onnx).

Usage:
  python ml/video_search.py \
    --video test_samples/videos/many-people-walking.mp4 \
    --query test_samples/photos/target_teal_jacket_in_video.jpg \
    --interval-sec 1.0 \
    --threshold 0.50 \
    --confirm-threshold 0.78
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import onnxruntime as ort


IMG_WIDTH = 60
IMG_HEIGHT = 160


@dataclass
class VideoDetection:
    frame_index: int
    timestamp_sec: float
    bbox: tuple[int, int, int, int]  # (x, y, w, h)
    detector: str
    e: np.ndarray
    g: np.ndarray
    p: np.ndarray


@dataclass
class SearchMatch:
    frame_index: int
    timestamp_sec: float
    timestamp_label: str
    bbox: tuple[int, int, int, int]
    detector: str
    similarity: float
    cosine_similarity: float
    status: str  # "CONFIRMED_MATCH" | "POTENTIAL_MATCH" | "BELOW_THRESHOLD"
    frame_image: str | None = None
    crop_image: str | None = None


def format_timestamp(sec: float) -> str:
    mins = int(sec // 60)
    rem = sec - mins * 60
    return f"{mins:02d}:{rem:04.1f}"


def _preprocess_bgr_crop(crop_bgr: np.ndarray) -> np.ndarray:
    resized = cv2.resize(crop_bgr, (IMG_WIDTH, IMG_HEIGHT), interpolation=cv2.INTER_LINEAR)
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32) / 127.5 - 1.0
    return np.transpose(rgb, (2, 0, 1)).astype(np.float32)


def _nms_boxes(boxes: list[tuple[int, int, int, int]], scores: list[float], iou_thresh: float = 0.45) -> list[int]:
    if not boxes:
        return []
    rects = [[x, y, w, h] for (x, y, w, h) in boxes]
    idxs = cv2.dnn.NMSBoxes(rects, [float(s) for s in scores], score_threshold=0.0, nms_threshold=iou_thresh)
    if len(idxs) == 0:
        return []
    return [int(i) for i in np.array(idxs).reshape(-1)]


class ReidOnnxEngine:
    """Wraps split reid_encoder.onnx + reid_pair_head.onnx sessions for fast batch search."""

    def __init__(
        self,
        encoder_path: Path = Path("web/public/models/reid_encoder.onnx"),
        pair_head_path: Path = Path("web/public/models/reid_pair_head.onnx"),
    ):
        if not encoder_path.exists():
            raise FileNotFoundError(f"Encoder ONNX not found: {encoder_path}")
        if not pair_head_path.exists():
            raise FileNotFoundError(f"Pair-head ONNX not found: {pair_head_path}")
        self.enc_sess = ort.InferenceSession(str(encoder_path), providers=["CPUExecutionProvider"])
        self.head_sess = ort.InferenceSession(str(pair_head_path), providers=["CPUExecutionProvider"])

    def encode_crops(self, crops_bgr: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        batch = np.stack([_preprocess_bgr_crop(c) for c in crops_bgr], axis=0)
        e, g, p = self.enc_sess.run(["e", "g", "p"], {"img": batch})
        return e, g, p

    def score_against_query(
        self,
        q_e: np.ndarray,
        q_g: np.ndarray,
        q_p: np.ndarray,
        g_e: np.ndarray,
        g_g: np.ndarray,
        g_p: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        n = len(g_e)
        if n == 0:
            return np.empty((0,), dtype=np.float32), np.empty((0,), dtype=np.float32)

        e1 = np.repeat(q_e[None, :], n, axis=0)
        g1 = np.repeat(q_g[None, :], n, axis=0)
        p1 = np.repeat(q_p[None, :, :], n, axis=0)

        probs = self.head_sess.run(
            ["probs"],
            {"e1": e1, "e2": g_e, "g1": g1, "g2": g_g, "p1": p1, "p2": g_p},
        )[0]
        pair_scores = probs[:, 1].astype(np.float32)
        cos_scores = np.sum(e1 * g_e, axis=1).astype(np.float32)
        return pair_scores, cos_scores


def detect_pedestrians_in_frame(
    frame_bgr: np.ndarray,
    fgbg: cv2.BackgroundSubtractor | None = None,
) -> list[tuple[tuple[int, int, int, int], str]]:
    """
    Detect person bounding boxes in a frame using OpenCV MOG2 motion foreground
    segmentation, falling back to aspect-aware portrait/strip framing when static.
    """
    h_img, w_img = frame_bgr.shape[:2]
    scale = min(1.0, 960.0 / max(w_img, h_img))
    work = cv2.resize(frame_bgr, (int(w_img * scale), int(h_img * scale))) if scale < 1.0 else frame_bgr
    inv = 1.0 / scale

    raw_boxes: list[tuple[int, int, int, int]] = []
    raw_scores: list[float] = []
    det_labels: list[str] = []

    if fgbg is not None:
        mask = fgbg.apply(work)
        _, mask = cv2.threshold(mask, 200, 255, cv2.THRESH_BINARY)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 7))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.dilate(mask, kernel, iterations=2)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in contours:
            x, y, w, h = cv2.boundingRect(cnt)
            aspect = h / max(1.0, float(w))
            area = w * h
            if h >= work.shape[0] * 0.14 and 1.15 <= aspect <= 5.0 and area >= 400:
                bx = max(0, int(x * inv))
                by = max(0, int(y * inv))
                bw = min(w_img - bx, int(w * inv))
                bh = min(h_img - by, int(h * inv))
                raw_boxes.append((bx, by, bw, bh))
                raw_scores.append(float(area))
                det_labels.append("MOG2")

    keep = _nms_boxes(raw_boxes, raw_scores, iou_thresh=0.45)
    detections = [(raw_boxes[i], det_labels[i]) for i in keep]

    if not detections:
        aspect = w_img / max(1.0, float(h_img))
        if aspect <= 0.75:
            detections = [((0, 0, w_img, h_img), "Full")]
        else:
            cw = max(32, int(h_img * 0.42))
            cx = max(0, (w_img - cw) // 2)
            detections = [((cx, 0, min(cw, w_img), h_img), "Center")]

    return detections


def extract_query_embedding(
    query_path: Path,
    engine: ReidOnnxEngine,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, tuple[int, int, int, int], str]:
    img = cv2.imread(str(query_path))
    if img is None:
        raise ValueError(f"Could not read query image: {query_path}")
    h, w = img.shape[:2]

    if w / max(1.0, float(h)) <= 0.75:
        bbox = (0, 0, w, h)
        det = "Portrait"
    else:
        dets = detect_pedestrians_in_frame(img, fgbg=None)
        bbox, det = max(dets, key=lambda d: d[0][2] * d[0][3])

    x, y, bw, bh = bbox
    crop = img[y : y + bh, x : x + bw]
    e, g, p = engine.encode_crops([crop])
    return e[0], g[0], p[0], bbox, det


def extract_video_detections(
    video_path: Path,
    engine: ReidOnnxEngine,
    interval_sec: float = 1.0,
    max_frames: int = 0,
) -> tuple[dict[str, Any], list[VideoDetection]]:
    if not video_path.exists():
        raise FileNotFoundError(f"Video file not found: {video_path}")

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"OpenCV could not open video: {video_path}")

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
    if fps <= 0.1:
        fps = 25.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    duration_sec = round(total_frames / fps, 2) if total_frames > 0 else 0.0
    frame_step = max(1, int(round(fps * max(0.2, interval_sec))))

    fgbg = cv2.createBackgroundSubtractorMOG2(history=40, varThreshold=32, detectShadows=False)

    detections: list[VideoDetection] = []
    sampled_frames = 0
    frame_idx = 0

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if frame_idx % frame_step == 0:
                boxes = detect_pedestrians_in_frame(frame, fgbg=fgbg)
                crops = [frame[y : y + h, x : x + w] for ((x, y, w, h), _) in boxes]
                if crops:
                    es, gs, ps = engine.encode_crops(crops)
                    ts = round(frame_idx / fps, 2)
                    for i, ((bbox, det_label)) in enumerate(boxes):
                        detections.append(
                            VideoDetection(
                                frame_index=frame_idx,
                                timestamp_sec=ts,
                                bbox=bbox,
                                detector=det_label,
                                e=es[i],
                                g=gs[i],
                                p=ps[i],
                            )
                        )
                sampled_frames += 1
                if max_frames > 0 and sampled_frames >= max_frames:
                    break
            else:
                if frame_idx % 4 == 0:
                    h_img, w_img = frame.shape[:2]
                    scale = min(1.0, 960.0 / max(w_img, h_img))
                    small = cv2.resize(frame, (int(w_img * scale), int(h_img * scale))) if scale < 1.0 else frame
                    fgbg.apply(small)
            frame_idx += 1
    finally:
        cap.release()

    video_meta = {
        "video_path": str(video_path),
        "fps": round(fps, 2),
        "total_frames": total_frames,
        "duration_sec": duration_sec,
        "interval_sec": interval_sec,
        "sampled_frames": sampled_frames,
        "total_detections": len(detections),
    }
    return video_meta, detections


def search_person_in_video(
    video_path: Path,
    query_path: Path,
    engine: ReidOnnxEngine,
    interval_sec: float = 1.0,
    threshold: float = 0.50,
    confirm_threshold: float = 0.78,
    top_k: int = 10,
    out_dir: Path | None = None,
) -> dict[str, Any]:
    q_e, q_g, q_p, q_bbox, q_det = extract_query_embedding(query_path, engine)
    video_meta, detections = extract_video_detections(video_path, engine, interval_sec=interval_sec)

    if not detections:
        return {
            "video": video_meta,
            "query": {"path": str(query_path), "bbox": q_bbox, "detector": q_det},
            "thresholds": {"potential": threshold, "confirmed": confirm_threshold},
            "confirmed_matches": 0,
            "potential_matches": 0,
            "matches": [],
        }

    g_e = np.stack([d.e for d in detections], axis=0)
    g_g = np.stack([d.g for d in detections], axis=0)
    g_p = np.stack([d.p for d in detections], axis=0)
    pair_scores, cos_scores = engine.score_against_query(q_e, q_g, q_p, g_e, g_g, g_p)

    best_by_frame: dict[int, tuple[int, float, float]] = {}
    for i, det in enumerate(detections):
        bx, by, bw, bh = det.bbox
        if bw < 24 or bh < 60 or bh < bw * 1.1:
            continue
        sc = float(pair_scores[i])
        cs = float(cos_scores[i])
        prev = best_by_frame.get(det.frame_index)
        if prev is None or sc > prev[1]:
            best_by_frame[det.frame_index] = (i, sc, cs)

    # Filter out flat/low-contrast background crops before ranking
    cap_q = cv2.VideoCapture(str(video_path))
    valid_ranked_pool: list[tuple[int, float, float]] = []
    try:
        for det_idx, sc, cs in sorted(best_by_frame.values(), key=lambda x: -x[1]):
            det = detections[det_idx]
            cap_q.set(cv2.CAP_PROP_POS_FRAMES, det.frame_index)
            ok_q, fr_q = cap_q.read()
            if not ok_q or fr_q is None:
                continue
            x, y, w, h = det.bbox
            crop_q = fr_q[y : y + h, x : x + w]
            if crop_q.size == 0 or float(np.std(cv2.cvtColor(crop_q, cv2.COLOR_BGR2GRAY))) < 18.0:
                continue
            valid_ranked_pool.append((det_idx, sc, cs))
            if top_k > 0 and len(valid_ranked_pool) >= max(top_k, 16):
                break
    finally:
        cap_q.release()

    ranked = valid_ranked_pool[:top_k] if top_k > 0 else valid_ranked_pool

    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(video_path)) if out_dir is not None else None
    matches: list[SearchMatch] = []
    confirmed_count = 0
    potential_count = 0
    min_cosine = 0.32

    try:
        for rank_idx, (det_idx, sc, cs) in enumerate(ranked, start=1):
            det = detections[det_idx]
            # Body/clothing appearance alone never declares CONFIRMED_MATCH without facial verification
            if sc >= threshold and cs >= min_cosine:
                status = "POTENTIAL_MATCH"
                potential_count += 1
            else:
                status = "NO_MATCH"

            frame_file: str | None = None
            crop_file: str | None = None
            if cap is not None and out_dir is not None:
                cap.set(cv2.CAP_PROP_POS_FRAMES, det.frame_index)
                ok, frame = cap.read()
                if ok and frame is not None:
                    x, y, w, h = det.bbox
                    crop = frame[y : y + h, x : x + w]
                    if crop.size > 0:
                        c_path = out_dir / f"match_{rank_idx:02d}_f{det.frame_index}_crop.jpg"
                        cv2.imwrite(str(c_path), crop)
                        crop_file = str(c_path)

                    annotated = frame.copy()
                    color = (22, 163, 74) if status == "CONFIRMED_MATCH" else ((13, 148, 136) if status == "POTENTIAL_MATCH" else (100, 116, 139))
                    cv2.rectangle(annotated, (x, y), (x + w, y + h), color, 2)
                    label = f"{status} {sc * 100:.1f}% ({format_timestamp(det.timestamp_sec)})"
                    cv2.putText(annotated, label, (max(6, x), max(22, y - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
                    f_path = out_dir / f"match_{rank_idx:02d}_f{det.frame_index}.jpg"
                    cv2.imwrite(str(f_path), annotated)
                    frame_file = str(f_path)

            matches.append(
                SearchMatch(
                    frame_index=det.frame_index,
                    timestamp_sec=det.timestamp_sec,
                    timestamp_label=format_timestamp(det.timestamp_sec),
                    bbox=det.bbox,
                    detector=det.detector,
                    similarity=round(sc, 4),
                    cosine_similarity=round(cs, 4),
                    status=status,
                    frame_image=frame_file,
                    crop_image=crop_file,
                )
            )
    finally:
        if cap is not None:
            cap.release()

    # Group contiguous potential hits within 3.0s into distinct tracklet events
    pot_hits = sorted([m for m in matches if m.status in ("CONFIRMED_MATCH", "POTENTIAL_MATCH")], key=lambda m: m.timestamp_sec)
    tracklets: list[dict[str, Any]] = []
    for m in pot_hits:
        if tracklets and m.timestamp_sec - tracklets[-1]["end_sec"] <= 3.0:
            tr = tracklets[-1]
            tr["end_sec"] = m.timestamp_sec
            tr["frame_count"] += 1
            if m.similarity > tr["peak_similarity"]:
                tr["peak_similarity"] = m.similarity
                tr["peak_sec"] = m.timestamp_sec
        else:
            tracklets.append(
                {
                    "start_sec": m.timestamp_sec,
                    "end_sec": m.timestamp_sec,
                    "peak_sec": m.timestamp_sec,
                    "peak_similarity": m.similarity,
                    "frame_count": 1,
                    "status": m.status,
                }
            )

    result = {
        "video": video_meta,
        "query": {"path": str(query_path), "bbox": q_bbox, "detector": q_det},
        "thresholds": {"potential": threshold, "min_cosine": min_cosine, "confirmed": confirm_threshold},
        "confirmed_matches": confirmed_count,
        "potential_matches": potential_count,
        "tracklets": tracklets,
        "matches": [asdict(m) for m in matches],
    }
    if out_dir is not None:
        (out_dir / "search_results.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def main():
    parser = argparse.ArgumentParser(description="OpenCV Image-to-Video Person Re-ID Search")
    parser.add_argument("--video", type=Path, required=True, help="Path to input video")
    parser.add_argument("--query", type=Path, required=True, help="Path to reference person photograph")
    parser.add_argument("--encoder", type=Path, default=Path("web/public/models/reid_encoder.onnx"))
    parser.add_argument("--pair-head", type=Path, default=Path("web/public/models/reid_pair_head.onnx"))
    parser.add_argument("--interval-sec", type=float, default=1.0)
    parser.add_argument("--threshold", type=float, default=0.72, help="Calibrated minimum PairHead score for Potential Match")
    parser.add_argument("--confirm-threshold", type=float, default=0.85, help="Confirmed threshold (requires multi-cue face verification)")
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--out-dir", type=Path, default=Path("ml/artifacts/video_search_out"))
    args = parser.parse_args()

    engine = ReidOnnxEngine(args.encoder, args.pair_head)
    res = search_person_in_video(
        video_path=args.video,
        query_path=args.query,
        engine=engine,
        interval_sec=args.interval_sec,
        threshold=args.threshold,
        confirm_threshold=args.confirm_threshold,
        top_k=args.top_k,
        out_dir=args.out_dir,
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
