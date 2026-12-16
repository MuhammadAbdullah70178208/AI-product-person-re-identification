# Abdullah Re-ID — Deep Learning Person Re-Identification System

  - **Live Web & PWA App (Vercel):** https://abdullah-mu-nine.vercel.app
- **GitHub Repository:** https://github.com/MuhammadAbdullah70178208/AI-product-person-re-identification
- **Technical Report PDF:** [Abdullah_ReID.pdf](./Abdullah_ReID.pdf)

End-to-end PyTorch + OpenCV + ONNX Person Re-Identification system combining:
1. **Production Embedding & Metric Engine (`MobileNetV3ReIDNet`, `1,188,002` inference params):** ImageNet-1K MobileNetV3-Small backbone + Global (`256-d`) + 5 horizontal body strips (`64-d × 5`) concatenated into a `576-d` L2-normalized embedding with a calibrated pairwise metric head (`ml/train_accurate_reid.py`), exported to split FP32 ONNX models (`reid_encoder.onnx` + `reid_pair_head.onnx`) alongside SCRFD-500M and EdgeFace-XXS for on-device WebAssembly inference.
2. **CVPR 2015 Reference Baseline (`AhmedReIDNet`, `2,308,147` params):** Tied convolutions, Cross-Input Neighborhood Differences (`5×5` blocks), Patch Summary layers (`L, L'`), Across-Patch features (`M, M'`), FC-500, binary Softmax, SGD with momentum (`0.9`), and hard negative mining (`ml/train.py`, reference implementation; local checkpoint was only smoke-trained for 2 epochs).

## Dataset Preparation (CUHK03)
- Place CUHK03 dataset files locally (kept outside Git/Vercel deployment):
  - `archive/pairs.csv` (`85,820` camera pairs)
  - `archive/archive/images_labeled/*.png` (`14,096` cropped pedestrian images, resized cleanly to `60×160×3` RGB)
  - `archive/archive/images_detected/*.png` (`14,097` detector-cropped images)
- `ml/dataset.py` enforces **identity-disjoint splits** (`80%` train = `1,173` IDs / `10%` val = `146` IDs / `10%` test = `148` IDs) with `0` person-ID overlap across splits and balanced cross-camera Query/Gallery subsets.

## Project Structure
- `ml/model.py` — `AhmedReIDNet` (CVPR 2015) and `MobileNetV3ReIDNet`.
- `ml/dataset.py` — Identity-disjoint CUHK03 loader, cross-camera Query/Gallery builder, translation/flip augmentation.
- `ml/evaluate.py` — Classification metrics (Accuracy, Precision, Recall, F1), Cross-View CMC Rank-1/Rank-5/Rank-10 & mAP, plus persistent training/confusion matrix PNG charts.
- `ml/train.py` — Faithful CVPR 2015 `AhmedReIDNet` training with SGD/AdamW, Hard Negative Mining, checkpoint saving & `--resume`.
- `ml/train_accurate_reid.py` — Production `MobileNetV3ReIDNet` PK-batch + Batch-Hard Triplet + Pairwise calibration + checkpoint/resume + ONNX export.
- `ml/export_split_reid.py` — Exports `web/public/models/reid_encoder.onnx` & `reid_pair_head.onnx`.
- `ml/video_search.py` — OpenCV video reader (`cv2.VideoCapture`), configurable interval sampling, MOG2 pedestrian segmentation + NMS, `60×160` preprocessing, ONNX embedding search, configurable threshold (`POTENTIAL_MATCH` vs `CONFIRMED_MATCH`), and frame export.
- `ml/generate_report_pdf.py` — Generates `Abdullah_ReID.pdf` from evaluated `ml/artifacts/training_report.json`.
- `web/` — Next.js PWA (`onnxruntime-web/wasm` client-side inference + `/api/health` & `/api/telemetry`) with Cross-View Pair Comparison, Top-K Gallery Ranking, Image-to-Video Person Search (configurable threshold slider & original frame viewer), Live Camera capture, PDF report export, and real unseen Evaluation Dashboard.

## Verified Commands

```bash
# 1. Install Python dependencies
pip install -r ml/requirements.txt

# 2. Evaluate trained checkpoint on unseen identities (Rank-1, mAP, Confusion Matrix & charts)
python ml/evaluate.py --ckpt ml/artifacts/best_mobilenet_reid.pt

# 3. Train CVPR 2015 AhmedReIDNet (supports --resume and saves best/last checkpoints)
python ml/train.py --epochs 8 --optimizer sgd --lr 0.01 --momentum 0.9

# 4. Train / resume production MobileNetV3ReIDNet
python ml/train_accurate_reid.py --epochs 12

# 5. OpenCV Image-to-Video Person Search on local MP4
python ml/video_search.py --video test_samples/videos/many-people-walking.mp4 --query test_samples/photos/target_teal_jacket_in_video.jpg --interval-sec 1.0 --threshold 0.50 --confirm-threshold 0.78

# 6. Lint, build & run web application
npm --prefix web run lint
npm --prefix web run build
```

## Measured Unseen Test Results (`MobileNetV3ReIDNet`, `N = 8,440` unseen CUHK03 pairs)
- **Uncalibrated (`prob >= 0.50`):** **Accuracy:** `92.30%` · **Precision:** `96.32%` · **Recall:** `87.96%` · **F1-Score:** `91.95%` · **FPR:** `3.37%`
- **Calibrated Photo (`prob >= 0.72` & `cos >= 0.25`):** **Precision:** `99.18%` · **Recall:** `72.04%` · **Accuracy:** `85.72%` · **FPR:** `0.59%`
- **Calibrated Video (`prob >= 0.72` & `cos >= 0.32`):** **Precision:** `99.28%` · **Recall:** `71.59%` · **Accuracy:** `85.53%` · **FPR:** `0.52%`
- **Cross-View Retrieval (`148` unseen Query IDs / `725` Gallery images):** **Rank-1:** `50.68%` · **Rank-5:** `75.00%` · **Rank-10:** `85.81%` · **mAP:** `49.59%`
