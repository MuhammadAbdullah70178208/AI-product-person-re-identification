# Abdullah Re-ID — Person Re-Identification Web & Free Mobile App

- **Live Web & Mobile App (Vercel — `abdullah`):** https://abdullah-mu-nine.vercel.app
- **GitHub Repository:** https://github.com/MuhammadAbdullah70178208/AI-product-person-re-identification
- **Beginner Guide & Report PDF:** [Abdullah_ReID.pdf](./Abdullah_ReID.pdf)

Slim, zero-server-cost PyTorch + FP32 ONNX + Next.js Progressive Web App (PWA) built on **MobileNetV3-Small + 5-Strip Horizontal Part Embeddings** (paired with the CVPR 2015 Cross-Input Neighborhood Differences baseline) trained on **CUHK03** (`images_labeled` + `images_detected`).

## Features
- **Compare Photos / Video Frames:** Compare two photos (Gallery or Camera) or grab frames from uploaded videos, with `Full / Center / Left / Right` crop presets and live `60×160` network input preview.
- **Search Person in Video:** Upload any `.mp4 / .webm / .mov` video (or try the built-in 4s synthetic demo video) to scan the timeline with **Smart Multi-Crop** (`Left / Center / Right / Full`) and jump directly to matching timestamps.
- **Monitoring & Model Card:** Explicit confidence bands and error recovery, `/api/health` + `/api/telemetry` feedback stats, live PSI drift & Model Card tab, and GitHub Actions CI (`.github/workflows/ci.yml`).
- **4.59 MB FP32 ONNX Model:** `1,188,002`-parameter `MobileNetV3ReIDNet` ONNX model (`96.32%` precision, `92.30%` accuracy, `91.95%` F1 on `8,440` unseen test pairs) paired with strict on-device SCRFD-500M + EdgeFace-XXS (`112×112`) running 100% locally in WebAssembly.

## Minimal Project Structure
- `ml/model.py` — `MobileNetV3ReIDNet` (`1,188,002` inference params, ImageNet-1K + 5-strip part embeddings) & `AhmedReIDNet` (`2,308,147`-param CVPR 2015 baseline).
- `ml/dataset.py` — Strictly identity-disjoint CUHK03 split + `60×160` preprocessing.
- `ml/train_accurate_reid.py` — PK-batch Triplet + Cosine ID + Pairwise BCE training & FP32 ONNX export (`ml/train.py` for the CVPR 2015 baseline).
- `ml/generate_report_pdf.py` — Builds `Abdullah_ReID.pdf`.
- `web/` — Static Next.js PWA (`output: "export"`, `onnxruntime-web/wasm`).

## Quick Commands
```bash
# Train full CUHK03 MobileNetV3-Part5 model & export FP32 ONNX
python ml/train_accurate_reid.py --epochs 12

# Build & run web app locally
cd web
npm install
npm run build
```

## Free Mobile App Install ($0)
Open https://abdullah-mu-nine.vercel.app on **Android (Chrome → Add to Home screen)** or **iPhone (Safari → Share → Add to Home Screen)**. Cached offline by `public/sw.js`.
