# Ahmed et al. (CVPR 2015) Person Re-Identification — Web & Free Mobile App

- **Live Web & Mobile App (Vercel — `abdullah`):** https://abdullah-mu-nine.vercel.app
- **GitHub Repository:** https://github.com/MuhammadAbdullah70178208/AI-product-person-re-identification
- **Beginner Guide & Report PDF:** [Ahmed_ReID_Complete_Guide_Report.pdf](./Ahmed_ReID_Complete_Guide_Report.pdf)

Slim, zero-server-cost PyTorch + INT8 ONNX + Next.js Progressive Web App (PWA) for:
**"An Improved Deep Learning Architecture for Person Re-Identification"** (Ejaz Ahmed, Michael Jones, Tim K. Marks — CVPR 2015) trained on **CUHK03**.

## Features
- **Compare Photos / Video Frames:** Compare two photos (Gallery or Camera) or grab frames from uploaded videos, with `Full / Center / Left / Right` crop presets and live `60×160` network input preview.
- **Search Person in Video:** Upload any `.mp4 / .webm / .mov` video (or try the built-in 4s synthetic demo video) to scan the timeline with **Smart Multi-Crop** (`Left / Center / Right / Full`) and jump directly to matching timestamps.
- **Labs 11–16 Engineering:** 5 explicit AI UI states (Empty, Skeleton Loading, Success with verbal confidence, Low-Confidence close call, Error+Retry), `/api/health` + `/api/telemetry` feedback & stats, live PSI Drift & Model Card tab, and GitHub Actions CI (`.github/workflows/ci.yml`).
- **Ultra-Slim 2.35 MB INT8 Model:** Quantized `2,308,147`-parameter ONNX model (`80.28%` accuracy, `81.13%` F1 on `8,440` unseen test pairs) running 100% locally in WebAssembly.

## Minimal Project Structure
- `ml/model.py` — Exact `2,308,147`-parameter PyTorch architecture.
- `ml/dataset.py` — Strictly identity-disjoint CUHK03 split + `60×160` preprocessing.
- `ml/train.py` — Training, Hard Negative Mining, evaluation, and INT8 ONNX export.
- `ml/generate_report_pdf.py` — Builds `Ahmed_ReID_Complete_Guide_Report.pdf`.
- `web/` — Static Next.js PWA (`output: "export"`, `onnxruntime-web/wasm`).

## Quick Commands
```bash
# Optional: full GPU training (e.g. Google Colab T4)
python ml/train.py --epochs 30 --batch-size 128 --max-train-pairs 0 --max-val-pairs 0 --hard-negative-epochs 5

# Build & run web app locally
cd web
npm install
npm run build
```

## Free Mobile App Install ($0)
Open https://abdullah-mu-nine.vercel.app on **Android (Chrome → Add to Home screen)** or **iPhone (Safari → Share → Add to Home Screen)**. Cached offline by `public/sw.js`.
