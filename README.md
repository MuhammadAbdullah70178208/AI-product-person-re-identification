# Ahmed et al. (CVPR 2015) Person Re-Identification — Web & Free Mobile App

- **Live Web & Mobile App (Vercel — `abdullah`):** https://abdullah-mu-nine.vercel.app
- **GitHub Repository:** https://github.com/MuhammadAbdullah70178208/AI-product-person-re-identification
- **Beginner Guide & Report PDF:** [Ahmed_ReID_Complete_Guide_Report.pdf](./Ahmed_ReID_Complete_Guide_Report.pdf)

Complete PyTorch + ONNX + Next.js Progressive Web App (PWA) implementation of:
**"An Improved Deep Learning Architecture for Person Re-Identification"** (Ejaz Ahmed, Michael Jones, Tim K. Marks — CVPR 2015) trained on the **CUHK03** dataset (`archive/pairs.csv` + `images_labeled`).

## Folder Structure
- `ml/model.py` — Exact `2,308,147`-parameter PyTorch architecture (Tied Conv1/Conv2, Cross-Input Neighborhood Differences, Patch Summary Features, Across-Patch Features, FC500, Softmax2).
- `ml/dataset.py` — Strictly identity-disjoint train/val/test splitter + 60×160 preprocessing + Section 6.1 translation/flip augmentation.
- `ml/train.py` — Training, Hard Negative Mining (Section 6.2), identity-disjoint evaluation, and ONNX export.
- `ml/export_onnx.py` — Self-contained `.onnx` exporter + PyTorch vs. ONNX Runtime numerical verification.
- `ml/generate_report_pdf.py` — Generates `Ahmed_ReID_Complete_Guide_Report.pdf` with training charts and step-by-step Vercel + free mobile deployment instructions.
- `web/` — Static Next.js + Tailwind + `onnxruntime-web` PWA (`output: "export"`). Runs 100% client-side in the browser/phone with **$0 server cost**.
- `Ahmed_ReID_Complete_Guide_Report.pdf` — Complete beginner-friendly report & deployment manual.

## Quick Commands

### 1. Train & Export ONNX Locally (or on Free Google Colab GPU)
```bash
# Baseline CPU run (fast)
python ml/train.py --epochs 8 --batch-size 128 --max-train-pairs 5000 --max-val-pairs 1500 --hard-negative-epochs 2

# Full dataset run (recommended on free Google Colab T4 GPU)
python ml/train.py --epochs 30 --batch-size 128 --max-train-pairs 0 --max-val-pairs 0 --hard-negative-epochs 5
```
This writes the deployable model directly to `web/public/models/reid_ahmed2015.onnx`.

### 2. Run & Build the Web / PWA App
```bash
cd web
npm install
npm run build
```

### 3. Deploy to Vercel (Free Forever on Hobby Plan)
Deploy **only the `web/` directory** (keep the 2.9 GB `archive/` folder excluded via `.gitignore`):
```bash
cd web
npx vercel --prod
```
Or push to GitHub and set Vercel **Root Directory** to `web`.

### 4. Make Mobile App Permanently Free
- **PWA (Android & iOS, $0):** Open your Vercel URL on Chrome (Android) or Safari (iOS) → **Add to Home Screen**. Works offline via `public/sw.js` and uses phone camera directly.
- **Standalone Android APK ($0, No Play Store fee):** Wrap `web/out/` using `web/capacitor.config.json` (`npx cap add android && npx cap sync`) and distribute the `.apk` via GitHub Releases.
