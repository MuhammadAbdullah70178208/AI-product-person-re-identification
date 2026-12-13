# Experimental Clothing-Invariant Re-ID (CI-ReID)

Isolated experimental sandbox under `ml/experimental_ci_reid/`.
**Production weights (`ml/artifacts/best_mobilenet_reid.pt`, `web/public/models/*.onnx`), `web/`, GitHub `main`, and Vercel are untouched until cross-clothing validation succeeds and is approved.**

## Dataset Access Requirements
- **PRCC (`d:\RESEARCH\datasets\prcc`):** Academic / non-commercial use only (iSEE Lab, Sun Yat-sen University). Expected layout: `rgb/train/<pid>/` and `rgb/test/{A,B,C}/<pid>/`.
- **LTCC (`d:\RESEARCH\datasets\ltcc`):** Academic / non-commercial use only (Fudan University; or gated HuggingFace `Paipile/ltcc-h5` after login and agreement). Expected layout: `train/`, `query/`, `test/` with `<pid>_<cloth>_c<cam>_<frame>.png`.

## Controlled Stage Commands
```bash
# 1. Verify scripts & synthetic graph parity (no dataset required)
python ml/experimental_ci_reid/train_ci.py --smoke-test

# 2. Check dataset availability & license gate (stops cleanly if dataset absent)
python ml/experimental_ci_reid/train_ci.py --dataset prcc

# 3. Once PRCC or LTCC is placed locally: train & evaluate identically vs baseline
python ml/experimental_ci_reid/train_ci.py --dataset prcc --epochs 24
python ml/experimental_ci_reid/evaluate_ci.py --dataset prcc --ci-ckpt ml/experimental_ci_reid/artifacts/ci_mobilenetv3_prcc_best.pt
python ml/experimental_ci_reid/export_ci_onnx.py --ckpt ml/experimental_ci_reid/artifacts/ci_mobilenetv3_prcc_best.pt
```
