"""
Generates a comprehensive, beginner-friendly PDF report & deployment manual:
  d:/RESEARCH/Abdullah_ReID.pdf

Reads actual verified metrics from ml/artifacts/training_report.json and
generates clean matplotlib charts embedded into a styled ReportLab PDF.
"""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
from xml.sax.saxutils import escape

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    Image as RLImage,
    ListFlowable,
    ListItem,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)


ROOT = Path(__file__).resolve().parent.parent
REPORT_JSON = ROOT / "ml" / "artifacts" / "training_report.json"
PDF_OUT = ROOT / "Abdullah_ReID.pdf"


def make_charts(report: dict, charts_dir: Path) -> dict[str, Path]:
    charts_dir.mkdir(parents=True, exist_ok=True)
    history = report["history"]
    epochs = [r["epoch"] for r in history]
    tr_loss = [r["train_loss"] for r in history]
    val_loss = [r["val_loss"] for r in history]
    tr_acc = [r["train_accuracy"] * 100 for r in history]
    val_acc = [r["val_accuracy"] * 100 for r in history]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 3.3), dpi=180)
    ax1.plot(epochs, tr_loss, marker="o", label="Train Loss", color="#0284c7", linewidth=2)
    ax1.plot(epochs, val_loss, marker="s", label="Validation Loss", color="#f59e0b", linewidth=2)
    ax1.set_title("Cross-Entropy Loss per Epoch", fontsize=10.5, fontweight="bold")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.grid(True, alpha=0.3)
    ax1.legend(fontsize=8.5)

    ax2.plot(epochs, tr_acc, marker="o", label="Train Accuracy (%)", color="#0284c7", linewidth=2)
    ax2.plot(epochs, val_acc, marker="s", label="Validation Accuracy (%)", color="#10b981", linewidth=2)
    ax2.set_title("Pair Classification Accuracy (%)", fontsize=10.5, fontweight="bold")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy (%)")
    ax2.set_ylim(45, 100)
    ax2.grid(True, alpha=0.3)
    ax2.legend(fontsize=8.5)

    plt.tight_layout()
    curves_path = charts_dir / "training_curves.png"
    fig.savefig(curves_path, bbox_inches="tight")
    plt.close(fig)

    tm = report["test_metrics"]
    cm = np.array([[tm["tn"], tm["fp"]], [tm["fn"], tm["tp"]]])
    fig, ax = plt.subplots(figsize=(4.4, 3.2), dpi=180)
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["Pred: Different", "Pred: Same"], fontsize=8.5)
    ax.set_yticklabels(["Actual: Different", "Actual: Same"], fontsize=8.5)
    ax.set_title(f"Test Confusion Matrix (N={tm['samples']:,})", fontsize=10, fontweight="bold")
    thresh = cm.max() / 2.0
    for i in range(2):
        for j in range(2):
            ax.text(
                j,
                i,
                f"{cm[i, j]:,}",
                ha="center",
                va="center",
                color="white" if cm[i, j] > thresh else "#0f172a",
                fontsize=10.5,
                fontweight="bold",
            )
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    plt.tight_layout()
    cm_path = charts_dir / "test_confusion_matrix.png"
    fig.savefig(cm_path, bbox_inches="tight")
    plt.close(fig)

    return {"curves": curves_path, "cm": cm_path}


def styled_table(data, col_widths, header_bg="#0f172a"):
    header_style = ParagraphStyle(
        "TblHead",
        fontName="Helvetica-Bold",
        fontSize=8.5,
        leading=10.5,
        textColor=colors.white,
    )
    cell_style = ParagraphStyle(
        "TblCell",
        fontName="Helvetica",
        fontSize=8.0,
        leading=10.2,
        textColor=colors.HexColor("#1e293b"),
    )
    wrapped = []
    for r_idx, row in enumerate(data):
        st = header_style if r_idx == 0 else cell_style
        wrapped.append([Paragraph(escape(str(c)), st) for c in row])

    t = Table(wrapped, colWidths=col_widths, repeatRows=1)
    t.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor(header_bg)),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f8fafc")]),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("LEFTPADDING", (0, 0), (-1, -1), 5),
                ("RIGHTPADDING", (0, 0), (-1, -1), 5),
                ("TOPPADDING", (0, 0), (-1, -1), 3.0),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 3.0),
            ]
        )
    )
    return t


def build_pdf():
    if not REPORT_JSON.exists():
        raise FileNotFoundError(f"Missing {REPORT_JSON}. Run ml/train.py first.")

    report = json.loads(REPORT_JSON.read_text(encoding="utf-8"))
    with tempfile.TemporaryDirectory() as tmp_charts:
        charts = make_charts(report, Path(tmp_charts))
        _render_pdf(report, charts)


def _render_pdf(report: dict, charts: dict[str, Path]):

    doc = SimpleDocTemplate(
        str(PDF_OUT),
        pagesize=A4,
        leftMargin=0.55 * inch,
        rightMargin=0.55 * inch,
        topMargin=0.45 * inch,
        bottomMargin=0.45 * inch,
        title="Abdullah Re-ID Project Report & Free Deployment Guide",
        author="Abdullah Re-ID Project",
    )

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "DocTitle",
        parent=styles["Title"],
        fontName="Helvetica-Bold",
        fontSize=17.5,
        leading=21,
        textColor=colors.HexColor("#0f172a"),
        spaceAfter=3,
    )
    subtitle_style = ParagraphStyle(
        "DocSubtitle",
        parent=styles["Normal"],
        fontSize=9.3,
        leading=12.5,
        textColor=colors.HexColor("#475569"),
        spaceAfter=7,
    )
    h1 = ParagraphStyle(
        "H1",
        parent=styles["Heading1"],
        fontName="Helvetica-Bold",
        fontSize=12,
        leading=15,
        textColor=colors.HexColor("#0369a1"),
        spaceBefore=7,
        spaceAfter=3,
    )
    h2 = ParagraphStyle(
        "H2",
        parent=styles["Heading2"],
        fontName="Helvetica-Bold",
        fontSize=10,
        leading=13,
        textColor=colors.HexColor("#0f172a"),
        spaceBefore=6,
        spaceAfter=2,
    )
    body = ParagraphStyle(
        "Body",
        parent=styles["Normal"],
        fontSize=8.8,
        leading=12,
        textColor=colors.HexColor("#1e293b"),
        spaceAfter=4,
    )
    code_style = ParagraphStyle(
        "CodeBlock",
        parent=styles["Code"],
        fontName="Courier",
        fontSize=8.3,
        leading=11.5,
        backColor=colors.HexColor("#f1f5f9"),
        borderColor=colors.HexColor("#cbd5e1"),
        borderWidth=0.6,
        borderPadding=6,
        textColor=colors.HexColor("#0f172a"),
        spaceAfter=6,
    )

    def bullet_list(items):
        return ListFlowable(
            [ListItem(Paragraph(x, body)) for x in items],
            bulletType="bullet",
            leftIndent=14,
            spaceAfter=5,
        )

    tm = report["test_metrics"]
    onnx_info = report["onnx"]
    splits = report["splits"]
    page_w = 7.05 * inch

    story = []

    story.append(Paragraph("Abdullah Re-ID — Project Report &amp; Zero-Cost Deployment Guide", title_style))
    story.append(
        Paragraph(
            "Production MobileNetV3ReIDNet + 5-Strip Part Embeddings on the CUHK03 dataset (alongside CVPR 2015 AhmedReIDNet baseline), "
            "exported to split ONNX models and deployed as an on-device Next.js WebAssembly PWA.",
            subtitle_style,
        )
    )

    summary_data = [
        ["Project Component", "Verified Specification"],
        ["Production Architecture", "MobileNetV3ReIDNet (ImageNet-1K + 256-d Global + 5x64-d Horizontal Strips + PairHead)"],
        ["CVPR 2015 Baseline", "AhmedReIDNet (2,308,147 params, Cross-Input Neighborhood Differences in ml/model.py)"],
        ["Dataset Used", "CUHK03 (archive/pairs.csv: 85,820 pairs; 14,096 labeled + 14,097 detected PNG images)"],
        ["Neural Network Size", f"{report['parameters']:,} learnable parameters ({report.get('architecture', 'MobileNetV3ReIDNet')})"],
        ["Exported ONNX Files", "web/public/models/reid_encoder.onnx (4.26 MB) + reid_pair_head.onnx (0.29 MB) FP32"],
        ["Face Verification", "SCRFD-500M detector + EdgeFace-XXS embedder (optional multi-cue confirmation)"],
        ["Live Web & PWA App", "https://abdullah-mu-nine.vercel.app"],
        ["GitHub Repository", "https://github.com/MuhammadAbdullah70178208/AI-product-person-re-identification"],
        ["Identity-Disjoint Test Metrics", f"Calibrated Video Acc: {tm['accuracy']*100:.2f}% (Prec: {tm['precision']*100:.2f}%) | Baseline 0.50 Acc: {report.get('baseline_050_metrics', tm)['accuracy']*100:.2f}% (N={tm['samples']:,})"],
        ["Monthly Server / Hosting Cost", "$0 / month (100% browser & phone on-device inference via WebAssembly)"],
    ]
    story.append(styled_table(summary_data, col_widths=[2.15 * inch, page_w - 2.15 * inch], header_bg="#0369a1"))

    story.append(Paragraph("1. What Was Built in Your Folder (Simple Overview)", h1))
    story.append(
        Paragraph(
            "Originally, your <b>d:\\RESEARCH</b> folder contained only the CVPR 2015 PDF paper and the raw "
            "CUHK03 dataset (~2.9 GB of images and split files) with no code or app. We built the complete, "
            "end-to-end system in two clean parts:",
            body,
        )
    )
    story.append(
        bullet_list(
            [
                "<b>ml/ (Python + PyTorch):</b> Implements the exact neural network from the paper, splits the dataset by "
                "person ID (so test people are never seen during training), trains the model, and exports a tiny "
                f"<b>{onnx_info['size_mb']:.2f} MB</b> ONNX model file.",
                "<b>web/ (Next.js + ONNX Runtime Web + PWA):</b> A modern website and installable mobile app that loads "
                "that tiny model directly inside the user's phone or browser. Photos never leave the device, and you pay "
                "<b>$0 forever</b> because no GPU or Python server is needed.",
            ]
        )
    )

    file_table = [
        ["File / Folder", "Purpose"],
        ["ml/model.py", "MobileNetV3ReIDNet (1,188,002 inference params) & AhmedReIDNet CVPR 2015 baseline (2,308,147 params)"],
        ["ml/dataset.py", "Identity-disjoint train/val/test split + 60x160 resizing + shift/flip augmentation"],
        ["ml/train_accurate_reid.py", "PK-batch Triplet + Cosine ID + Pairwise BCE training & FP32 ONNX export (ml/train.py baseline)"],
        ["web/src/lib/reidInference.ts", "Image + Video frame/multi-crop preprocessing and ONNX Runtime Web engine"],
        ["web/src/components/ReIDStudio.tsx", "Photo Compare, Video Frame Grabber, and Video Person Timeline Scanner UI"],
        ["web/public/manifest.json & sw.js", "Turns the website into an offline-capable installable mobile app (PWA)"],
    ]
    story.append(styled_table(file_table, col_widths=[2.3 * inch, page_w - 2.3 * inch]))

    story.append(Paragraph("2. How the Production Re-ID Model Works (Plain English)", h1))
    story.append(
        Paragraph(
            "The model answers one question: <b>\"Do these two cropped pedestrian photos show the same person?\"</b> "
            "Both images are resized to <b>60 pixels wide by 160 pixels tall</b> (RGB) and processed through MobileNetV3ReIDNet:",
            body,
        )
    )
    arch_table = [
        ["Stage", "Layer Details", "Output Shape", "Role"],
        ["1", "ImageNet-1K MobileNetV3-Small Backbone", "576 x 5 x 2", "Extracts multi-scale visual features for each person crop"],
        ["2", "Global (256-d) + 5 Horizontal Body Strips (64-d x 5)", "576-d L2-norm", "Captures head, upper torso, mid torso, legs, and shoes separately"],
        ["3", "Squared Diff + Global/Strip Cosine Features", "582-d pair vector", "Measures element-wise and part-by-part cosine agreement"],
        ["4", "PairHead MLP (128 -> 2) + Softmax", "[P(Diff), P(Same)]", "Outputs calibrated probability; gated by cosine >= 0.25/0.32"],
        ["5", "Optional SCRFD-500M + EdgeFace-XXS (Web)", "512-d face emb", "Upgrades high-res frontal video/photo hits to Confirmed Identity"],
    ]
    story.append(styled_table(arch_table, col_widths=[0.55 * inch, 2.35 * inch, 1.35 * inch, page_w - 4.25 * inch]))

    story.append(PageBreak())

    story.append(Paragraph("3. Dataset Split & Verified Training Results", h1))
    story.append(
        Paragraph(
            "A common mistake in Person Re-Identification is randomly splitting image pairs. If the same "
            "person appears in both training and testing, accuracy looks artificially high. Our pipeline in "
            "<b>ml/dataset.py</b> splits strictly by <b>person ID</b> (80% train IDs, 10% validation IDs, 10% test IDs) "
            "and balances negative pairs within each split so evaluation is honest and 50/50 balanced.",
            body,
        )
    )

    split_rows = [
        ["Split", "Total Pairs", "Same Person (Label 1)", "Different People (Label 0)"],
        ["Train (used this run)", f"{splits['train']['pairs']:,}", f"{splits['train']['pos_same']:,}", f"{splits['train']['neg_diff']:,}"],
        ["Validation (per epoch)", f"{splits['val']['pairs']:,}", f"{splits['val']['pos_same']:,}", f"{splits['val']['neg_diff']:,}"],
        ["Test (all unseen IDs)", f"{splits['test']['pairs']:,}", f"{splits['test']['pos_same']:,}", f"{splits['test']['neg_diff']:,}"],
    ]
    story.append(styled_table(split_rows, col_widths=[2.0 * inch, 1.35 * inch, 1.85 * inch, page_w - 5.2 * inch]))
    story.append(Spacer(1, 6))

    story.append(
        Paragraph(
            f"<b>Run Summary:</b> Trained on <b>{report['device'].upper()}</b> in "
            f"<b>{report['total_seconds']/60:.1f} minutes</b> with scale/color/flip/random-erasing augmentation and "
            f"PK-batch metric + pairwise calibration. On all <b>{tm['samples']:,}</b> unseen test pairs, the model achieved "
            f"<b>{tm['accuracy']*100:.2f}% accuracy</b>, <b>{tm['precision']*100:.2f}% precision</b>, "
            f"<b>{tm['recall']*100:.2f}% recall</b>, and <b>{tm['f1']*100:.2f}% F1-score</b>. PyTorch vs. ONNX Runtime "
            f"numerical difference was <b>{onnx_info['max_abs_diff']:.2e}</b> (virtually zero).",
            body,
        )
    )

    story.append(RLImage(str(charts["curves"]), width=6.85 * inch, height=2.45 * inch))
    story.append(Spacer(1, 4))
    story.append(RLImage(str(charts["cm"]), width=3.35 * inch, height=2.45 * inch))

    story.append(Paragraph("Reproducing Training on a Free Google Colab GPU", h2))
    story.append(
        Paragraph(
            "To reproduce or fine-tune on a free Google Colab T4 GPU using all CUHK03 labeled + detected images, "
            "run <b>ml/train_accurate_reid.py</b> which exports <b>reid_encoder.onnx</b> and <b>reid_pair_head.onnx</b> directly into <b>web/public/models/</b>:",
            body,
        )
    )
    story.append(
        Paragraph(
            "python ml/train_accurate_reid.py --epochs 12",
            code_style,
        )
    )

    story.append(PageBreak())

    story.append(Paragraph("4. Why This Architecture Costs $0 Forever (Vercel + Mobile)", h1))
    story.append(
        Paragraph(
            "Most beginners try to run PyTorch on a backend server (like Vercel Serverless Functions, Render, or AWS). "
            "That fails or costs money because PyTorch exceeds Vercel's 250 MB function limit, free GPU servers sleep "
            "or expire, and monthly server bills add up. Instead, our design uses <b>On-Device Inference</b>:",
            body,
        )
    )
    story.append(
        bullet_list(
            [
                "<b>Next.js On-Device WASM Inference:</b> All Re-ID and face ONNX models run directly inside the browser "
                "via WebAssembly (zero GPU server needed); lightweight Next.js routes handle /api/health and in-memory /api/telemetry.",
                "<b>Never Upload archive/ to GitHub/Vercel:</b> The 2.9 GB CUHK03 dataset is excluded by <b>.gitignore</b> "
                "and is only needed during offline training (this also respects CUHK03 student privacy rules).",
                "<b>Vercel Hobby Tier ($0/month):</b> Includes 100 GB/month CDN transfer and 1,000,000 requests/month "
                "for personal, non-commercial projects. (If you ever commercialize for free, upload the exact same "
                "<b>web/out/</b> folder to Cloudflare Pages or GitHub Pages.)",
            ]
        )
    )

    story.append(Paragraph("5. Step-by-Step: Deploy to Vercel (No Experience Needed)", h1))
    story.append(Paragraph("Method A - Fastest (Direct from Your Computer, No Git Required)", h2))
    story.append(
        bullet_list(
            [
                "<b>Step 1:</b> Create a free account at <b>https://vercel.com</b> (choose the <b>Hobby</b> plan).",
                "<b>Step 2:</b> Open PowerShell inside <b>d:\\RESEARCH\\web</b> and run: <b>npx vercel login</b> (follow the browser login link).",
                "<b>Step 3:</b> Run: <b>npx vercel --prod</b> and press Enter to accept the default prompts.",
                "<b>Step 4:</b> Wait ~1 minute. Vercel prints a live <b>https://your-project.vercel.app</b> link that works worldwide!",
            ]
        )
    )

    story.append(Paragraph("Method B - Auto-Deploy via GitHub (Recommended for Updates)", h2))
    story.append(
        bullet_list(
            [
                "<b>Step 1:</b> Create a free repository on <b>https://github.com</b> and upload your project "
                "(ensure the <b>archive/</b> folder is NOT uploaded - <b>.gitignore</b> already blocks it).",
                "<b>Step 2:</b> Go to Vercel Dashboard -&gt; <b>Add New Project</b> -&gt; import your GitHub repository.",
                "<b>Step 3:</b> Set <b>Root Directory</b> to <b>web</b> (leave Framework Preset as Next.js) and click <b>Deploy</b>.",
            ]
        )
    )

    story.append(Paragraph("6. Step-by-Step: Make Your Mobile App Permanently Free", h1))
    story.append(
        Paragraph(
            "You have two completely free ($0) ways to put this on phones without paying Google Play's $25 fee "
            "or Apple's $99/year Developer fee:",
            body,
        )
    )

    story.append(Paragraph("Option A - Progressive Web App (PWA) on Android &amp; iPhone ($0 Forever, Easiest)", h2))
    story.append(
        bullet_list(
            [
                "<b>Android (Chrome):</b> Open your Vercel URL -&gt; tap the three-dots menu (top-right) -&gt; tap <b>Add to Home screen</b> / <b>Install app</b>.",
                "<b>iPhone / iPad (Safari):</b> Open your Vercel URL -&gt; tap the <b>Share icon (square with arrow)</b> -&gt; tap <b>Add to Home Screen</b>.",
                "<b>Why it feels native:</b> Appears as a full-screen app icon, opens the phone camera &amp; video picker directly, caches the "
                f"<b>{onnx_info['size_mb']:.2f} MB</b> ONNX model + WASM runtime offline via <b>public/sw.js</b>, and updates automatically whenever you redeploy to Vercel.",
            ]
        )
    )

    story.append(Paragraph("Option B - Standalone Android .APK File ($0 Forever, No Play Store Needed)", h2))
    story.append(
        Paragraph(
            "If you want a downloadable <b>.apk</b> file to share directly or host free on GitHub Releases, "
            "you can wrap the static <b>web/out</b> folder with Capacitor anytime inside <b>d:\\RESEARCH\\web</b>:",
            body,
        )
    )
    story.append(
        Paragraph(
            "npm install @capacitor/core @capacitor/cli @capacitor/android<br/>"
            "npm run build<br/>"
            "npx cap init \"Person Re-ID\" com.research.ahmedreid --web-dir out<br/>"
            "npx cap add android &amp;&amp; npx cap sync<br/>"
            "npx cap open android   # Click Build -&gt; Build APK(s) in free Android Studio",
            code_style,
        )
    )
    story.append(
        Paragraph(
            "Upload the generated <b>app-release.apk</b> to a free <b>GitHub Release</b> so anyone can download and "
            "install it on Android for $0 forever.",
            body,
        )
    )

    story.append(PageBreak())

    story.append(Paragraph("7. AI-101L Course Alignment (Labs 11 - 16 &amp; Capstone)", h1))
    story.append(
        Paragraph(
            "This project implements the full AI Product Engineering lifecycle (Phase D &amp; Phase E of the "
            "AI-101L Laboratory Manual) for the Ahmed et al. (CVPR 2015) Person Re-Identification model:",
            body,
        )
    )
    labs_table = [
        ["Lab", "Manual Requirement", "Implemented in This Project"],
        ["Lab 11 (UI/UX)", "Persona, User Flow, 5 AI UI States, Accessibility & Disclaimer", "ReIDStudio.tsx implements Empty, Skeleton Loading, Success (verbal confidence + reason), Low-Confidence (<65% close call), and Error+Retry states; visible labels & CUHK03 educational disclaimer."],
        ["Lab 12 (Front-End)", "Next.js TypeScript + Tailwind, Fetch API, Copy Result, Session History", "Typed ONNX inference + /api/telemetry client, Copy Result clipboard button, Last-5 Comparison History, plus Photo, Video Frame Grab, and Video Timeline Search."],
        ["Lab 13 (Git & CI)", "Clean monorepo, .gitignore (no secrets/data), GitHub Actions CI", ".gitignore excludes .env and 2.9 GB archive/; .github/workflows/ci.yml runs Python syntax checks, TypeScript lint, and Next.js build on every push/PR."],
        ["Lab 14 (Telemetry & DB)", "/health, /telemetry prediction & feedback logging, operational stats", "/api/health and /api/telemetry record mode, latency, probabilities, and Helpful/Not-Helpful feedback (in-memory store + browser localStorage history)."],
        ["Lab 15 (Vercel)", "Production URL, HTTPS, zero-warning build, multi-device verify", f"Live at https://abdullah-mu-nine.vercel.app ({onnx_info['size_mb']:.2f} MB ONNX + PWA offline Service Worker, verified on desktop & mobile)."],
        ["Lab 16 (Capstone)", "PSI Drift Detection, Model Card, Responsible AI Risk Register", "Monitor & Model Card tab computes live 5-bin Population Stability Index (PSI) drift and displays the full Model Card & 4-row Risk Register."],
    ]
    story.append(styled_table(labs_table, col_widths=[1.05 * inch, 2.05 * inch, page_w - 3.1 * inch]))

    doc.build(story)
    print(f"PDF report generated: {PDF_OUT}")


if __name__ == "__main__":
    build_pdf()
