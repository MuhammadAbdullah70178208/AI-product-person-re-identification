import { NextResponse } from "next/server";

export async function GET() {
  return NextResponse.json({
    status: "healthy",
    service: "Abdullah Re-ID Web & Video Studio",
    model: {
      name: "AbdullahReID-MobileNetV3-Part5",
      parameters: 1188002,
      quantization: "FP32",
      inputShape: [1, 3, 160, 60],
      calibratedPhoto: {
        threshold: "prob >= 0.72 && cosine >= 0.25",
        accuracy: 0.85723,
        precision: 0.99184,
        recall: 0.72038,
        f1: 0.83459,
        fpr: 0.00592,
      },
      calibratedVideo: {
        threshold: "prob >= 0.72 && cosine >= 0.32",
        accuracy: 0.85533,
        precision: 0.99277,
        recall: 0.71588,
        f1: 0.83189,
        fpr: 0.00521,
      },
      baseline050: {
        threshold: "prob >= 0.50 (uncalibrated baseline)",
        accuracy: 0.92299,
        precision: 0.96316,
        recall: 0.87962,
        f1: 0.91949,
        fpr: 0.03365,
      },
    },
  });
}
