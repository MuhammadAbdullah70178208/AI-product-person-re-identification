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
      testAccuracy: 0.92867,
      testF1: 0.92715,
    },
  });
}
