import { NextResponse } from "next/server";

export async function GET() {
  return NextResponse.json({
    status: "healthy",
    service: "Abdullah Re-ID INT8 Web & Video Studio",
    model: {
      name: "AbdullahReID-CVPR2015",
      parameters: 2308147,
      quantization: "UINT8",
      inputShape: [1, 3, 160, 60],
      testAccuracy: 0.80284,
      testF1: 0.81125,
    },
  });
}
