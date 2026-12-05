import { NextResponse } from "next/server";

export interface PredictionRecord {
  id: string;
  createdAt: string;
  mode: "photo" | "video_frame" | "video_scan";
  probSame: number;
  prediction: "SAME_PERSON" | "DIFFERENT_PEOPLE";
  latencyMs: number;
  modelVersion: string;
  isHelpful?: boolean;
}

// Lightweight in-memory store for serverless demo + browser localStorage sync.
// When DATABASE_URL (Neon/PostgreSQL) is configured in Vercel, swap to SQL persistence.
const globalStore = globalThis as unknown as {
  __reidPredictions?: PredictionRecord[];
};

function getStore(): PredictionRecord[] {
  if (!globalStore.__reidPredictions) {
    globalStore.__reidPredictions = [];
  }
  return globalStore.__reidPredictions;
}

export async function GET() {
  const rows = getStore();
  const total = rows.length;
  const sameCount = rows.filter((r) => r.prediction === "SAME_PERSON").length;
  const rated = rows.filter((r) => typeof r.isHelpful === "boolean");
  const helpful = rated.filter((r) => r.isHelpful === true).length;
  const avgLatencyMs =
    total > 0 ? Math.round(rows.reduce((acc, r) => acc + r.latencyMs, 0) / total) : null;

  return NextResponse.json({
    status: "ok",
    modelVersion: "abdullah-reid-int8-v1",
    storage: process.env.DATABASE_URL ? "postgres_configured" : "session_memory",
    totalPredictions: total,
    samePersonRate: total > 0 ? Number((sameCount / total).toFixed(4)) : null,
    meanLatencyMs: avgLatencyMs,
    feedbackCount: rated.length,
    helpfulRate: rated.length > 0 ? Number((helpful / rated.length).toFixed(4)) : null,
    recent: rows.slice(-10).reverse(),
  });
}

export async function POST(req: Request) {
  try {
    const body = await req.json();
    if (body.type === "feedback") {
      const target = getStore().find((r) => r.id === body.predictionId);
      if (target) {
        target.isHelpful = Boolean(body.isHelpful);
      }
      return NextResponse.json({ status: "recorded", predictionId: body.predictionId }, { status: 201 });
    }

    const probSame = Number(body.probSame);
    const latencyMs = Number(body.latencyMs);
    if (!Number.isFinite(probSame) || probSame < 0 || probSame > 1) {
      return NextResponse.json({ error: "probSame must be between 0 and 1" }, { status: 422 });
    }

    const record: PredictionRecord = {
      id: `pred_${Date.now()}_${Math.random().toString(36).slice(2, 7)}`,
      createdAt: new Date().toISOString(),
      mode: body.mode === "video_scan" || body.mode === "video_frame" ? body.mode : "photo",
      probSame,
      prediction: probSame >= 0.5 ? "SAME_PERSON" : "DIFFERENT_PEOPLE",
      latencyMs: Number.isFinite(latencyMs) ? Math.round(latencyMs) : 0,
      modelVersion: "abdullah-reid-int8-v1",
    };
    const store = getStore();
    store.push(record);
    if (store.length > 200) store.shift();

    return NextResponse.json(record, { status: 201 });
  } catch {
    return NextResponse.json({ error: "Invalid JSON payload" }, { status: 400 });
  }
}
