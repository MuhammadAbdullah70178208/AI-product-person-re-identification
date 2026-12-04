"use client";

import dynamic from "next/dynamic";

const ReIDStudio = dynamic(() => import("@/components/ReIDStudio"), {
  ssr: false,
  loading: () => (
    <div className="flex min-h-screen items-center justify-center text-sm text-slate-400">
      Loading Person Re-ID Studio...
    </div>
  ),
});

export default function HomePage() {
  return <ReIDStudio />;
}
