import type { Metadata, Viewport } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "Abdullah Re-ID Workbench · CVPR 2015",
  description:
    "On-device Person Re-Identification workbench for photos and videos powered by INT8 ONNX Runtime Web.",
  manifest: "/manifest.json",
  appleWebApp: {
    capable: true,
    statusBarStyle: "default",
    title: "Abdullah Re-ID",
  },
  icons: {
    icon: [
      { url: "/icons/icon-192.png?v=12", sizes: "192x192", type: "image/png" },
      { url: "/favicon.ico?v=12", sizes: "48x48" },
    ],
    shortcut: "/favicon.ico?v=12",
    apple: "/icons/icon-192.png?v=12",
  },
};

export const viewport: Viewport = {
  themeColor: "#006763",
  width: "device-width",
  initialScale: 1,
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="en">
      <head>
        <link rel="preconnect" href="https://fonts.googleapis.com" />
        <link rel="preconnect" href="https://fonts.gstatic.com" crossOrigin="anonymous" />
        <link
          href="https://fonts.googleapis.com/css2?family=Recursive:wght@400;500;600&family=Spline+Sans+Mono:wght@500;600&family=Zilla+Slab:wght@600&display=swap"
          rel="stylesheet"
        />
      </head>
      <body className="min-h-screen antialiased selection:bg-primary/15 selection:text-primary">
        {children}
      </body>
    </html>
  );
}
