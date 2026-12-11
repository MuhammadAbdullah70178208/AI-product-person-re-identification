import type { Metadata, Viewport } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "Abdullah Re-ID Lab · Person Re-Identification Query Console",
  description:
    "On-device Person Re-Identification query & video console powered by ONNX Runtime Web.",
  manifest: "/manifest.json",
  appleWebApp: {
    capable: true,
    statusBarStyle: "default",
    title: "Abdullah Re-ID",
  },
  icons: {
    icon: [
      { url: "/icons/icon-192.png?v=13", sizes: "192x192", type: "image/png" },
      { url: "/favicon.ico?v=13", sizes: "48x48" },
    ],
    shortcut: "/favicon.ico?v=13",
    apple: "/icons/icon-192.png?v=13",
  },
};

export const viewport: Viewport = {
  themeColor: "#005590",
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
          href="https://fonts.googleapis.com/css2?family=Fira+Code:wght@400;500;600&family=Fira+Sans:wght@400;600;700&family=Geist:wght@400;600;700&display=swap"
          rel="stylesheet"
        />
      </head>
      <body className="min-h-screen antialiased selection:bg-primary/15 selection:text-primary">
        {children}
      </body>
    </html>
  );
}
