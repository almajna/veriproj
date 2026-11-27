import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "VERITAS-LOOP — Live Truth Tracker",
  description:
    "Real-time factual claim tracker with mid-sentence Parallel verification and closed-loop AssemblyAI Streaming v3 adaptation.",
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="en" className="dark">
      <body className="min-h-screen bg-[#000000] text-[#FFFFFF] antialiased selection:bg-white/20 selection:text-white">
        {children}
      </body>
    </html>
  );
}
