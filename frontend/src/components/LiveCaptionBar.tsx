"use client";

import React from "react";
import { TranscriptTurn } from "@/lib/types";

interface LiveCaptionBarProps {
  latestTurn: TranscriptTurn | null;
  isStreaming: boolean;
  micLevels: number[];
}

function escapeRegExp(s: string): string {
  return s.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
}

function renderSingleLineWords(turn: TranscriptTurn): React.ReactNode {
  const words = turn.transcript.trim().split(/\s+/).filter(Boolean);
  const tail = words.slice(-22).join(" ");
  const boosted = turn.boosted_terms_matched || [];
  if (boosted.length === 0) {
    return tail;
  }

  const sorted = [...boosted].sort((a, b) => b.length - a.length);
  const pattern = new RegExp(`(${sorted.map(escapeRegExp).join("|")})`, "gi");
  const parts = tail.split(pattern);

  return parts.map((part, i) => {
    const isBoosted = sorted.some((t) => t.toLowerCase() === part.toLowerCase());
    if (isBoosted) {
      return (
        <span
          key={`cap-b-${i}`}
          className="mx-0.5 rounded bg-white/[0.08] px-1.5 py-0.5 text-[#FFFFFF] font-medium"
          title="Boosted via closed-loop UpdateConfiguration"
        >
          {part}
        </span>
      );
    }
    return <React.Fragment key={`cap-t-${i}`}>{part}</React.Fragment>;
  });
}

export function LiveCaptionBar({
  latestTurn,
  isStreaming,
  micLevels,
}: LiveCaptionBarProps) {
  const hasLeadingEllipsis =
    Boolean(latestTurn?.transcript) &&
    latestTurn!.transcript.trim().split(/\s+/).filter(Boolean).length > 22;

  return (
    <footer
      data-testid="live-caption-bar"
      className="relative h-11 w-full shrink-0 bg-[#0A0A0A] px-5 select-none"
    >
      {/* Ultra-thin 1.5px Live Audio-Reactive Equalizer Hairline Along Top Edge */}
      <div
        aria-hidden="true"
        className="pointer-events-none absolute inset-x-0 top-0 flex h-[1.5px] w-full items-stretch bg-white/[0.08]"
      >
        {micLevels.map((lvl, idx) => {
          const norm = Math.max(0, Math.min(1, (lvl - 12) / 88));
          const opacity = isStreaming ? Math.max(0.08, norm * 0.95) : 0.04;
          const color = norm > 0.45 ? "#22C55E" : "#FFFFFF";
          return (
            <span
              key={idx}
              style={{
                backgroundColor: color,
                opacity,
                transform: `scaleY(${isStreaming ? 1 + norm * 1.4 : 1})`,
              }}
              className="flex-1 transition-all duration-75"
            />
          );
        })}
      </div>

      <div className="mx-auto flex h-full max-w-[1440px] items-center gap-3 overflow-hidden">
        <span className="shrink-0 text-[12px] font-medium tracking-[-0.02em] text-[#71717A]">
          Live Caption
        </span>

        <div className="h-3.5 w-px bg-white/[0.08] shrink-0" />

        <div className="flex-1 truncate text-[13px] tracking-[-0.01em] text-[#FFFFFF]">
          {latestTurn && latestTurn.transcript.trim() ? (
            <span>
              {hasLeadingEllipsis && <span className="mr-1 text-[#71717A]">…</span>}
              {renderSingleLineWords(latestTurn)}
              {!latestTurn.end_of_turn && (
                <span className="ml-1 inline-block h-3.5 w-1 translate-y-0.5 bg-[#FFFFFF] animate-pulse" />
              )}
            </span>
          ) : (
            <span className="text-[#71717A]">
              {isStreaming
                ? "Listening for speech…"
                : "Select Share Tab Audio, Start Mic, or Stream Clip to begin."}
            </span>
          )}
        </div>
      </div>
    </footer>
  );
}
