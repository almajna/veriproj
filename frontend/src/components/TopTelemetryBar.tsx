"use client";

import React from "react";
import { Mic, Monitor, Play, Radio, SlidersHorizontal, Square } from "lucide-react";
import { EvalClipMeta } from "@/lib/types";

export type HUDMode = "capture_tab" | "live_mic" | "replay_clip" | "ab_mode";

interface TopTelemetryBarProps {
  mode: HUDMode;
  onSelectMode: (mode: HUDMode) => void;
  watchingTopic: string;
  onChangeWatchingTopic: (topic: string) => void;
  onCommitWatchingTopic: (topic: string) => void;
  wsConnected: boolean;
  isStreaming: boolean;
  clips: EvalClipMeta[];
  selectedClipId: string;
  onSelectClipId: (id: string) => void;
  onStartTabCapture: () => void;
  onStartLiveMic: () => void;
  onStartClipReplay: () => void;
  onStopSession: () => void;
  onOpenStatsDrawer: () => void;
  checkingCount: number;
}

export function TopTelemetryBar({
  mode,
  onSelectMode,
  watchingTopic,
  onChangeWatchingTopic,
  onCommitWatchingTopic,
  isStreaming,
  clips,
  selectedClipId,
  onSelectClipId,
  onStartTabCapture,
  onStartLiveMic,
  onStartClipReplay,
  onStopSession,
  onOpenStatsDrawer,
  checkingCount,
}: TopTelemetryBarProps) {
  const effectiveSource = mode === "ab_mode" ? "replay_clip" : mode;

  return (
    <header className="w-full border-b border-white/[0.08] bg-[#000000] px-5 py-2.5 select-none">
      <div className="mx-auto flex max-w-[1440px] flex-wrap items-center justify-between gap-3">
        {/* Left: Tight-tracked Fey/Linear Brand + Editable Watching Pill (No Status Dots) */}
        <div className="flex flex-wrap items-center gap-3">
          <span className="text-[15px] font-semibold tracking-[-0.02em] text-[#FFFFFF]">
            Veritas
          </span>

          <div className="h-4 w-px bg-white/[0.08]" />

          <label
            className="flex items-center gap-2 rounded-lg border border-white/[0.08] bg-[#0A0A0A] px-3 py-1 transition focus-within:border-white/25"
            title="Active video or stream subject (auto-detected from browser tab title or inferred from speech)"
          >
            <span className="text-[12px] font-medium tracking-[-0.01em] text-[#71717A]">
              Watching
            </span>
            <input
              type="text"
              data-testid="watching-topic-input"
              value={watchingTopic}
              placeholder="Auto-detect or enter subject"
              onChange={(e) => onChangeWatchingTopic(e.target.value)}
              onBlur={(e) => onCommitWatchingTopic(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === "Enter") {
                  e.currentTarget.blur();
                  onCommitWatchingTopic(watchingTopic);
                }
              }}
              className="w-48 sm:w-60 bg-transparent text-[12px] font-medium tracking-[-0.01em] text-[#FFFFFF] placeholder-[#71717A] focus:outline-none"
            />
          </label>

          {checkingCount > 0 && (
            <span className="text-[12px] font-medium tracking-[-0.01em] tabular-nums text-[#FFFFFF] animate-pulse">
              Verifying {checkingCount}
            </span>
          )}
        </div>

        {/* Right: Audio Mode Controls + Primary Action + Stats Drawer Toggle */}
        <div className="flex flex-wrap items-center gap-2">
          <div
            role="group"
            aria-label="Audio Source Mode"
            className="flex items-center rounded-lg border border-white/[0.08] bg-[#0A0A0A] p-0.5 text-[12px] tracking-[-0.01em]"
          >
            <button
              type="button"
              data-testid="capture-tab-mode-btn"
              onClick={() => onSelectMode("capture_tab")}
              className={`flex items-center gap-1.5 rounded-md px-2.5 py-1 transition ${
                effectiveSource === "capture_tab"
                  ? "bg-[#FFFFFF] text-[#000000] font-medium"
                  : "text-[#71717A] hover:text-[#FFFFFF]"
              }`}
            >
              <Monitor className="h-3.5 w-3.5" />
              Capture Browser Tab
            </button>
            <button
              type="button"
              onClick={() => onSelectMode("live_mic")}
              className={`flex items-center gap-1.5 rounded-md px-2.5 py-1 transition ${
                effectiveSource === "live_mic"
                  ? "bg-[#FFFFFF] text-[#000000] font-medium"
                  : "text-[#71717A] hover:text-[#FFFFFF]"
              }`}
            >
              <Mic className="h-3.5 w-3.5" />
              Live Mic
            </button>
            <button
              type="button"
              onClick={() => onSelectMode("replay_clip")}
              className={`flex items-center gap-1.5 rounded-md px-2.5 py-1 transition ${
                effectiveSource === "replay_clip"
                  ? "bg-[#FFFFFF] text-[#000000] font-medium"
                  : "text-[#71717A] hover:text-[#FFFFFF]"
              }`}
            >
              <Radio className="h-3.5 w-3.5" />
              Replay Clip
            </button>
          </div>

          {effectiveSource === "replay_clip" && !isStreaming && clips.length > 0 && (
            <select
              aria-label="Select evaluation audio clip"
              value={selectedClipId}
              onChange={(e) => onSelectClipId(e.target.value)}
              className="max-w-[210px] truncate rounded-lg border border-white/[0.08] bg-[#0A0A0A] px-2.5 py-1.5 text-[12px] text-[#FFFFFF] focus:border-white/25 focus:outline-none"
            >
              {clips.map((c) => (
                <option key={c.clip_id} value={c.clip_id} className="bg-[#0A0A0A] text-[#FFFFFF]">
                  {c.title} ({Math.round(c.duration_seconds)}s)
                </option>
              ))}
            </select>
          )}

          {isStreaming ? (
            <button
              type="button"
              onClick={onStopSession}
              className="inline-flex items-center gap-1.5 rounded-lg border border-[#EF4444]/40 bg-[#EF4444]/15 px-3 py-1.5 text-[12px] font-medium text-[#EF4444] hover:bg-[#EF4444]/25 transition"
            >
              <Square className="h-3 w-3 fill-current" />
              Stop
            </button>
          ) : effectiveSource === "capture_tab" ? (
            <button
              type="button"
              data-testid="start-capture-tab-btn"
              onClick={onStartTabCapture}
              className="inline-flex items-center gap-1.5 rounded-lg border border-[#22C55E]/40 bg-[#22C55E]/15 px-3 py-1.5 text-[12px] font-medium text-[#22C55E] hover:bg-[#22C55E]/25 transition"
            >
              <Monitor className="h-3.5 w-3.5" />
              Share Tab Audio
            </button>
          ) : effectiveSource === "live_mic" ? (
            <button
              type="button"
              onClick={onStartLiveMic}
              className="inline-flex items-center gap-1.5 rounded-lg border border-[#22C55E]/40 bg-[#22C55E]/15 px-3 py-1.5 text-[12px] font-medium text-[#22C55E] hover:bg-[#22C55E]/25 transition"
            >
              <Mic className="h-3.5 w-3.5" />
              Start Mic
            </button>
          ) : (
            <button
              type="button"
              disabled={!selectedClipId}
              onClick={onStartClipReplay}
              className="inline-flex items-center gap-1.5 rounded-lg border border-[#22C55E]/40 bg-[#22C55E]/15 px-3 py-1.5 text-[12px] font-medium text-[#22C55E] hover:bg-[#22C55E]/25 disabled:opacity-40 transition"
            >
              <Play className="h-3 w-3 fill-current" />
              Stream Clip
            </button>
          )}

          <button
            type="button"
            data-testid="open-stats-btn"
            onClick={onOpenStatsDrawer}
            className="inline-flex items-center gap-1.5 rounded-lg border border-white/[0.08] bg-[#0A0A0A] px-2.5 py-1.5 text-[12px] font-medium text-[#71717A] hover:border-white/20 hover:text-[#FFFFFF] transition"
            title="Open telemetry, cost meter, Demo Replay Fixture, and Live Vocabulary"
          >
            <SlidersHorizontal className="h-3.5 w-3.5" />
            Stats
          </button>
        </div>
      </div>
    </header>
  );
}
