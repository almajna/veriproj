"use client";

import React from "react";
import { Play, SplitSquareHorizontal, X, Zap } from "lucide-react";
import {
  FeedbackUpdateDiff,
  TelemetrySnapshot,
  TranscriptTurn,
} from "@/lib/types";
import { HUDMode } from "./TopTelemetryBar";

interface StatsDrawerProps {
  open: boolean;
  onClose: () => void;
  telemetry: TelemetrySnapshot;
  mode: HUDMode;
  onSelectMode: (mode: HUDMode) => void;
  dynamicKeyterms: boolean;
  onToggleDynamicKeyterms: () => void;
  isStreaming: boolean;
  onRunDemoFixture: () => void;
  activeKeyterms: string[];
  recentInjectedTerms: Set<string>;
  latestFeedbackDiff: FeedbackUpdateDiff | null;
  turns: TranscriptTurn[];
  staticTurns: TranscriptTurn[];
  activeMediaUrl: string | null;
  audioRef: React.RefObject<HTMLAudioElement | null>;
}

function fmtMs(val: number): string {
  if (!val || val <= 0) return "—";
  return `${Math.round(val)}ms`;
}

export function StatsDrawer({
  open,
  onClose,
  telemetry,
  mode,
  onSelectMode,
  dynamicKeyterms,
  onToggleDynamicKeyterms,
  isStreaming,
  onRunDemoFixture,
  activeKeyterms,
  recentInjectedTerms,
  latestFeedbackDiff,
  turns,
  staticTurns,
  activeMediaUrl,
  audioRef,
}: StatsDrawerProps) {
  const { waterfall, cost } = telemetry;

  const staticMap = new Map<number, TranscriptTurn>();
  for (const t of staticTurns) {
    staticMap.set(t.turn_order, t);
  }
  const abDiffs = turns.filter((t) => {
    const s = staticMap.get(t.turn_order);
    return s && s.transcript !== t.transcript;
  });

  return (
    <>
      {/* Hidden synced audio element so Replay Clip audio always plays even when drawer is closed */}
      <audio ref={audioRef} src={activeMediaUrl || undefined} className="hidden" />

      {open && (
        <div className="fixed inset-0 z-50 flex justify-end">
          {/* Backdrop */}
          <div
            onClick={onClose}
            className="fixed inset-0 bg-black/70 backdrop-blur-[1px]"
            aria-hidden="true"
          />

          {/* Slide-over Panel */}
          <aside
            role="dialog"
            aria-label="Engineering Stats & Controls"
            data-testid="stats-drawer"
            className="relative z-10 flex h-full w-full max-w-md flex-col border-l border-white/[0.08] bg-[#0A0A0A] text-[#FFFFFF]"
          >
            {/* Header */}
            <div className="flex items-center justify-between border-b border-white/[0.08] px-5 py-3.5">
              <div>
                <h2 className="text-[14px] font-semibold tracking-[-0.02em] text-[#FFFFFF]">
                  System Telemetry
                </h2>
                <p className="text-[11.5px] text-[#71717A]">
                  {cost.speech_model} · Parallel /v1/decisions
                </p>
              </div>
              <button
                type="button"
                onClick={onClose}
                aria-label="Close stats drawer"
                className="rounded-md border border-white/[0.08] bg-[#000000] p-1.5 text-[#71717A] hover:text-[#FFFFFF] transition"
              >
                <X className="h-4 w-4" />
              </button>
            </div>

            <div className="flex-1 overflow-y-auto p-5 space-y-5">
              {/* Simulation & Closed-Loop Controls */}
              <div className="space-y-2.5">
                <div className="text-[12px] font-medium tracking-[-0.02em] text-[#71717A]">
                  Controls &amp; Benchmark Modes
                </div>

                <div className="grid grid-cols-2 gap-2">
                  <button
                    type="button"
                    data-testid="demo-fixture-btn"
                    disabled={isStreaming}
                    onClick={() => {
                      onRunDemoFixture();
                      onClose();
                    }}
                    className="flex items-center justify-center gap-1.5 rounded-lg border border-white/15 bg-[#000000] px-3 py-2 text-[11.5px] font-semibold text-[#FFFFFF] hover:border-white/35 disabled:opacity-40 transition"
                  >
                    <Play className="h-3 w-3 fill-current" />
                    Demo Replay Fixture
                  </button>

                  <button
                    type="button"
                    onClick={() =>
                      onSelectMode(mode === "ab_mode" ? "replay_clip" : "ab_mode")
                    }
                    className={`flex items-center justify-center gap-1.5 rounded-lg border px-3 py-2 text-[11.5px] font-medium transition ${
                      mode === "ab_mode"
                        ? "border-[#22C55E]/40 bg-[#22C55E]/15 text-[#22C55E]"
                        : "border-white/[0.08] bg-[#000000] text-[#71717A] hover:text-[#FFFFFF]"
                    }`}
                  >
                    <SplitSquareHorizontal className="h-3.5 w-3.5" />
                    A/B Mode: {mode === "ab_mode" ? "ON" : "OFF"}
                  </button>
                </div>

                <button
                  type="button"
                  onClick={onToggleDynamicKeyterms}
                  className={`flex w-full items-center justify-between rounded-lg border px-3 py-2 text-[11.5px] font-medium transition ${
                    dynamicKeyterms
                      ? "border-[#22C55E]/35 bg-[#22C55E]/10 text-[#22C55E]"
                      : "border-white/[0.08] bg-[#000000] text-[#71717A]"
                  }`}
                >
                  <span className="flex items-center gap-1.5">
                    <Zap className="h-3.5 w-3.5" />
                    Closed-Loop Dynamic Keyterms
                  </span>
                  <span>{dynamicKeyterms ? "ON" : "OFF"}</span>
                </button>
              </div>

              {/* Per-Stage Latency Waterfall */}
              <div className="space-y-2 border-t border-white/[0.08] pt-4">
                <div className="flex items-center justify-between text-[12px] font-medium tracking-[-0.02em] text-[#71717A]">
                  <span>Latency Waterfall (p50 / p95)</span>
                  <span className="tabular-nums">Dedup saved: {telemetry.claims_suppressed_dedup}</span>
                </div>

                <div className="grid grid-cols-2 gap-2 tabular-nums">
                  {[
                    { label: "STT Partial/Turn", stat: waterfall.stt },
                    { label: "Claim Gate", stat: waterfall.gate },
                    { label: "Parallel Verify", stat: waterfall.verify },
                    { label: "Glass-to-Glass", stat: waterfall.total },
                  ].map((item) => (
                    <div
                      key={item.label}
                      className="rounded-lg border border-white/[0.08] bg-[#000000] p-2.5"
                    >
                      <div className="text-[10.5px] text-[#71717A]">{item.label}</div>
                      <div className="mt-0.5 text-[15px] font-semibold text-[#FFFFFF]">
                        {fmtMs(item.stat.p50_ms)}
                        <span className="ml-1.5 text-[11px] font-normal text-[#71717A]">
                          p95 {fmtMs(item.stat.p95_ms)}
                        </span>
                      </div>
                    </div>
                  ))}
                </div>
              </div>

              {/* Live Session Cost Meter */}
              <div className="space-y-2 border-t border-white/[0.08] pt-4">
                <div className="text-[12px] font-medium tracking-[-0.02em] text-[#71717A]">
                  Session Cost
                </div>

                <div className="rounded-lg border border-white/[0.08] bg-[#000000] p-3 tabular-nums">
                  <div className="flex items-baseline justify-between">
                    <span className="text-[20px] font-semibold text-[#FFFFFF]">
                      ${cost.total_usd.toFixed(4)}
                    </span>
                    <span className="text-[11px] text-[#71717A]">
                      ~${cost.projected_hourly_usd.toFixed(2)}/hr projected
                    </span>
                  </div>
                  <div className="mt-1.5 flex items-center justify-between text-[11px] text-[#71717A]">
                    <span>AssemblyAI: ${cost.assemblyai_usd.toFixed(4)}</span>
                    <span>Parallel: ${cost.parallel_usd.toFixed(4)}</span>
                    <span>Decisions: {cost.decisions_requests}</span>
                  </div>
                </div>
              </div>

              {/* Live Vocabulary (keyterms_prompt + prompt) */}
              <div className="space-y-2 border-t border-white/[0.08] pt-4">
                <div className="flex items-center justify-between text-[12px] font-medium tracking-[-0.02em] text-[#71717A]">
                  <span>Live Vocabulary (keyterms_prompt)</span>
                  <span className="tabular-nums text-[#FFFFFF]">
                    {activeKeyterms.length} / 100 · {telemetry.keyterm_updates_sent} updates
                  </span>
                </div>

                {latestFeedbackDiff?.updated_prompt && (
                  <div className="rounded-lg border border-white/[0.08] bg-[#000000] p-2.5 text-[11px] text-[#71717A]">
                    <span className="font-semibold text-[#FFFFFF]">prompt: </span>
                    &ldquo;{latestFeedbackDiff.updated_prompt}&rdquo;
                  </div>
                )}

                {activeKeyterms.length === 0 ? (
                  <p className="text-[11.5px] text-[#71717A]">
                    No keyterms seeded yet. Tab title context (t=0) and Parallel web citations populate this registry automatically.
                  </p>
                ) : (
                  <div className="flex flex-wrap gap-1.5">
                    {activeKeyterms.map((term) => {
                      const isNew = recentInjectedTerms.has(term);
                      return (
                        <span
                          key={term}
                          className={`inline-flex items-center gap-1 rounded border px-2 py-0.5 text-[11px] ${
                            isNew
                              ? "animate-keyterm-flash border-[#22C55E]/60 text-[#22C55E]"
                              : "border-white/[0.08] bg-[#000000] text-[#FFFFFF]"
                          }`}
                        >
                          {term}
                        </span>
                      );
                    })}
                  </div>
                )}
              </div>

              {/* A/B Mode Transcript Diffs */}
              {mode === "ab_mode" && (
                <div className="space-y-2 border-t border-white/[0.08] pt-4">
                  <div className="text-[12px] font-medium tracking-[-0.02em] text-[#71717A]">
                    A/B Static vs. Closed-Loop Diffs ({abDiffs.length})
                  </div>
                  {abDiffs.length === 0 ? (
                    <p className="text-[11.5px] text-[#71717A]">
                      Stream a clip or run Demo Replay Fixture in A/B Mode to compare unboosted vs. closed-loop transcripts.
                    </p>
                  ) : (
                    <div className="space-y-2">
                      {abDiffs.map((t) => {
                        const s = staticMap.get(t.turn_order);
                        return (
                          <div
                            key={t.turn_order}
                            className="rounded-lg border border-white/[0.08] bg-[#000000] p-2.5 text-[11.5px]"
                          >
                            <p className="line-through text-[#EF4444]/80">
                              {s?.transcript}
                            </p>
                            <p className="mt-1 text-[#22C55E]">{t.transcript}</p>
                          </div>
                        );
                      })}
                    </div>
                  )}
                </div>
              )}
            </div>
          </aside>
        </div>
      )}
    </>
  );
}
