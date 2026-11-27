"use client";

import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { TruthChartPoint } from "@/lib/types";

interface HeroTruthChartProps {
  points: TruthChartPoint[];
  currentProb: number;
  activeTopic: string;
  isStreaming?: boolean;
  audioAmplitude?: number;
  hasChecking?: boolean;
  lastVerdictPulse?: { id: string; color: "green" | "red" } | null;
  onSelectClaimId?: (claimId: string) => void;
}

interface SampledNode {
  x: number;
  y: number;
  prob: number;
  anchorIdx: number;
  point: TruthChartPoint;
}

function formatClock(timestampMs: number, elapsedSec: number): string {
  if (elapsedSec <= 0.05) return "00:00";
  const mins = Math.floor(elapsedSec / 60);
  const secs = Math.floor(elapsedSec % 60);
  const rel = `${String(mins).padStart(2, "0")}:${String(secs).padStart(2, "0")}`;
  const d = new Date(timestampMs);
  if (Number.isNaN(d.getTime())) return rel;
  return `${rel} · ${d.toLocaleTimeString([], {
    hour12: false,
    hour: "2-digit",
    minute: "2-digit",
    second: "2-digit",
  })}`;
}

function extractShortSubject(topic: string): string {
  const clean = topic.trim();
  if (!clean) return "Live Stream";
  const short = clean.split(/\s+(?:—|–|\||:|-)\s+/)[0].trim();
  return short.length > 34 ? `${short.slice(0, 32)}…` : short;
}

function marketMicroWave(seed: number, t: number, amplitude: number, livePhase: number): number {
  const w1 = Math.sin(t * Math.PI * 2.0 + seed * 1.73 + livePhase * 0.45) * 0.56;
  const w2 = Math.sin(t * Math.PI * 5.0 + seed * 3.11 - livePhase * 0.25) * 0.28;
  const w3 = Math.cos(t * Math.PI * 9.0 + seed * 0.97) * 0.16;
  const envelope = Math.sin(t * Math.PI);
  return (w1 + w2 + w3) * amplitude * envelope;
}

function buildSmoothSplinePath(pts: { x: number; y: number }[]): string {
  const n = pts.length;
  if (n === 0) return "";
  if (n === 1) return `M ${pts[0].x.toFixed(2)} ${pts[0].y.toFixed(2)}`;
  if (n === 2) {
    const dx = (pts[1].x - pts[0].x) * 0.42;
    return `M ${pts[0].x.toFixed(2)} ${pts[0].y.toFixed(2)} C ${(pts[0].x + dx).toFixed(
      2
    )} ${pts[0].y.toFixed(2)}, ${(pts[1].x - dx).toFixed(2)} ${pts[1].y.toFixed(
      2
    )}, ${pts[1].x.toFixed(2)} ${pts[1].y.toFixed(2)}`;
  }

  const dx: number[] = [];
  const slopes: number[] = [];
  for (let i = 0; i < n - 1; i++) {
    const dxi = Math.max(0.001, pts[i + 1].x - pts[i].x);
    dx.push(dxi);
    slopes.push((pts[i + 1].y - pts[i].y) / dxi);
  }

  const tangents: number[] = new Array(n).fill(0);
  tangents[0] = slopes[0] * 0.65;
  tangents[n - 1] = slopes[n - 2] * 0.65;
  for (let i = 1; i < n - 1; i++) {
    tangents[i] = slopes[i - 1] * slopes[i] <= 0 ? 0 : (slopes[i - 1] + slopes[i]) * 0.5;
  }

  const cmds: string[] = [`M ${pts[0].x.toFixed(2)} ${pts[0].y.toFixed(2)}`];
  for (let i = 0; i < n - 1; i++) {
    const p0 = pts[i];
    const p1 = pts[i + 1];
    const segDx = dx[i];
    cmds.push(
      `C ${(p0.x + segDx / 3).toFixed(2)} ${(p0.y + (tangents[i] * segDx) / 3).toFixed(2)}, ${(
        p1.x -
        segDx / 3
      ).toFixed(2)} ${(p1.y - (tangents[i + 1] * segDx) / 3).toFixed(2)}, ${p1.x.toFixed(
        2
      )} ${p1.y.toFixed(2)}`
    );
  }
  return cmds.join(" ");
}

export function HeroTruthChart({
  points,
  currentProb,
  activeTopic,
  isStreaming = false,
  audioAmplitude = 0,
  hasChecking = false,
  lastVerdictPulse = null,
  onSelectClaimId,
}: HeroTruthChartProps) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const [dims, setDims] = useState<{ width: number; height: number }>({
    width: 960,
    height: 190,
  });
  const [hoverSampleIdx, setHoverSampleIdx] = useState<number | null>(null);
  const [animPhase, setAnimPhase] = useState<number>(0);
  const [rollingProb, setRollingProb] = useState<number>(currentProb);
  const rollingProbRef = useRef<number>(currentProb);
  const ampRef = useRef<number>(audioAmplitude);

  useEffect(() => {
    ampRef.current = audioAmplitude;
  }, [audioAmplitude]);

  useEffect(() => {
    const el = containerRef.current;
    if (!el) return;
    const update = () => {
      const rect = el.getBoundingClientRect();
      if (rect.width > 0 && rect.height > 0) {
        setDims({ width: rect.width, height: rect.height });
      }
    };
    update();
    const ro = new ResizeObserver(update);
    ro.observe(el);
    return () => ro.disconnect();
  }, []);

  // 60fps requestAnimationFrame continuous chart heartbeat & live dashed projection advance
  useEffect(() => {
    let rafId = 0;
    let lastTs = performance.now();
    const tick = (now: number) => {
      const dt = Math.min(0.05, (now - lastTs) / 1000);
      lastTs = now;
      const speed = isStreaming || hasChecking ? 1.8 : 0.45;
      setAnimPhase((prev) => prev + dt * speed);
      rafId = requestAnimationFrame(tick);
    };
    rafId = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(rafId);
  }, [isStreaming, hasChecking]);

  const hoveredTargetProb =
    hoverSampleIdx !== null ? null : currentProb;

  // Fast odometer rolling counter for the hero probability readout
  useEffect(() => {
    if (hoveredTargetProb === null) return;
    const startVal = rollingProbRef.current;
    const endVal = hoveredTargetProb;
    if (Math.abs(endVal - startVal) < 0.05) {
      rollingProbRef.current = endVal;
      setRollingProb(endVal);
      return;
    }
    let rafId = 0;
    const startTs = performance.now();
    const duration = 340;
    const step = (now: number) => {
      const t = Math.min(1, (now - startTs) / duration);
      const eased = 1 - Math.pow(1 - t, 3);
      const val = startVal + (endVal - startVal) * eased;
      rollingProbRef.current = val;
      setRollingProb(val);
      if (t < 1) rafId = requestAnimationFrame(step);
    };
    rafId = requestAnimationFrame(step);
    return () => cancelAnimationFrame(rafId);
  }, [hoveredTargetProb]);

  const padLeft = 10;
  const padRight = 32;
  const padTop = 14;
  const padBottom = 18;

  const plotW = Math.max(120, dims.width - padLeft - padRight);
  const plotH = Math.max(80, dims.height - padTop - padBottom);

  const yForProb = useCallback(
    (p: number) => {
      const clamped = Math.max(2, Math.min(99, p));
      return padTop + ((100 - clamped) / 100) * plotH;
    },
    [plotH]
  );

  // Build continuous market curve samples (resolved curve + live acoustic tip + optional dashed checking projection)
  const { sampledNodes, anchorCoords, projectionPath } = useMemo(() => {
    const resolvedPoints = points.filter((p) => p.status !== "checking");
    const basePoints = resolvedPoints.length > 0 ? resolvedPoints : points;
    const usableW = hasChecking ? plotW * 0.87 : plotW * 0.96;

    if (basePoints.length === 0) {
      return { sampledNodes: [] as SampledNode[], anchorCoords: [] as SampledNode[], projectionPath: "" };
    }

    const anchors =
      basePoints.length === 1
        ? [
            basePoints[0],
            { ...basePoints[0], id: `${basePoints[0].id}-live`, elapsedSec: Math.max(1, animPhase) },
          ]
        : basePoints;

    const m = anchors.length;
    const rawAnchors = anchors.map((pt, idx) => ({
      x: padLeft + (idx / Math.max(1, m - 1)) * usableW,
      prob: pt.prob,
      point: pt,
      anchorIdx: Math.min(idx, basePoints.length - 1),
    }));

    const samples: SampledNode[] = [];
    const anchorOut: SampledNode[] = [];
    const stepsPerSeg = Math.max(8, Math.min(20, Math.round(32 / Math.max(1, m - 1))));
    const liveJitterAmp = 0.4 + ampRef.current * 0.45;

    for (let i = 0; i < m - 1; i++) {
      const a0 = rawAnchors[i];
      const a1 = rawAnchors[i + 1];
      const seed = (i + 1) * 13.37;
      const isLastSeg = i === m - 2;
      const amp = isLastSeg
        ? Math.max(0.45, liveJitterAmp)
        : Math.min(1.6, 0.65 + Math.abs(a1.prob - a0.prob) * 0.025);

      for (let s = 0; s < stepsPerSeg; s++) {
        const t = s / stepsPerSeg;
        const easeT = 0.5 - 0.5 * Math.cos(t * Math.PI);
        const baseProb = a0.prob + (a1.prob - a0.prob) * easeT;
        const micro =
          s === 0
            ? 0
            : marketMicroWave(seed, t, amp, isLastSeg ? animPhase : animPhase * 0.15);
        const pVal = Math.max(3, Math.min(99, baseProb + micro));
        const node: SampledNode = {
          x: a0.x + (a1.x - a0.x) * t,
          y: yForProb(pVal),
          prob: s === 0 ? a0.prob : pVal,
          anchorIdx: t < 0.55 ? a0.anchorIdx : a1.anchorIdx,
          point: t < 0.55 ? a0.point : a1.point,
        };
        samples.push(node);
        if (s === 0) anchorOut.push(node);
      }
    }

    const lastA = rawAnchors[m - 1];
    // Subtle ±0.4% acoustic breathing right on the leading live tip
    const tipBreath =
      (isStreaming ? Math.sin(animPhase * 2.4) * (0.35 + ampRef.current * 0.35) : Math.sin(animPhase * 1.1) * 0.18);
    const tipProb = Math.max(3, Math.min(99, lastA.prob + tipBreath));
    const finalNode: SampledNode = {
      x: lastA.x,
      y: yForProb(tipProb),
      prob: lastA.prob,
      anchorIdx: lastA.anchorIdx,
      point: lastA.point,
    };
    samples.push(finalNode);
    anchorOut.push(finalNode);

    // Animated dashed projection line while a claim is actively verifying
    let proj = "";
    if (hasChecking) {
      const endX = padLeft + plotW * 0.965;
      const midX = (finalNode.x + endX) * 0.5;
      const waveY = finalNode.y + Math.sin(animPhase * 3.2) * 3.0;
      proj = `M ${finalNode.x.toFixed(2)} ${finalNode.y.toFixed(2)} Q ${midX.toFixed(
        2
      )} ${waveY.toFixed(2)}, ${endX.toFixed(2)} ${finalNode.y.toFixed(2)}`;
    }

    return { sampledNodes: samples, anchorCoords: anchorOut, projectionPath: proj };
  }, [points, plotW, yForProb, animPhase, isStreaming, hasChecking]);

  const smoothLinePath = useMemo(() => buildSmoothSplinePath(sampledNodes), [sampledNodes]);

  const smoothAreaPath = useMemo(() => {
    if (!smoothLinePath || sampledNodes.length < 2) return "";
    const first = sampledNodes[0];
    const last = sampledNodes[sampledNodes.length - 1];
    const bottomY = (padTop + plotH).toFixed(2);
    return `${smoothLinePath} L ${last.x.toFixed(2)} ${bottomY} L ${first.x.toFixed(2)} ${bottomY} Z`;
  }, [smoothLinePath, sampledNodes, plotH]);

  const strokeStops = useMemo(() => {
    if (anchorCoords.length < 2) {
      return [
        { offset: "0%", color: "#22C55E" },
        { offset: "100%", color: "#22C55E" },
      ];
    }
    const minX = anchorCoords[0].x;
    const spanX = Math.max(1, anchorCoords[anchorCoords.length - 1].x - minX);
    return anchorCoords.map((ac, idx) => {
      const pct = Math.max(0, Math.min(100, ((ac.x - minX) / spanX) * 100));
      let color = "#22C55E";
      if (ac.point.status === "DISPUTED" || (idx > 0 && ac.prob < 55)) {
        color = "#EF4444";
      } else if (ac.point.status === "UNVERIFIABLE") {
        color = ac.prob < 55 ? "#EF4444" : "#22C55E";
      }
      return { offset: `${pct.toFixed(1)}%`, color };
    });
  }, [anchorCoords]);

  const handleMouseMove = useCallback(
    (e: React.MouseEvent<SVGSVGElement>) => {
      if (sampledNodes.length === 0) return;
      const rect = e.currentTarget.getBoundingClientRect();
      const mouseX = e.clientX - rect.left;
      let bestIdx = 0;
      let bestDist = Infinity;
      sampledNodes.forEach((s, idx) => {
        const d = Math.abs(s.x - mouseX);
        if (d < bestDist) {
          bestDist = d;
          bestIdx = idx;
        }
      });
      setHoverSampleIdx(bestIdx);
    },
    [sampledNodes]
  );

  const hoveredSample =
    hoverSampleIdx !== null && sampledNodes[hoverSampleIdx]
      ? sampledNodes[hoverSampleIdx]
      : null;
  const hoveredPoint = hoveredSample?.point ?? null;

  const shownProb = hoveredPoint ? hoveredPoint.prob : rollingProb;
  const netDelta = shownProb - 80;
  const isOverallFalseZone = shownProb < 55;
  const lastSample = sampledNodes.length > 0 ? sampledNodes[sampledNodes.length - 1] : null;
  const shortTopic = extractShortSubject(activeTopic);
  const beaconColor = hasChecking ? "#FFFFFF" : isOverallFalseZone ? "#EF4444" : "#22C55E";

  return (
    <section
      aria-label="Live Truth Probability Chart"
      className="relative flex h-[39vh] min-h-[250px] max-h-[370px] w-full flex-col overflow-hidden border-b border-white/[0.08] bg-[#000000] px-5 pt-4 pb-2 select-none"
    >
      {/* Subtle Ambient Radial Verdict Glow Pulse Behind Hero Readout */}
      {lastVerdictPulse && (
        <div
          key={lastVerdictPulse.id}
          aria-hidden="true"
          style={{
            background:
              lastVerdictPulse.color === "green"
                ? "radial-gradient(circle at 12% 28%, rgba(34,197,94,0.34), transparent 55%)"
                : "radial-gradient(circle at 12% 28%, rgba(239,68,68,0.36), transparent 55%)",
          }}
          className="pointer-events-none absolute inset-0 animate-ambient-glow"
        />
      )}

      <div className="relative z-10 mx-auto flex h-full w-full max-w-[1440px] flex-col">
        {/* Clean Tight-Tracked Fey / Linear Metric Header (Zero Legend Dots) */}
        <div className="flex items-start justify-between gap-4">
          <div>
            <div className="flex items-center gap-2.5">
              <h1 className="text-[13px] font-medium tracking-[-0.02em] text-[#71717A]">
                Truth Probability
              </h1>
              <span
                data-testid="hero-topic-pill"
                className="rounded-md border border-white/[0.08] bg-[#0A0A0A] px-2 py-0.5 text-[11.5px] font-medium tracking-[-0.01em] text-[#FFFFFF]"
              >
                {shortTopic}
              </span>
            </div>

            <div className="mt-0.5 flex items-baseline gap-3">
              <span
                data-testid="hero-truth-readout"
                className="text-5xl font-semibold tracking-[-0.03em] tabular-nums text-[#FFFFFF]"
              >
                {Math.round(shownProb)}%
              </span>
              <span
                className={`text-[12.5px] font-medium tracking-[-0.01em] tabular-nums ${
                  netDelta > 0.5
                    ? "text-[#22C55E]"
                    : netDelta < -0.5
                    ? "text-[#EF4444]"
                    : "text-[#71717A]"
                }`}
              >
                {netDelta > 0.5
                  ? `+${Math.round(netDelta)}% vs baseline`
                  : netDelta < -0.5
                  ? `${Math.round(netDelta)}% vs baseline`
                  : "Baseline 80%"}
              </span>
            </div>
          </div>
        </div>

        {/* Pure Razor-Sharp Continuous Market Curve (Zero Historical Vertex Dots) */}
        <div ref={containerRef} className="relative mt-2 flex-1 min-h-0 w-full">
          <svg
            width={dims.width}
            height={dims.height}
            className="h-full w-full overflow-visible cursor-crosshair"
            onMouseMove={handleMouseMove}
            onMouseLeave={() => setHoverSampleIdx(null)}
            onClick={() => {
              if (hoveredPoint?.claimId && onSelectClaimId) {
                onSelectClaimId(hoveredPoint.claimId);
              }
            }}
          >
            <defs>
              <linearGradient id="truthAreaGreen" x1="0" y1="0" x2="0" y2="1">
                <stop offset="0%" stopColor="#22C55E" stopOpacity="0.16" />
                <stop offset="82%" stopColor="#22C55E" stopOpacity="0.02" />
                <stop offset="100%" stopColor="#22C55E" stopOpacity="0.0" />
              </linearGradient>
              <linearGradient id="truthAreaRed" x1="0" y1="0" x2="0" y2="1">
                <stop offset="0%" stopColor="#EF4444" stopOpacity="0.18" />
                <stop offset="82%" stopColor="#EF4444" stopOpacity="0.02" />
                <stop offset="100%" stopColor="#EF4444" stopOpacity="0.0" />
              </linearGradient>
              <linearGradient
                id="truthStrokeGradient"
                gradientUnits="userSpaceOnUse"
                x1={padLeft}
                y1="0"
                x2={Math.max(padLeft + 10, padLeft + plotW * 0.96)}
                y2="0"
              >
                {strokeStops.map((st, idx) => (
                  <stop key={`stop-${idx}`} offset={st.offset} stopColor={st.color} />
                ))}
              </linearGradient>
            </defs>

            {/* Subtle Horizontal Reference Gridlines */}
            {[100, 80, 50, 20].map((level) => {
              const y = yForProb(level);
              return (
                <g key={level}>
                  <line
                    x1={padLeft}
                    y1={y}
                    x2={dims.width - padRight}
                    y2={y}
                    stroke={
                      level === 80 ? "rgba(255,255,255,0.08)" : "rgba(255,255,255,0.03)"
                    }
                    strokeDasharray={level === 80 ? "3 5" : undefined}
                    strokeWidth="1"
                  />
                  <text
                    x={dims.width - 2}
                    y={y + 3}
                    textAnchor="end"
                    fill="#71717A"
                    fontSize="10"
                    className="tabular-nums"
                  >
                    {level}%
                  </text>
                </g>
              );
            })}

            {/* Smooth Gradient Under-Fill */}
            {smoothAreaPath && (
              <path
                d={smoothAreaPath}
                fill={isOverallFalseZone ? "url(#truthAreaRed)" : "url(#truthAreaGreen)"}
              />
            )}

            {/* Pure Continuous Market Curve (Zero Vertex Circles) */}
            {smoothLinePath && (
              <path
                d={smoothLinePath}
                fill="none"
                stroke="url(#truthStrokeGradient)"
                strokeWidth="2.1"
                strokeLinecap="round"
                strokeLinejoin="round"
              />
            )}

            {/* Animated Dashed Projection Line While Actively Verifying a Claim */}
            {projectionPath && (
              <path
                d={projectionPath}
                fill="none"
                stroke="rgba(255,255,255,0.75)"
                strokeWidth="1.75"
                strokeDasharray="5 5"
                strokeDashoffset={(-animPhase * 28).toFixed(1)}
                strokeLinecap="round"
              />
            )}

            {/* Single Glowing Live Sonar Beacon at the Current Leading Tip (rAF radius pulse, never flies out) */}
            {lastSample && (() => {
              const pulseCycle = (animPhase * 0.55) % 1;
              const easedCycle = 1 - Math.pow(1 - pulseCycle, 2.2);
              const sonarRadius = 4 + easedCycle * 11;
              const sonarOpacity = (1 - easedCycle) * 0.55;
              return (
                <g>
                  <circle
                    cx={lastSample.x}
                    cy={lastSample.y}
                    r={sonarRadius}
                    fill="none"
                    stroke={beaconColor}
                    strokeWidth="1.5"
                    opacity={sonarOpacity}
                  />
                  <circle
                    cx={lastSample.x}
                    cy={lastSample.y}
                    r="3.8"
                    fill={beaconColor}
                    stroke="#000000"
                    strokeWidth="1.4"
                  />
                </g>
              );
            })()}

            {/* Interactive Hover Crosshair + Single Scrubber Dot */}
            {hoveredSample && (
              <g pointerEvents="none">
                <line
                  x1={hoveredSample.x}
                  y1={padTop}
                  x2={hoveredSample.x}
                  y2={padTop + plotH}
                  stroke="rgba(255,255,255,0.22)"
                  strokeWidth="1"
                />
                <line
                  x1={padLeft}
                  y1={hoveredSample.y}
                  x2={dims.width - padRight}
                  y2={hoveredSample.y}
                  stroke="rgba(255,255,255,0.09)"
                  strokeDasharray="2 3"
                  strokeWidth="1"
                />
                <circle
                  cx={hoveredSample.x}
                  cy={hoveredSample.y}
                  r="4.5"
                  fill={
                    hoveredPoint?.status === "DISPUTED"
                      ? "#EF4444"
                      : hoveredPoint?.status === "VERIFIED" ||
                        hoveredPoint?.status === "baseline"
                      ? "#22C55E"
                      : "#FFFFFF"
                  }
                  stroke="#FFFFFF"
                  strokeWidth="1.5"
                />
              </g>
            )}
          </svg>

          {/* Dark Floating Tooltip Card */}
          {hoveredSample && hoveredPoint && (
            <div
              style={{
                left: `${Math.min(
                  Math.max(12, hoveredSample.x - 140),
                  Math.max(12, dims.width - 310)
                )}px`,
                top: `${Math.max(4, hoveredSample.y - 96)}px`,
              }}
              className="pointer-events-none absolute z-30 w-72 rounded-lg border border-white/[0.12] bg-[#0A0A0A] p-3 shadow-2xl"
            >
              <div className="flex items-center justify-between text-[11px] text-[#71717A] tabular-nums">
                <span>{formatClock(hoveredPoint.timestampMs, hoveredPoint.elapsedSec)}</span>
                <span
                  className={`font-semibold ${
                    hoveredPoint.status === "VERIFIED"
                      ? "text-[#22C55E]"
                      : hoveredPoint.status === "DISPUTED"
                      ? "text-[#EF4444]"
                      : "text-[#FFFFFF]"
                  }`}
                >
                  {hoveredPoint.status === "baseline"
                    ? "80% Baseline"
                    : hoveredPoint.status === "checking"
                    ? `${Math.round(hoveredPoint.prob)}% · Verifying`
                    : `${Math.round(hoveredPoint.prevProb)}% → ${Math.round(hoveredPoint.prob)}% (${
                        hoveredPoint.delta > 0
                          ? `+${Math.round(hoveredPoint.delta)}%`
                          : `${Math.round(hoveredPoint.delta)}%`
                      })`}
                </span>
              </div>

              <p className="mt-1.5 line-clamp-2 text-[12px] font-medium leading-snug tracking-[-0.01em] text-[#FFFFFF]">
                {hoveredPoint.claimText}
              </p>

              {hoveredPoint.sourceDomain && (
                <div className="mt-1.5 truncate text-[11px] text-[#71717A]">
                  Source: <span className="text-[#FFFFFF]">{hoveredPoint.sourceDomain}</span>
                  {hoveredPoint.sourceTitle ? ` · ${hoveredPoint.sourceTitle}` : ""}
                </div>
              )}
            </div>
          )}
        </div>
      </div>
    </section>
  );
}
