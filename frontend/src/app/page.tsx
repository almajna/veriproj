"use client";

import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { HUDMode, TopTelemetryBar } from "@/components/TopTelemetryBar";
import { HeroTruthChart } from "@/components/HeroTruthChart";
import { VerdictFeedPane } from "@/components/VerdictFeedPane";
import { LiveCaptionBar } from "@/components/LiveCaptionBar";
import { StatsDrawer } from "@/components/StatsDrawer";
import {
  ClaimDetectedEvent,
  ClaimVerdict,
  EvalClipMeta,
  FeedbackUpdateDiff,
  SessionEventEnvelope,
  TelemetrySnapshot,
  TranscriptTurn,
  TruthChartPoint,
} from "@/lib/types";

const BACKEND_HTTP =
  process.env.NEXT_PUBLIC_BACKEND_HTTP_URL || "http://127.0.0.1:8000";
const BACKEND_WS =
  process.env.NEXT_PUBLIC_BACKEND_WS_URL || "ws://127.0.0.1:8000/ws/session";

const EMPTY_TELEMETRY: TelemetrySnapshot = {
  waterfall: {
    stt: { p50_ms: 0, p95_ms: 0, last_ms: 0, count: 0 },
    gate: { p50_ms: 0, p95_ms: 0, last_ms: 0, count: 0 },
    verify: { p50_ms: 0, p95_ms: 0, last_ms: 0, count: 0 },
    total: { p50_ms: 0, p95_ms: 0, last_ms: 0, count: 0 },
  },
  cost: {
    total_usd: 0,
    assemblyai_usd: 0,
    parallel_usd: 0,
    llm_usd: 0,
    session_seconds: 0,
    speech_model: "assemblyai-stt-3-7-realtime-agent",
    decisions_requests: 0,
    extract_urls: 0,
    search_requests: 0,
    projected_hourly_usd: 0.45,
  },
  claims_detected: 0,
  claims_suppressed_dedup: 0,
  duplicate_dispatch_rate: 0,
  keyterm_updates_sent: 0,
  active_keyterm_count: 0,
};

const GENERIC_TRACK_LABEL_RE =
  /^(?:tab(?:\s*audio)?|chrome\s*tab(?:\s*audio)?|system(?:\s*audio)?|audio(?:\s*output|\s*input|\s*capture)?|screen(?:\s*\d+)?|entire\s*screen|display(?:\s*\d+)?|monitor(?:\s*\d+)?|window(?:\s*\d+)?|browser(?:\s*tab)?|google\s*chrome|chrome|chromium|mozilla\s*firefox|firefox|safari|microsoft\s*edge|edge|brave|arc|desktop|default|current\s*tab|share\s*tab\s*audio)$/i;

function extractCleanTabTopic(stream: MediaStream): string {
  const candidates = [
    ...stream.getVideoTracks().map((t) => t.label),
    ...stream.getAudioTracks().map((t) => t.label),
  ].filter(Boolean);

  for (const raw of candidates) {
    let label = raw.trim();
    if (
      !label ||
      /^(?:screen\s*:|window\s*:|web-contents-media-stream|tab-audio|isolated-element|default)/i.test(
        label
      )
    ) {
      continue;
    }
    label = label
      .replace(/^Tab:\s*/i, "")
      .replace(/\s*\((?:Audio|Tab Audio|System Audio|Chrome Tab)\)\s*$/i, "")
      .replace(
        /\s*(?:-|–|—|\|)\s*(?:YouTube|Google Chrome|Chromium|Microsoft Edge|Brave|Arc|Mozilla Firefox|Safari|Vimeo|Bloomberg|CNBC)\s*$/gi,
        ""
      )
      .replace(
        /\s*(?:-|–|—|\|)\s*(?:YouTube|Google Chrome|Chromium|Microsoft Edge|Brave|Arc|Mozilla Firefox|Safari)\s*$/gi,
        ""
      )
      .trim();

    if (!label || label.length < 2) {
      continue;
    }
    if (GENERIC_TRACK_LABEL_RE.test(label)) {
      continue;
    }
    if (/\b(?:tab\s+audio|system\s+audio)\b/i.test(label) && label.split(/\s+/).length <= 4) {
      continue;
    }
    return label.slice(0, 90);
  }
  return "";
}

function downsampleFloat32ToInt16(
  buffer: Float32Array,
  inputRate: number,
  targetRate: number = 16000
): ArrayBuffer {
  if (inputRate === targetRate) {
    const out = new Int16Array(buffer.length);
    for (let i = 0; i < buffer.length; i++) {
      const s = Math.max(-1, Math.min(1, buffer[i]));
      out[i] = s < 0 ? s * 0x8000 : s * 0x7fff;
    }
    return out.buffer;
  }
  const ratio = inputRate / targetRate;
  const newLength = Math.round(buffer.length / ratio);
  const result = new Int16Array(newLength);
  let offsetResult = 0;
  let offsetBuffer = 0;
  while (offsetResult < result.length) {
    const nextOffsetBuffer = Math.round((offsetResult + 1) * ratio);
    let accum = 0;
    let count = 0;
    for (let i = offsetBuffer; i < nextOffsetBuffer && i < buffer.length; i++) {
      accum += buffer[i];
      count++;
    }
    const sample = count > 0 ? accum / count : 0;
    const clamped = Math.max(-1, Math.min(1, sample));
    result[offsetResult] = clamped < 0 ? clamped * 0x8000 : clamped * 0x7fff;
    offsetResult++;
    offsetBuffer = nextOffsetBuffer;
  }
  return result.buffer;
}

function computeNextTruthProbability(prev: number, v: ClaimVerdict): number {
  if (v.verdict === "VERIFIED") {
    const gain = Math.max(4, Math.round((98 - prev) * 0.34 * Math.max(0.6, v.probability)));
    return Math.min(98, prev + gain);
  }
  if (v.verdict === "DISPUTED") {
    const drop = Math.round(18 + 22 * Math.max(0.6, v.probability));
    return Math.max(8, prev - drop);
  }
  // UNVERIFIABLE / NEEDS_CONTEXT holds the probability curve steady
  return prev;
}

export default function VeritasLoopHUDPage() {
  const [mode, setMode] = useState<HUDMode>("capture_tab");
  const [watchingTopic, setWatchingTopic] = useState<string>("");
  const [statsOpen, setStatsOpen] = useState<boolean>(false);
  const [dynamicKeyterms, setDynamicKeyterms] = useState<boolean>(true);
  const [wsConnected, setWsConnected] = useState<boolean>(false);
  const [isStreaming, setIsStreaming] = useState<boolean>(false);
  const [bannerError, setBannerError] = useState<string | null>(null);

  const [clips, setClips] = useState<EvalClipMeta[]>([]);
  const [selectedClipId, setSelectedClipId] = useState<string>("");
  const [activeMediaUrl, setActiveMediaUrl] = useState<string | null>(null);

  const [telemetry, setTelemetry] = useState<TelemetrySnapshot>(EMPTY_TELEMETRY);
  const [turnsMap, setTurnsMap] = useState<Map<number, TranscriptTurn>>(new Map());
  const [staticTurnsMap, setStaticTurnsMap] = useState<Map<number, TranscriptTurn>>(new Map());
  const [latestTurn, setLatestTurn] = useState<TranscriptTurn | null>(null);
  const [checkingClaimsMap, setCheckingClaimsMap] = useState<Map<string, ClaimDetectedEvent>>(
    new Map()
  );
  const [verdicts, setVerdicts] = useState<ClaimVerdict[]>([]);
  const [chartPoints, setChartPoints] = useState<TruthChartPoint[]>(() => [
    {
      id: "baseline-0",
      claimId: null,
      timestampMs: Date.now(),
      elapsedSec: 0,
      prob: 80,
      prevProb: 80,
      delta: 0,
      status: "baseline",
      claimText: "Session start — 80% default presumption of truth",
      entityGroup: "Baseline",
    },
  ]);

  const [activeKeyterms, setActiveKeyterms] = useState<string[]>([]);
  const [recentInjectedTerms, setRecentInjectedTerms] = useState<Set<string>>(new Set());
  const [latestFeedbackDiff, setLatestFeedbackDiff] = useState<FeedbackUpdateDiff | null>(null);
  const [selectedClaimId, setSelectedClaimId] = useState<string | null>(null);
  const [micLevels, setMicLevels] = useState<number[]>(Array(32).fill(14));
  const [audioAmplitude, setAudioAmplitude] = useState<number>(0);
  const [lastVerdictPulse, setLastVerdictPulse] = useState<{
    id: string;
    color: "green" | "red";
  } | null>(null);

  const wsRef = useRef<WebSocket | null>(null);
  const audioRef = useRef<HTMLAudioElement | null>(null);
  const micStreamRef = useRef<MediaStream | null>(null);
  const audioCtxRef = useRef<AudioContext | null>(null);
  const sessionStartMsRef = useRef<number>(Date.now());

  const resetSessionView = useCallback(() => {
    const now = Date.now();
    sessionStartMsRef.current = now;
    setBannerError(null);
    setTurnsMap(new Map());
    setStaticTurnsMap(new Map());
    setLatestTurn(null);
    setCheckingClaimsMap(new Map());
    setVerdicts([]);
    setChartPoints([
      {
        id: `baseline-${now}`,
        claimId: null,
        timestampMs: now,
        elapsedSec: 0,
        prob: 80,
        prevProb: 80,
        delta: 0,
        status: "baseline",
        claimText: "Session start — 80% default presumption of truth",
        entityGroup: "Baseline",
      },
    ]);
    setActiveKeyterms([]);
    setRecentInjectedTerms(new Set());
    setLatestFeedbackDiff(null);
    setSelectedClaimId(null);
    setLastVerdictPulse(null);
  }, []);

  const stopMicCapture = useCallback(() => {
    if (audioCtxRef.current) {
      audioCtxRef.current.close().catch(() => {});
      audioCtxRef.current = null;
    }
    if (micStreamRef.current) {
      micStreamRef.current.getTracks().forEach((t) => t.stop());
      micStreamRef.current = null;
    }
    setMicLevels(Array(32).fill(14));
    setAudioAmplitude(0);
  }, []);

  const handleServerEvent = useCallback((envelope: SessionEventEnvelope) => {
    const { event_type, payload, timestamp_ms } = envelope;
    const evTime = timestamp_ms || Date.now();

    if (event_type === "session_started") {
      sessionStartMsRef.current = evTime;
      setIsStreaming(true);
      if (typeof payload.topic_context === "string" && payload.topic_context.trim()) {
        const tc = payload.topic_context.trim();
        if (!tc.toLowerCase().startsWith("financial earnings, technology")) {
          setWatchingTopic((prev) => prev || tc);
        }
      }
      if (typeof payload.media_url === "string") {
        const fullUrl = `${BACKEND_HTTP}${payload.media_url}`;
        setActiveMediaUrl(fullUrl);
        setTimeout(() => {
          if (audioRef.current) {
            audioRef.current.currentTime = 0;
            audioRef.current.play().catch(() => {});
          }
        }, 80);
      }
      return;
    }

    if (event_type === "transcript_turn") {
      const turn = payload as unknown as TranscriptTurn;
      if (turn.stream_variant === "static_baseline") {
        setStaticTurnsMap((prev) => {
          const next = new Map(prev);
          next.set(turn.turn_order, turn);
          return next;
        });
      } else {
        setLatestTurn(turn);
        setTurnsMap((prev) => {
          const next = new Map(prev);
          next.set(turn.turn_order, turn);
          return next;
        });
      }
      return;
    }

    if (event_type === "claim_checking") {
      const clm = payload as unknown as ClaimDetectedEvent;
      setCheckingClaimsMap((prev) => {
        const next = new Map(prev);
        if (clm.parent_claim_id) {
          next.delete(clm.parent_claim_id);
        }
        next.set(clm.claim_id, { ...clm, timestamp_ms: evTime });
        return next;
      });

      setChartPoints((prev) => {
        if (prev.some((p) => p.claimId === clm.claim_id)) return prev;
        const lastResolved = [...prev]
          .reverse()
          .find((p) => p.status !== "checking") || prev[prev.length - 1];
        const baseProb = lastResolved ? lastResolved.prob : 80;
        const elapsed = Math.max(0.1, (evTime - sessionStartMsRef.current) / 1000);
        const filtered = clm.parent_claim_id
          ? prev.filter((p) => p.claimId !== clm.parent_claim_id)
          : prev;
        return [
          ...filtered,
          {
            id: `chk-${clm.claim_id}`,
            claimId: clm.claim_id,
            timestampMs: evTime,
            elapsedSec: elapsed,
            prob: baseProb,
            prevProb: baseProb,
            delta: 0,
            status: "checking",
            claimText: clm.claim_text,
            entityGroup: clm.entity_group,
          },
        ];
      });
      return;
    }

    if (event_type === "verdict") {
      const v = payload as unknown as ClaimVerdict;
      setCheckingClaimsMap((prev) => {
        const next = new Map(prev);
        next.delete(v.claim_id);
        if (v.parent_claim_id) next.delete(v.parent_claim_id);
        return next;
      });

      setVerdicts((prev) => {
        const filtered = prev.filter(
          (item) => item.claim_id !== v.claim_id && item.claim_id !== v.parent_claim_id
        );
        return [...filtered, v];
      });

      if (v.verdict === "VERIFIED" || v.verdict === "DISPUTED") {
        setLastVerdictPulse({
          id: `${v.claim_id}-${evTime}`,
          color: v.verdict === "VERIFIED" ? "green" : "red",
        });
      }

      setChartPoints((prev) => {
        // Remove the checking placeholder for this claim (or its parent revision) and recompute curve cleanly
        const withoutCurrent = prev.filter(
          (p) => p.claimId !== v.claim_id && (!v.parent_claim_id || p.claimId !== v.parent_claim_id)
        );
        const lastResolved =
          [...withoutCurrent].reverse().find((p) => p.status !== "checking") ||
          withoutCurrent[0];
        const prevProb = lastResolved ? lastResolved.prob : 80;
        const nextProb = computeNextTruthProbability(prevProb, v);
        const mappedStatus: TruthChartPoint["status"] =
          v.verdict === "VERIFIED"
            ? "VERIFIED"
            : v.verdict === "DISPUTED"
            ? "DISPUTED"
            : "UNVERIFIABLE";
        const topCit = v.citations[0];
        const elapsed = Math.max(0.2, (evTime - sessionStartMsRef.current) / 1000);

        const resolvedNode: TruthChartPoint = {
          id: `vrd-${v.claim_id}`,
          claimId: v.claim_id,
          timestampMs: evTime,
          elapsedSec: elapsed,
          prob: nextProb,
          prevProb,
          delta: nextProb - prevProb,
          status: mappedStatus,
          claimText: v.claim_text,
          entityGroup: v.entity_group,
          sourceDomain: topCit?.domain,
          sourceTitle: topCit?.title,
          sourceUrl: topCit?.url,
        };

        // Keep any other still-checking nodes anchored at the updated probability at the right tip
        const nonChecking = withoutCurrent.filter((p) => p.status !== "checking");
        const stillChecking = withoutCurrent
          .filter((p) => p.status === "checking")
          .map((p) => ({ ...p, prob: nextProb, prevProb: nextProb }));
        return [...nonChecking, resolvedNode, ...stillChecking];
      });
      return;
    }

    if (event_type === "feedback_diff") {
      const diff = payload as unknown as FeedbackUpdateDiff;
      setLatestFeedbackDiff(diff);
      setActiveKeyterms(diff.active_keyterms || []);
      const addedSet = new Set(diff.added_terms || []);
      setRecentInjectedTerms(addedSet);
      setTimeout(() => {
        setRecentInjectedTerms((curr) => {
          const copy = new Set(curr);
          for (const t of addedSet) copy.delete(t);
          return copy;
        });
      }, 2000);
      return;
    }

    if (event_type === "telemetry") {
      setTelemetry(payload as unknown as TelemetrySnapshot);
      return;
    }

    if (event_type === "error") {
      setBannerError(String(payload.message || "Session error occurred."));
      setIsStreaming(false);
      return;
    }

    if (event_type === "session_ended") {
      setIsStreaming(false);
      setCheckingClaimsMap(new Map());
      return;
    }
  }, []);

  // Load evaluation clips on mount
  useEffect(() => {
    fetch(`${BACKEND_HTTP}/api/clips`)
      .then((res) => res.json())
      .then((data) => {
        const list: EvalClipMeta[] = data.clips || [];
        setClips(list);
        if (list.length > 0) {
          setSelectedClipId(list[0].clip_id);
          setActiveMediaUrl(`${BACKEND_HTTP}${list[0].media_url}`);
        }
      })
      .catch(() => {});
  }, []);

  // Connect to /ws/session with auto-reconnect
  useEffect(() => {
    let cancelled = false;
    let reconnectTimer: ReturnType<typeof setTimeout> | null = null;

    const connectWs = () => {
      if (cancelled) return;
      const ws = new WebSocket(BACKEND_WS);
      wsRef.current = ws;

      ws.onopen = () => {
        if (!cancelled) setWsConnected(true);
      };

      ws.onmessage = (ev) => {
        try {
          const parsed = JSON.parse(ev.data) as SessionEventEnvelope;
          handleServerEvent(parsed);
        } catch {
          // ignore malformed frame
        }
      };

      ws.onclose = () => {
        if (!cancelled) {
          setWsConnected(false);
          setIsStreaming(false);
          reconnectTimer = setTimeout(connectWs, 2000);
        }
      };

      ws.onerror = () => {
        ws.close();
      };
    };

    connectWs();

    return () => {
      cancelled = true;
      if (reconnectTimer) clearTimeout(reconnectTimer);
      stopMicCapture();
      if (wsRef.current) {
        wsRef.current.close();
      }
    };
  }, [handleServerEvent, stopMicCapture]);

  const sendCommand = useCallback((cmd: Record<string, unknown>) => {
    if (wsRef.current && wsRef.current.readyState === WebSocket.OPEN) {
      wsRef.current.send(JSON.stringify(cmd));
      return true;
    }
    return false;
  }, []);

  const handleCommitWatchingTopic = useCallback(
    (topic: string) => {
      const clean = topic.trim();
      setWatchingTopic(clean);
      if (clean) {
        sendCommand({ action: "set_topic", topic: clean });
      }
    },
    [sendCommand]
  );

  const handleToggleDynamicKeyterms = useCallback(() => {
    setDynamicKeyterms((prev) => {
      const next = !prev;
      sendCommand({ action: "toggle_dynamic_keyterms", enabled: next });
      return next;
    });
  }, [sendCommand]);

  const handleRunDemoFixture = useCallback(() => {
    resetSessionView();
    if (!watchingTopic.trim()) {
      setWatchingTopic("NVIDIA & Eli Lilly Briefing");
    }
    const sent = sendCommand({
      action: "start_fixture",
      speed: 1.0,
      ab_mode: mode === "ab_mode",
    });
    if (!sent) {
      setBannerError("Backend WebSocket not connected on port 8000.");
    }
  }, [mode, resetSessionView, sendCommand, watchingTopic]);

  const handleStartClipReplay = useCallback(() => {
    if (!selectedClipId) return;
    resetSessionView();
    const meta = clips.find((c) => c.clip_id === selectedClipId);
    const derivedTopic = watchingTopic.trim() || (meta ? meta.title : "");
    if (!watchingTopic.trim() && derivedTopic) {
      setWatchingTopic(derivedTopic);
    }
    sendCommand({
      action: "start_replay",
      clip_id: selectedClipId,
      ab_mode: mode === "ab_mode",
      dynamic_keyterms: dynamicKeyterms,
      topic_context: derivedTopic || undefined,
    });
  }, [clips, dynamicKeyterms, mode, resetSessionView, selectedClipId, sendCommand, watchingTopic]);

  const startPcmStreamFromMediaStream = useCallback(
    (
      rawStream: MediaStream,
      sourceKind: "live_mic" | "capture_tab",
      topicContext: string
    ) => {
      micStreamRef.current = rawStream;

      const audioTracks = rawStream.getAudioTracks();
      const audioOnlyStream = new MediaStream(audioTracks);
      const audioCtx = new AudioContext();
      audioCtxRef.current = audioCtx;

      const source = audioCtx.createMediaStreamSource(audioOnlyStream);
      const inputChannels = Math.min(2, Math.max(1, source.channelCount || 1));
      const processor = audioCtx.createScriptProcessor(4096, inputChannels, 1);
      const silentGain = audioCtx.createGain();
      silentGain.gain.value = 0;

      sendCommand({
        action: "start_mic",
        source: sourceKind,
        ab_mode: mode === "ab_mode",
        dynamic_keyterms: dynamicKeyterms,
        topic_context: topicContext || undefined,
      });

      processor.onaudioprocess = (e) => {
        const numCh = e.inputBuffer.numberOfChannels;
        const ch0 = e.inputBuffer.getChannelData(0);
        let mono: Float32Array;
        if (numCh > 1) {
          const ch1 = e.inputBuffer.getChannelData(1);
          mono = new Float32Array(ch0.length);
          for (let i = 0; i < ch0.length; i++) {
            mono[i] = (ch0[i] + ch1[i]) * 0.5;
          }
        } else {
          mono = ch0;
        }

        let sumSq = 0;
        for (let i = 0; i < mono.length; i += 8) {
          sumSq += mono[i] * mono[i];
        }
        const rms = Math.sqrt(sumSq / (mono.length / 8));
        const normAmp = Math.min(1, rms * 6.5);
        setAudioAmplitude(normAmp);
        const barHeight = Math.min(100, Math.max(14, Math.round(rms * 420)));
        setMicLevels((prev) => [...prev.slice(1), barHeight]);

        if (wsRef.current && wsRef.current.readyState === WebSocket.OPEN) {
          const pcm16 = downsampleFloat32ToInt16(mono, audioCtx.sampleRate, 16000);
          wsRef.current.send(pcm16);
        }
      };

      const handleNativeEnded = () => {
        stopMicCapture();
        sendCommand({ action: "stop" });
        setIsStreaming(false);
      };
      rawStream.getTracks().forEach((track) => {
        track.addEventListener("ended", handleNativeEnded, { once: true });
      });

      source.connect(processor);
      processor.connect(silentGain);
      silentGain.connect(audioCtx.destination);
    },
    [dynamicKeyterms, mode, sendCommand, stopMicCapture]
  );

  const handleStartLiveMic = useCallback(async () => {
    resetSessionView();
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        audio: {
          channelCount: 1,
          echoCancellation: true,
          noiseSuppression: true,
        },
      });
      startPcmStreamFromMediaStream(stream, "live_mic", watchingTopic.trim());
    } catch {
      setBannerError("Microphone access denied or unavailable in this browser context.");
    }
  }, [resetSessionView, startPcmStreamFromMediaStream, watchingTopic]);

  const handleStartTabCapture = useCallback(async () => {
    resetSessionView();
    try {
      const displayStream = await navigator.mediaDevices.getDisplayMedia({
        video: true,
        audio: true,
      });
      if (displayStream.getAudioTracks().length === 0) {
        displayStream.getTracks().forEach((t) => t.stop());
        setBannerError(
          "No tab audio track captured. Select a browser tab and enable 'Also share tab audio'."
        );
        return;
      }
      const detectedTitle = extractCleanTabTopic(displayStream);
      const effectiveTopic = detectedTitle || watchingTopic.trim();
      if (detectedTitle) {
        setWatchingTopic(detectedTitle);
      }
      startPcmStreamFromMediaStream(displayStream, "capture_tab", effectiveTopic);
    } catch {
      setBannerError("Browser tab audio capture was cancelled or is unsupported in this browser.");
    }
  }, [resetSessionView, startPcmStreamFromMediaStream, watchingTopic]);

  const handleStopSession = useCallback(() => {
    stopMicCapture();
    if (audioRef.current) {
      audioRef.current.pause();
    }
    sendCommand({ action: "stop" });
    setIsStreaming(false);
  }, [sendCommand, stopMicCapture]);

  const handleSelectClaim = useCallback((claimId: string) => {
    setSelectedClaimId(claimId);
    const el = document.getElementById(`verdict-${claimId}`);
    if (el) {
      el.scrollIntoView({ behavior: "smooth", block: "nearest" });
    }
  }, []);

  const handleSelectClipId = useCallback(
    (id: string) => {
      setSelectedClipId(id);
      setActiveMediaUrl(`${BACKEND_HTTP}/api/clips/${id}/media`);
      const meta = clips.find((c) => c.clip_id === id);
      if (meta) {
        setWatchingTopic(meta.title);
      }
    },
    [clips]
  );

  const orderedTurns = useMemo(
    () => Array.from(turnsMap.values()).sort((a, b) => a.turn_order - b.turn_order),
    [turnsMap]
  );
  const orderedStaticTurns = useMemo(
    () => Array.from(staticTurnsMap.values()).sort((a, b) => a.turn_order - b.turn_order),
    [staticTurnsMap]
  );
  const inFlightClaims = useMemo(
    () => Array.from(checkingClaimsMap.values()),
    [checkingClaimsMap]
  );

  const currentTruthProb = useMemo(() => {
    const resolved = [...chartPoints].reverse().find((p) => p.status !== "checking");
    return resolved ? resolved.prob : 80;
  }, [chartPoints]);

  const activeTopicDisplay = useMemo(() => {
    if (watchingTopic.trim()) return watchingTopic.trim();
    if (inFlightClaims.length > 0 && inFlightClaims[inFlightClaims.length - 1].entity_group) {
      const eg = inFlightClaims[inFlightClaims.length - 1].entity_group;
      if (eg && eg !== "General") return eg;
    }
    if (verdicts.length > 0 && verdicts[verdicts.length - 1].entity_group) {
      const eg = verdicts[verdicts.length - 1].entity_group;
      if (eg && eg !== "General") return eg;
    }
    return "Live Stream";
  }, [watchingTopic, inFlightClaims, verdicts]);

  return (
    <div className="flex h-screen w-screen flex-col overflow-hidden bg-[#000000] text-[#FFFFFF]">
      <TopTelemetryBar
        mode={mode}
        onSelectMode={setMode}
        watchingTopic={watchingTopic}
        onChangeWatchingTopic={setWatchingTopic}
        onCommitWatchingTopic={handleCommitWatchingTopic}
        wsConnected={wsConnected}
        isStreaming={isStreaming}
        clips={clips}
        selectedClipId={selectedClipId}
        onSelectClipId={handleSelectClipId}
        onStartTabCapture={handleStartTabCapture}
        onStartLiveMic={handleStartLiveMic}
        onStartClipReplay={handleStartClipReplay}
        onStopSession={handleStopSession}
        onOpenStatsDrawer={() => setStatsOpen(true)}
        checkingCount={inFlightClaims.length}
      />

      {bannerError && (
        <div className="flex items-center justify-between border-b border-[#EF4444]/35 bg-[#0A0A0A] px-5 py-2 text-xs text-[#EF4444]">
          <span>{bannerError}</span>
          <button
            type="button"
            onClick={() => setBannerError(null)}
            className="text-[#71717A] hover:text-[#FFFFFF]"
          >
            ✕
          </button>
        </div>
      )}

      {/* Hero ~40% Viewport: Live Truth Probability Chart */}
      <HeroTruthChart
        points={chartPoints}
        currentProb={currentTruthProb}
        activeTopic={activeTopicDisplay}
        isStreaming={isStreaming}
        audioAmplitude={audioAmplitude}
        hasChecking={inFlightClaims.length > 0}
        lastVerdictPulse={lastVerdictPulse}
        onSelectClaimId={handleSelectClaim}
      />

      {/* Middle Scrollable Section: Clean Verified Truth Rows */}
      <VerdictFeedPane
        verdicts={verdicts}
        inFlightClaims={inFlightClaims}
        selectedClaimId={selectedClaimId}
      />

      {/* Bottom 1-Line Live Caption Strip */}
      <LiveCaptionBar
        latestTurn={latestTurn}
        isStreaming={isStreaming}
        micLevels={micLevels}
      />

      {/* Hidden Slide-Over Engineering Stats & Demo Controls Drawer */}
      <StatsDrawer
        open={statsOpen}
        onClose={() => setStatsOpen(false)}
        telemetry={telemetry}
        mode={mode}
        onSelectMode={setMode}
        dynamicKeyterms={dynamicKeyterms}
        onToggleDynamicKeyterms={handleToggleDynamicKeyterms}
        isStreaming={isStreaming}
        onRunDemoFixture={handleRunDemoFixture}
        activeKeyterms={activeKeyterms}
        recentInjectedTerms={recentInjectedTerms}
        latestFeedbackDiff={latestFeedbackDiff}
        turns={orderedTurns}
        staticTurns={orderedStaticTurns}
        activeMediaUrl={activeMediaUrl}
        audioRef={audioRef}
      />
    </div>
  );
}
