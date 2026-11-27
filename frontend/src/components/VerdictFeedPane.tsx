"use client";

import React, { useEffect, useMemo, useState } from "react";
import { ExternalLink } from "lucide-react";
import { ClaimDetectedEvent, ClaimVerdict, HUDCitation } from "@/lib/types";

export type VerdictFilter = "DECISIVE" | "ALL" | "VERIFIED" | "DISPUTED";

interface VerdictFeedPaneProps {
  verdicts: ClaimVerdict[];
  inFlightClaims: ClaimDetectedEvent[];
  selectedClaimId: string | null;
}

function buildPlainTakeaway(v: ClaimVerdict): { headline: string; showQuoteBelow: boolean } {
  const claimClean = (v.claim_text || "").trim();
  const rawSummary = (v.summary || "").trim();

  if (v.verdict === "VERIFIED") {
    const cleanQuote = (v.extracted_quote || "").trim();
    if (cleanQuote && cleanQuote.length >= 16 && cleanQuote.toLowerCase() !== claimClean.toLowerCase()) {
      return { headline: cleanQuote, showQuoteBelow: true };
    }
    return { headline: claimClean || rawSummary, showQuoteBelow: false };
  }

  if (v.verdict === "DISPUTED") {
    const cleaned = rawSummary
      .replace(/^(?:Contradicted|Misleading)\s*\(\d+%[^)]*\)\s*(?:by\s+evidence\s+on|via)?\s*[^:]*:?\s*/i, "")
      .trim();
    if (cleaned.length >= 12 && cleaned.toLowerCase() !== claimClean.toLowerCase()) {
      return {
        headline: cleaned.charAt(0).toUpperCase() + cleaned.slice(1),
        showQuoteBelow: true,
      };
    }
    const fallback = (v.extracted_quote || rawSummary || claimClean).trim();
    return {
      headline: fallback,
      showQuoteBelow: fallback.toLowerCase() !== claimClean.toLowerCase(),
    };
  }

  // NEEDS_CONTEXT / UNVERIFIABLE: always lead with the claim + show concrete reason underneath or as takeaway
  if (rawSummary && rawSummary.toLowerCase() !== claimClean.toLowerCase()) {
    return { headline: claimClean || rawSummary, showQuoteBelow: false };
  }
  return { headline: claimClean || rawSummary, showQuoteBelow: false };
}

function getUnverifiedReason(v: ClaimVerdict): { shortTag: string; detail: string } {
  const sum = (v.summary || "").trim();
  const low = sum.toLowerCase();
  if (low.includes("single-source")) {
    return {
      shortTag: "Single source",
      detail: sum || "Only cited by one first-party source; no independent corroboration yet.",
    };
  }
  if (v.was_refusal) {
    return {
      shortTag: "No public record",
      detail: sum || "No public filings or independent benchmarks found to verify this claim.",
    };
  }
  if (v.raw_choice === "PARTIALLY_TRUE") {
    return {
      shortTag: "Needs context",
      detail: sum || "Partially accurate, but depends on omitted conditions or methodology.",
    };
  }
  if (v.raw_choice === "VERIFIED") {
    return {
      shortTag: "Low coverage",
      detail: sum || "Leans true, but lacks broad independent confirmation.",
    };
  }
  if (v.raw_choice === "DISPUTED") {
    return {
      shortTag: "Conflicting data",
      detail: sum || "Sources conflict on the exact figure or caveat.",
    };
  }
  return {
    shortTag: "Insufficient data",
    detail: sum || "Available public sources do not conclusively confirm or refute this claim.",
  };
}

function computeEstimatedTruthPct(v: ClaimVerdict): number {
  const probs = v.probabilities || {};
  const hasDist =
    typeof probs.VERIFIED === "number" ||
    typeof probs.PARTIALLY_TRUE === "number" ||
    typeof probs.DISPUTED === "number";
  if (hasDist) {
    const pVer = probs.VERIFIED ?? 0;
    const pPart = probs.PARTIALLY_TRUE ?? 0;
    const pUnv = probs.UNVERIFIABLE ?? 0;
    const est = Math.round((pVer + 0.55 * pPart + 0.5 * pUnv) * 100);
    return Math.max(12, Math.min(88, est));
  }
  if (v.was_refusal || !v.probability) return 50;
  if (v.raw_choice === "VERIFIED") return Math.max(50, Math.min(61, Math.round(v.probability * 100)));
  if (v.raw_choice === "DISPUTED") return Math.max(20, Math.min(48, Math.round((1 - v.probability) * 100)));
  return 50;
}

function renderBorderlessStatusReadout(v: ClaimVerdict): React.ReactNode {
  if (v.verdict === "VERIFIED") {
    const truthPct = Math.max(51, Math.min(99, Math.round(v.probability * 100)));
    return (
      <div className="flex flex-col items-end">
        <span className="shrink-0 text-[13px] font-semibold tracking-[-0.01em] tabular-nums text-[#22C55E]">
          {truthPct}% True
        </span>
      </div>
    );
  }

  if (v.verdict === "DISPUTED") {
    const truthPct = Math.max(2, Math.min(45, Math.round((1 - v.probability) * 100)));
    return (
      <div className="flex flex-col items-end">
        <span className="shrink-0 text-[13px] font-semibold tracking-[-0.01em] tabular-nums text-[#EF4444]">
          {truthPct}% False
        </span>
      </div>
    );
  }

  const estPct = computeEstimatedTruthPct(v);
  const { shortTag } = getUnverifiedReason(v);
  return (
    <div className="flex flex-col items-end">
      <span className="shrink-0 text-[13px] font-semibold tracking-[-0.01em] tabular-nums text-[#FFFFFF]/80">
        {estPct}% Unverified
      </span>
      <span className="mt-0.5 text-[11px] tracking-[-0.01em] text-[#71717A]">
        {shortTag}
      </span>
    </div>
  );
}

function selectUpToTwoDistinctSources(v: ClaimVerdict): { domain: string; url: string }[] {
  const seen = new Set<string>();
  const out: { domain: string; url: string }[] = [];

  const preferred = new Set((v.corroborating_domains || []).map((d) => d.toLowerCase()));
  const sortedCitations: HUDCitation[] = [...(v.citations || [])].sort((a, b) => {
    const ap = preferred.has(a.domain.toLowerCase()) ? 1 : 0;
    const bp = preferred.has(b.domain.toLowerCase()) ? 1 : 0;
    return bp - ap;
  });

  for (const cit of sortedCitations) {
    const key = cit.domain.toLowerCase().replace(/^www\./, "");
    if (!key || seen.has(key)) continue;
    seen.add(key);
    out.push({ domain: cit.domain, url: cit.url });
    if (out.length >= 2) break;
  }

  if (out.length < 2 && v.corroborating_domains) {
    for (const dom of v.corroborating_domains) {
      const key = dom.toLowerCase().replace(/^www\./, "");
      if (!key || seen.has(key)) continue;
      seen.add(key);
      out.push({ domain: dom, url: `https://${dom}` });
      if (out.length >= 2) break;
    }
  }
  return out;
}

export function VerdictFeedPane({
  verdicts,
  inFlightClaims,
  selectedClaimId,
}: VerdictFeedPaneProps) {
  const [filter, setFilter] = useState<VerdictFilter>("DECISIVE");
  const [nowMs, setNowMs] = useState<number>(() => Date.now());

  // Live ticking elapsed timer while any claim is actively verifying
  useEffect(() => {
    if (inFlightClaims.length === 0) return;
    setNowMs(Date.now());
    const id = setInterval(() => setNowMs(Date.now()), 60);
    return () => clearInterval(id);
  }, [inFlightClaims.length]);

  const validVerdicts = useMemo(
    () =>
      verdicts.filter(
        (v) => buildPlainTakeaway(v).headline.length > 0 && (v.claim_text || "").trim().length > 0
      ),
    [verdicts]
  );

  const validInFlight = useMemo(
    () => inFlightClaims.filter((c) => (c.claim_text || "").trim().length > 0),
    [inFlightClaims]
  );

  const counts = useMemo(() => {
    let disputed = 0;
    let verified = 0;
    for (const v of validVerdicts) {
      if (v.verdict === "DISPUTED") disputed += 1;
      if (v.verdict === "VERIFIED") verified += 1;
    }
    return {
      decisive: verified + disputed + validInFlight.length,
      all: validVerdicts.length + validInFlight.length,
      disputed,
      verified,
    };
  }, [validVerdicts, validInFlight.length]);

  const filteredVerdicts = useMemo(() => {
    const ordered = [...validVerdicts].reverse();
    if (filter === "DECISIVE") {
      return ordered.filter((v) => v.verdict === "VERIFIED" || v.verdict === "DISPUTED");
    }
    if (filter === "DISPUTED") return ordered.filter((v) => v.verdict === "DISPUTED");
    if (filter === "VERIFIED") return ordered.filter((v) => v.verdict === "VERIFIED");
    return ordered;
  }, [validVerdicts, filter]);

  const visibleInFlight =
    filter === "DECISIVE" || filter === "ALL" ? [...validInFlight].reverse() : [];

  return (
    <section className="flex flex-1 min-h-0 flex-col bg-[#000000] px-5">
      <div className="mx-auto flex h-full w-full max-w-[1440px] flex-col min-h-0">
        {/* Clean Tight-Tracked Feed Header */}
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-white/[0.08] py-2.5">
          <h2 className="text-[13px] font-medium tracking-[-0.02em] text-[#71717A]">
            Live Claims
          </h2>

          <div className="flex items-center gap-1 text-[12px] tracking-[-0.01em] tabular-nums">
            <button
              type="button"
              data-testid="filter-decisive-btn"
              onClick={() => setFilter("DECISIVE")}
              className={`rounded-md px-2.5 py-1 transition ${
                filter === "DECISIVE"
                  ? "bg-[#0A0A0A] border border-white/[0.12] text-[#FFFFFF] font-medium"
                  : "text-[#71717A] hover:text-[#FFFFFF]"
              }`}
            >
              Decisive (True/False) ({counts.decisive})
            </button>
            <button
              type="button"
              data-testid="filter-all-btn"
              onClick={() => setFilter("ALL")}
              className={`rounded-md px-2.5 py-1 transition ${
                filter === "ALL"
                  ? "bg-[#0A0A0A] border border-white/[0.12] text-[#FFFFFF] font-medium"
                  : "text-[#71717A] hover:text-[#FFFFFF]"
              }`}
            >
              All ({counts.all})
            </button>
            <button
              type="button"
              onClick={() => setFilter("VERIFIED")}
              className={`rounded-md px-2.5 py-1 transition ${
                filter === "VERIFIED"
                  ? "text-[#22C55E] font-medium"
                  : "text-[#71717A] hover:text-[#FFFFFF]"
              }`}
            >
              True ({counts.verified})
            </button>
            <button
              type="button"
              onClick={() => setFilter("DISPUTED")}
              className={`rounded-md px-2.5 py-1 transition ${
                filter === "DISPUTED"
                  ? "text-[#EF4444] font-medium"
                  : "text-[#71717A] hover:text-[#FFFFFF]"
              }`}
            >
              False ({counts.disputed})
            </button>
          </div>
        </div>

        {/* Hairline-Divided Truth Rows */}
        <div className="flex-1 overflow-y-auto divide-y divide-white/[0.08]">
          {visibleInFlight.length === 0 && filteredVerdicts.length === 0 ? (
            <div className="flex h-full flex-col items-center justify-center py-12 text-center">
              <p className="max-w-md text-[13px] tracking-[-0.01em] text-[#71717A]">
                {validVerdicts.length === 0
                  ? "Listening for spoken claims. Share a browser tab, start your microphone, or stream a clip to cross-check statements in real time."
                  : filter === "DECISIVE"
                  ? "No True/False verdicts yet. Select All to inspect single-source or unverified statements."
                  : "No matching claims in this filter."}
              </p>
            </div>
          ) : (
            <>
              {/* Active In-Flight Verification Rows with Radar Shimmer Sweep + Live Elapsed Timer */}
              {visibleInFlight.map((item) => {
                const elapsedMs = Math.max(
                  40,
                  nowMs - (item.timestamp_ms || nowMs)
                );
                return (
                  <article
                    key={`checking-${item.claim_id}`}
                    data-testid="checking-row"
                    className="animate-truth-row relative flex items-start justify-between gap-6 overflow-hidden py-3.5"
                  >
                    {/* Animated Horizontal Radar Shimmer Sweep */}
                    <div
                      aria-hidden="true"
                      className="pointer-events-none absolute inset-y-0 left-0 w-1/2 animate-radar-shimmer"
                      style={{
                        background:
                          "linear-gradient(90deg, transparent, rgba(255,255,255,0.06), transparent)",
                      }}
                    />

                    <div className="relative z-10 min-w-0 flex-1">
                      <p className="text-[14px] font-semibold leading-snug tracking-[-0.015em] text-[#FFFFFF]">
                        {item.claim_text}
                      </p>
                      <div className="mt-1 flex items-center gap-2 text-[12px] tabular-nums text-[#71717A]">
                        <span>{item.entity_group}</span>
                        <span>·</span>
                        <span>Checking · {Math.round(elapsedMs)}ms</span>
                      </div>
                    </div>

                    <div className="relative z-10 pt-0.5">
                      <span className="text-[13px] font-medium tracking-[-0.01em] text-[#FFFFFF] animate-pulse">
                        Verifying
                      </span>
                    </div>
                  </article>
                );
              })}

              {/* Resolved Verified / Disputed / Needs-Context Rows */}
              {filteredVerdicts.map((v) => {
                const { headline, showQuoteBelow } = buildPlainTakeaway(v);
                const isUnverified = v.verdict === "NEEDS_CONTEXT" || v.verdict === "UNVERIFIABLE";
                const unvReason = isUnverified ? getUnverifiedReason(v) : null;
                const sources = selectUpToTwoDistinctSources(v);
                const isSelected = selectedClaimId === v.claim_id;

                return (
                  <article
                    key={v.claim_id}
                    id={`verdict-${v.claim_id}`}
                    data-testid="verdict-card"
                    className={`animate-truth-row flex items-start justify-between gap-6 py-3.5 transition ${
                      isSelected ? "bg-[#0A0A0A] -mx-3 px-3 rounded-lg" : ""
                    }`}
                  >
                    <div className="min-w-0 flex-1">
                      <p className="text-[14px] font-semibold leading-snug tracking-[-0.015em] text-[#FFFFFF]">
                        {headline}
                      </p>

                      <div className="mt-1 flex flex-wrap items-center gap-x-2 gap-y-1 text-[12px] text-[#71717A]">
                        {isUnverified && unvReason ? (
                          <span className="max-w-2xl text-[#A1A1AA]">
                            {unvReason.detail}
                          </span>
                        ) : showQuoteBelow ? (
                          <span className="truncate max-w-2xl">
                            &ldquo;{v.claim_text}&rdquo;
                          </span>
                        ) : null}

                        {sources.length > 0 && (
                          <>
                            {(showQuoteBelow || (isUnverified && unvReason)) && (
                              <span className="text-white/20">·</span>
                            )}
                            <span className="inline-flex items-center gap-1.5">
                              {sources.map((src, sIdx) => (
                                <React.Fragment key={src.domain}>
                                  {sIdx > 0 && <span className="text-white/20">·</span>}
                                  <a
                                    href={src.url}
                                    target="_blank"
                                    rel="noopener noreferrer"
                                    className="inline-flex items-center gap-1 text-[#71717A] underline decoration-white/15 underline-offset-2 hover:text-[#FFFFFF] hover:decoration-white transition"
                                  >
                                    <span>{src.domain}</span>
                                    <ExternalLink className="h-2.5 w-2.5" />
                                  </a>
                                </React.Fragment>
                              ))}
                            </span>
                          </>
                        )}
                      </div>
                    </div>

                    {/* Crisp Borderless Tabular Percentage Readout */}
                    <div className="pt-0.5">{renderBorderlessStatusReadout(v)}</div>
                  </article>
                );
              })}
            </>
          )}
        </div>
      </div>
    </section>
  );
}
