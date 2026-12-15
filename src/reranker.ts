import { tokenizeQuery } from "./tokenizer.ts";
import type {
  RerankCandidateInput,
  RerankDegradedReason,
  RerankEndpointConfig,
  RerankFusionMode,
  RerankOrderedItem,
  RerankResult,
} from "./types.ts";
import { codePointLength, normalizeText, truncateCodePoints } from "./utils.ts";

export const DEFAULT_RERANK_TIMEOUT_MS = 3_500;
export const RERANK_MAX_DOCUMENTS = 40;
export const RERANK_DOC_MAX_CHARS = 650;
export const DEFAULT_RERANK_MIN_SCORE = 0.15;
export const DEFAULT_RERANK_RELATIVE_MIN_RATIO = 0.28;
export const DEFAULT_RERANK_LOW_CONFIDENCE_CEILING = 0.35;

const RERANK_KWIC_MAX_CHARS = 180;
const MIN_DUAL_SEGMENT_LEAD_CHARS = 24;
const MIN_PREFIX_SUMMARY_DEDUP_CHARS = 16;

interface ParsedRerankRow {
  readonly index: number;
  readonly relevance_score: number;
}

function parseRerankRows(payload: unknown): ParsedRerankRow[] | null {
  if (typeof payload !== "object" || payload === null) {
    return null;
  }
  const results = (payload as { readonly results?: unknown }).results;
  if (!Array.isArray(results) || results.length === 0) {
    return null;
  }
  const rows: ParsedRerankRow[] = [];
  for (const raw of results) {
    if (typeof raw !== "object" || raw === null) {
      return null;
    }
    const index = (raw as { readonly index?: unknown }).index;
    const score = (raw as { readonly relevance_score?: unknown }).relevance_score;
    if (
      typeof index !== "number" ||
      !Number.isInteger(index) ||
      typeof score !== "number" ||
      !Number.isFinite(score)
    ) {
      return null;
    }
    rows.push({ index, relevance_score: score });
  }
  return rows;
}

function buildPassthrough(
  candidates: readonly RerankCandidateInput[],
  topN: number,
  degradedReason: Exclude<RerankDegradedReason, null>,
): RerankResult {
  const limit = Math.max(0, Math.min(candidates.length, Math.floor(topN)));
  return {
    applied: false,
    items: candidates.slice(0, limit).map((item, index) => ({
      id: item.id,
      index,
      score: 0,
    })),
    degradedReason,
    abstained: false,
    lowConfidence: false,
    filteredOutCount: 0,
  };
}

/**
 * Deterministic offline lexical-overlap reranker useful for unit tests or
 * dry-run evaluation without a remote cross-encoder service.
 */
export function rerankWithLocalOverlap(
  query: string,
  candidates: readonly RerankCandidateInput[],
  topN: number,
): RerankResult {
  const tokens = tokenizeQuery(query, true);
  const scored = candidates.map((candidate, index) => {
    const norm = normalizeText(candidate.text);
    let score = 0;
    for (const token of tokens) {
      const surface = token.key.slice(2);
      if (surface.length > 0 && norm.includes(surface)) {
        score += token.weight;
      }
    }
    return { id: candidate.id, index, score };
  });
  scored.sort((a, b) =>
    b.score !== a.score ? b.score - a.score : a.index - b.index,
  );
  const limit = Math.max(1, Math.min(scored.length, Math.floor(topN)));
  return {
    applied: true,
    items: scored.slice(0, limit),
    degradedReason: null,
    abstained: false,
    lowConfidence: false,
    filteredOutCount: 0,
  };
}

/**
 * Formats a bounded (`<= 650` code points) document representation for
 * cross-encoder rerankers: `header` (title + aliases + summary), followed by a
 * deduplicated KWIC snippet (`<= 180` code points), then opening body text so
 * both vector-only hits and deep-body lexical matches have rich context.
 */
export function formatRerankDocument(args: {
  readonly title: string;
  readonly aliases?: readonly string[];
  readonly summary?: string;
  readonly kwicSnippet?: string;
  readonly fallbackContent?: string;
}): string {
  const title = args.title.trim();
  const aliases = (args.aliases ?? [])
    .map((a) => a.trim())
    .filter((a) => a.length > 0)
    .slice(0, 6);
  const summary = (args.summary ?? "").replace(/\s+/gu, " ").trim();
  const kwic = (args.kwicSnippet ?? "").replace(/\s+/gu, " ").trim();
  const collapsedFallback = (args.fallbackContent ?? "")
    .replace(/\s+/gu, " ")
    .trim();

  const fallbackMatchesSummary =
    collapsedFallback.length > 0 && collapsedFallback === summary;
  const summaryPrefixCore = summary.endsWith("…")
    ? summary.slice(0, -1).trim()
    : summary;
  const fallbackExtendsSummary =
    collapsedFallback.length > summaryPrefixCore.length &&
    codePointLength(summaryPrefixCore) >= MIN_PREFIX_SUMMARY_DEDUP_CHARS &&
    collapsedFallback.startsWith(summaryPrefixCore);

  const headerParts: string[] = [title];
  if (aliases.length > 0) {
    headerParts.push(`（${aliases.join(" / ")}）`);
  }
  if (summary.length > 0 && !fallbackExtendsSummary) {
    headerParts.push(` — ${summary}`);
  }
  const header = headerParts.join("");
  const effectiveLead = fallbackMatchesSummary ? "" : collapsedFallback;

  const headerLen = codePointLength(header);
  const remaining = RERANK_DOC_MAX_CHARS - headerLen;
  if (remaining <= 1) {
    return truncateCodePoints(header, RERANK_DOC_MAX_CHARS);
  }

  const boundedKwic =
    kwic.length > 0
      ? truncateCodePoints(
          kwic,
          Math.min(RERANK_KWIC_MAX_CHARS, remaining - 1),
        )
      : "";

  if (effectiveLead.length === 0) {
    return boundedKwic.length > 0
      ? truncateCodePoints(`${header}\n${boundedKwic}`, RERANK_DOC_MAX_CHARS)
      : header;
  }

  const fullLead = truncateCodePoints(effectiveLead, remaining - 1);
  if (boundedKwic.length === 0) {
    return `${header}\n${fullLead}`;
  }

  const kwicCore = boundedKwic
    .replace(/^(?:…|\.\.\.)+/u, "")
    .replace(/(?:…|\.\.\.)+$/u, "")
    .trim();
  if (kwicCore.length > 0 && fullLead.includes(kwicCore)) {
    return `${header}\n${fullLead}`;
  }

  const leadBudget = remaining - 2 - codePointLength(boundedKwic);
  if (leadBudget >= MIN_DUAL_SEGMENT_LEAD_CHARS) {
    const leadSlice = truncateCodePoints(effectiveLead, leadBudget);
    return `${header}\n${boundedKwic}\n${leadSlice}`;
  }

  return truncateCodePoints(`${header}\n${boundedKwic}`, RERANK_DOC_MAX_CHARS);
}

/**
 * Optionally reranks first-stage retrieval candidates through an OpenAI/Cohere-style
 * `POST /rerank` endpoint. Fails open to Stage-1 ordering on timeout, abort, HTTP error,
 * or malformed/out-of-range payloads.
 *
 * Defaults to raw reranker probability mode (`fusion: "raw"`): candidates must clear
 * `max(minRelevanceScore, topScore * relativeMinRatio)` and order strictly by raw `score`
 * (or reciprocal Stage-1 rank bonus when `stage1RankBonus: true`). Pass `fusion: "joint"`
 * alongside complete normalized `[0, 1]` `stage1Score` priors to opt into `2 * stage1Score + score`
 * joint ranking; logits always bypass probability gating and fusion.
 */
export async function rerankCandidates(args: {
  readonly query: string;
  readonly candidates: readonly RerankCandidateInput[];
  readonly topN: number;
  readonly endpoint: RerankEndpointConfig | null;
  readonly timeoutMs?: number;
  /** Absolute reranker floor for each item in raw mode, or required minimum for at least one candidate in joint mode. */
  readonly minRelevanceScore?: number;
  readonly relativeMinRatio?: number;
  /** Allow verifying a lone candidate (e.g. a vector-only hit susceptible to false positives). */
  readonly verifySingleCandidate?: boolean;
  /** Ranking mode: `"raw"` (default) ignores `stage1Score`; `"joint"` requires complete `[0, 1]` `stage1Score` priors. */
  readonly fusion?: RerankFusionMode;
  /**
   * When `true` in `"raw"` mode, weight surviving `[0, 1]` candidates by `score * (1 + 1 / (stage1Index + 1))`
   * to favor Stage-1 rank (default `false`). Ignored when `fusion: "joint"` is active.
   */
  readonly stage1RankBonus?: boolean;
  readonly signal?: AbortSignal;
  readonly fetchImpl?: typeof fetch;
}): Promise<RerankResult> {
  const cleanQuery = args.query.trim();
  const topN = Math.max(1, Math.floor(args.topN));
  const minCandidates = args.verifySingleCandidate === true ? 1 : 2;

  if (args.candidates.length < minCandidates || cleanQuery.length === 0) {
    return buildPassthrough(args.candidates, topN, "too_few_candidates");
  }
  if (!args.endpoint) {
    return buildPassthrough(args.candidates, topN, "unconfigured");
  }

  const model = args.endpoint.model.trim();
  const cleanBase = args.endpoint.baseUrl.trim().replace(/\/+$/u, "");
  if (model.length === 0 || cleanBase.length === 0) {
    return buildPassthrough(args.candidates, topN, "unconfigured");
  }

  const sliced = args.candidates.slice(0, RERANK_MAX_DOCUMENTS);
  const effectiveTopN = Math.max(1, Math.min(sliced.length, topN));
  if (args.signal?.aborted) {
    return buildPassthrough(sliced, effectiveTopN, "aborted");
  }

  const url = cleanBase.endsWith("/rerank") ? cleanBase : `${cleanBase}/rerank`;
  const headers: Record<string, string> = {
    "Content-Type": "application/json",
    Accept: "application/json",
    ...args.endpoint.extraHeaders,
  };
  const apiKey = args.endpoint.apiKey?.trim() ?? "";
  if (apiKey.length > 0) {
    headers["Authorization"] = `Bearer ${apiKey}`;
  }

  const documents = sliced.map((candidate) =>
    truncateCodePoints(candidate.text, RERANK_DOC_MAX_CHARS),
  );
  const timeoutMs =
    args.timeoutMs !== undefined &&
    Number.isFinite(args.timeoutMs) &&
    args.timeoutMs > 0
      ? Math.max(1, Math.floor(args.timeoutMs))
      : DEFAULT_RERANK_TIMEOUT_MS;

  const controller = new AbortController();
  let timedOut = false;
  const onParentAbort = (): void => {
    controller.abort(args.signal?.reason);
  };
  if (args.signal) {
    args.signal.addEventListener("abort", onParentAbort, { once: true });
  }
  const timer = setTimeout(() => {
    timedOut = true;
    controller.abort(new Error("Rerank request timed out"));
  }, timeoutMs);

  let json: unknown = null;
  try {
    const fetchFn = args.fetchImpl ?? globalThis.fetch;
    const response = await fetchFn(url, {
      method: "POST",
      headers,
      body: JSON.stringify({
        model,
        query: cleanQuery,
        documents,
        // Request scores for every candidate so survivor rank fusion sees the full pool.
        top_n: sliced.length,
        return_documents: false,
      }),
      signal: controller.signal,
    });
    if (response.ok) {
      json = await response.json();
    }
  } catch {
    json = null;
  } finally {
    clearTimeout(timer);
    if (args.signal) {
      args.signal.removeEventListener("abort", onParentAbort);
    }
  }

  if (args.signal?.aborted) {
    return buildPassthrough(sliced, effectiveTopN, "aborted");
  }
  if (timedOut) {
    return buildPassthrough(sliced, effectiveTopN, "timeout");
  }
  if (json === null) {
    return buildPassthrough(sliced, effectiveTopN, "upstream_error");
  }

  const rows = parseRerankRows(json);
  if (!rows) {
    return buildPassthrough(sliced, effectiveTopN, "invalid_response");
  }

  const bestByIndex = new Map<number, number>();
  for (const row of rows) {
    if (row.index < 0 || row.index >= sliced.length) {
      return buildPassthrough(sliced, effectiveTopN, "invalid_response");
    }
    const prev = bestByIndex.get(row.index);
    if (prev === undefined || row.relevance_score > prev) {
      bestByIndex.set(row.index, row.relevance_score);
    }
  }

  const scored = Array.from(bestByIndex, ([index, score]) => ({
    id: sliced[index]!.id,
    index,
    score,
  }));
  const isUnitInterval = scored.every(
    (item) => item.score >= 0 && item.score <= 1,
  );

  if (isUnitInterval) {
    const minScore =
      args.minRelevanceScore !== undefined &&
      Number.isFinite(args.minRelevanceScore)
        ? Math.max(0, args.minRelevanceScore)
        : DEFAULT_RERANK_MIN_SCORE;
    const relativeRatio =
      args.relativeMinRatio !== undefined &&
      Number.isFinite(args.relativeMinRatio)
        ? Math.max(0, args.relativeMinRatio)
        : DEFAULT_RERANK_RELATIVE_MIN_RATIO;
    const topScore = Math.max(...bestByIndex.values());
    const joint =
      args.fusion === "joint" &&
      sliced.every(
        ({ stage1Score }) =>
          typeof stage1Score === "number" && stage1Score >= 0 && stage1Score <= 1,
      );
    if (joint) {
      // Treat the two first-stage channels together as two votes, and the
      // cross-encoder as one. Priorities are internal; scores remain raw.
      const priority = (item: RerankOrderedItem): number =>
        2 * sliced[item.index]!.stage1Score! + item.score;
      scored.sort(
        (a, b) => priority(b) - priority(a) || b.score - a.score || a.index - b.index,
      );
      // Only abstain when every candidate falls below minScore; never let a low-r
      // Stage-1 false positive block a passing candidate or lead ahead of it.
      const anchor = scored.find((item) => item.score >= minScore);
      const kept = !anchor
        ? []
        : (() => {
            const anchorPriority = priority(anchor);
            const cutoff = anchorPriority * relativeRatio;
            return scored.filter(
              (item) =>
                priority(item) >= cutoff &&
                (item.score >= minScore || priority(item) <= anchorPriority),
            );
          })();
      return {
        applied: true,
        items: kept.slice(0, effectiveTopN),
        degradedReason: null,
        abstained: kept.length === 0,
        lowConfidence: kept.length > 0 && anchor!.score < DEFAULT_RERANK_LOW_CONFIDENCE_CEILING,
        filteredOutCount: scored.length - kept.length,
      };
    }
    const cutoff = Math.max(minScore, topScore * relativeRatio);
    const kept = scored.filter((item) => item.score >= cutoff);

    if (args.stage1RankBonus === true) {
      // Optional reciprocal-rank bonus only among survivors so it never revives
      // rejected items or alters abstention, confidence, or reported scores.
      const priority = (item: RerankOrderedItem): number =>
        item.score * (1 + 1 / (item.index + 1));
      kept.sort(
        (a, b) =>
          priority(b) - priority(a) || b.score - a.score || a.index - b.index,
      );
    } else {
      kept.sort((a, b) => b.score - a.score || a.index - b.index);
    }

    const filteredOutCount = scored.length - kept.length;
    const abstained = kept.length === 0;
    const lowConfidence =
      kept.length > 0 && topScore < DEFAULT_RERANK_LOW_CONFIDENCE_CEILING;

    return {
      applied: true,
      items: kept.slice(0, effectiveTopN),
      degradedReason: null,
      abstained,
      lowConfidence,
      filteredOutCount,
    };
  }

  const ordered = scored.sort((a, b) => b.score - a.score || a.index - b.index);
  if (ordered.length < effectiveTopN) {
    for (let i = 0; i < sliced.length && ordered.length < effectiveTopN; i += 1) {
      if (!bestByIndex.has(i)) {
        ordered.push({
          id: sliced[i]!.id,
          index: i,
          score: Number.NEGATIVE_INFINITY,
        });
      }
    }
  }

  return {
    applied: true,
    items: ordered.slice(0, effectiveTopN),
    degradedReason: null,
    abstained: false,
    lowConfidence: false,
    filteredOutCount: 0,
  };
}
