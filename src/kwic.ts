import { normalizeText, truncateCodePoints } from "./utils.ts";

export const DEFAULT_KWIC_WINDOW_CHARS = 140;

const MUST_INCLUDE_KWIC_BOOST = 2.0;
const KWIC_BOUNDARY_SLACK = 12;
const MAX_KWIC_OUTPUT_CHARS = 158;
const SCORE_EPSILON = 1e-9;

const SENTENCE_BOUNDARY_RE = /[。！？；.!?;:\n]/u;
const graphemeSegmenter = new Intl.Segmenter(undefined, {
  granularity: "grapheme",
});

function bestKwicStart(
  normalized: string,
  offsets: Uint32Array | undefined,
  surfaceWeights: ReadonlyMap<string, number>,
  width: number,
  starts: number,
): number | null {
  // Difference arrays: [first, after) covers all windows containing this match.
  // Merge overlapping ranges for distinct IDF; use occurrence counts only for ties.
  const weights = new Float64Array(starts + 1);
  const counts = new Int32Array(starts + 1);
  for (const [surface, weight] of surfaceWeights) {
    let coveredUntil = 0;
    let from = 0;
    while (from < normalized.length) {
      const idx = normalized.indexOf(surface, from);
      if (idx < 0) {
        break;
      }
      from = idx + surface.length;
      const matchEnd = offsets ? offsets[from - 1]! + 1 : from;
      const first = Math.max(0, matchEnd - width);
      const after = Math.min(starts, (offsets?.[idx] ?? idx) + 1);
      if (first >= after) {
        continue;
      }
      counts[first]! += 1;
      counts[after]! -= 1;
      weights[Math.max(first, coveredUntil)]! += weight;
      weights[after]! -= weight;
      coveredUntil = after;
    }
  }

  let score = 0;
  let count = 0;
  let bestScore = 0;
  let bestCount = 0;
  // Center within the first best contiguous run, favoring intact document edges.
  let left = 0;
  let right = 0;
  for (let i = 0; i < starts; i += 1) {
    score += weights[i]!;
    count += counts[i]!;
    const tied = Math.abs(score - bestScore) <= SCORE_EPSILON;
    if (tied ? count > bestCount : score > bestScore) {
      bestScore = score;
      bestCount = count;
      left = i;
      right = i;
    } else if (tied && count === bestCount && i === right + 1) {
      right = i;
    }
  }
  if (bestCount === 0) {
    return null;
  }
  if (left === 0) {
    return left;
  }
  if (right === starts - 1) {
    return right;
  }
  return Math.floor((left + right) / 2);
}

/**
 * Extracts a compact, Unicode-safe Keyword-In-Context snippet from `body` by
 * scanning the full body in O(N) using difference arrays to maximize distinct
 * matched IDF weight per window (using raw repeat count only to break ties).
 * Returns `""` when `body` contains no lexical matches.
 */
export function buildKwicSnippet(
  body: string,
  termIdfs: ReadonlyMap<string, number>,
  mustIncludeTerms: readonly string[] = [],
  windowChars = DEFAULT_KWIC_WINDOW_CHARS,
): string {
  const trimmed = body.trim();
  if (trimmed.length === 0 || windowChars <= 0) {
    return "";
  }
  const surfaceWeights = new Map<string, number>();
  for (const [prefixedKey, weight] of termIdfs) {
    if (weight <= 0) {
      continue;
    }
    const surface = prefixedKey.slice(2);
    if (surface.length === 0) {
      continue;
    }
    const prev = surfaceWeights.get(surface);
    if (prev === undefined || weight > prev) {
      surfaceWeights.set(surface, weight);
    }
  }
  for (const raw of mustIncludeTerms) {
    const surface = normalizeText(raw).trim();
    if (surface.length === 0) {
      continue;
    }
    surfaceWeights.set(
      surface,
      (surfaceWeights.get(surface) ?? 1) + MUST_INCLUDE_KWIC_BOOST,
    );
  }
  if (surfaceWeights.size === 0) {
    return "";
  }

  // Search normalized UTF-16, but slice the excerpt on original grapheme/code-unit
  // boundaries so ligatures, fullwidth forms, and astral symbols never tear.
  const normalized = normalizeText(trimmed);
  const origChars =
    normalized.length < trimmed.length ||
    /[\p{M}\u{10000}-\u{10FFFF}]/u.test(trimmed)
      ? Array.from(graphemeSegmenter.segment(trimmed), ({ segment }) => segment)
      : trimmed;
  const width = Math.min(
    Math.floor(windowChars),
    MAX_KWIC_OUTPUT_CHARS - 2,
    origChars.length,
  );
  if (!Number.isFinite(width) || width < 1) {
    return "";
  }

  let offsets: Uint32Array | undefined;
  if (normalized.length !== origChars.length || origChars !== trimmed) {
    offsets = new Uint32Array(normalized.length);
    let pos = 0;
    for (let i = 0; i < origChars.length; i += 1) {
      const end = pos + normalizeText(origChars[i]!).length;
      while (pos < end) {
        offsets[pos++] = i;
      }
    }
  }

  const best = bestKwicStart(
    normalized,
    offsets,
    surfaceWeights,
    width,
    origChars.length - width + 1,
  );
  if (best === null) {
    return "";
  }

  let start = best;
  let end = start + width;
  if (start > 0) {
    const slack = Math.min(
      KWIC_BOUNDARY_SLACK,
      MAX_KWIC_OUTPUT_CHARS - width - 2,
    );
    const scanStart = Math.max(0, start - slack);
    for (let i = start; i > scanStart; i -= 1) {
      if (SENTENCE_BOUNDARY_RE.test(origChars[i - 1]!)) {
        start = i;
        break;
      }
    }
  }
  if (end < origChars.length) {
    const scanEnd = Math.min(origChars.length, end + KWIC_BOUNDARY_SLACK);
    for (let i = end; i < scanEnd; i += 1) {
      if (SENTENCE_BOUNDARY_RE.test(origChars[i]!)) {
        end = i + 1;
        break;
      }
    }
  }

  const excerpt = origChars.slice(start, end);
  const rawSlice = (typeof excerpt === "string" ? excerpt : excerpt.join(""))
    .replace(/\s+/gu, " ")
    .trim();
  if (rawSlice.length === 0) {
    return "";
  }
  const decorated = `${start > 0 ? "…" : ""}${rawSlice}${end < origChars.length ? "…" : ""}`;
  return truncateCodePoints(decorated, MAX_KWIC_OUTPUT_CHARS);
}
