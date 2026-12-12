import type { Bm25fQueryToken } from "./types.ts";
import { normalizeText } from "./utils.ts";

export const DEFAULT_INCLUDE_ZH_SUBGRAMS = true;
export const MAX_MUST_INCLUDE_TERMS = 4;
export const MAX_MUST_INCLUDE_TERM_CHARS = 40;

const HAN_FRAGMENT_WEIGHT = 0.4;
const HAN_OOV_BIGRAM_WEIGHT = 0.85;
const PHRASE_WEIGHT = 0.35;

const HAN_CHAR_RE = /\p{Script=Han}/u;
const HAN_RUN_RE = /\p{Script=Han}{2,}/gu;
const PHRASE_GAP_RE = /^[ \t-]+$/u;

const zhWordSegmenter = new Intl.Segmenter("zh-CN", { granularity: "word" });

export function addDocumentFieldTokens(
  rawText: string,
  includeZhSubgrams: boolean,
  tfOut: Map<string, number>,
): number {
  const norm = normalizeText(rawText).trim();
  if (norm.length === 0) {
    return 0;
  }
  let length = 0;
  let prevNonHan: string | null = null;
  let prevNonHanEnd = -1;
  for (const part of zhWordSegmenter.segment(norm)) {
    if (!part.isWordLike) {
      continue;
    }
    const seg = part.segment;
    const isHan = HAN_CHAR_RE.test(seg);
    if (!isHan && seg.length < 2) {
      prevNonHan = null;
      prevNonHanEnd = -1;
      continue;
    }
    const key = `w:${seg}`;
    tfOut.set(key, (tfOut.get(key) ?? 0) + 1);
    length += 1;
    if (!isHan) {
      if (
        prevNonHan !== null &&
        PHRASE_GAP_RE.test(norm.slice(prevNonHanEnd, part.index))
      ) {
        const phraseKey = `p:${prevNonHan} ${seg}`;
        tfOut.set(phraseKey, (tfOut.get(phraseKey) ?? 0) + 1);
      }
      prevNonHan = seg;
      prevNonHanEnd = part.index + seg.length;
    } else {
      prevNonHan = null;
      prevNonHanEnd = -1;
    }
  }
  if (includeZhSubgrams) {
    HAN_RUN_RE.lastIndex = 0;
    let match = HAN_RUN_RE.exec(norm);
    while (match !== null) {
      const chars = Array.from(match[0]);
      for (let i = 0; i < chars.length - 1; i += 1) {
        const key = `b:${chars[i]!}${chars[i + 1]!}`;
        tfOut.set(key, (tfOut.get(key) ?? 0) + 1);
      }
      match = HAN_RUN_RE.exec(norm);
    }
  }
  return length;
}

export function tokenizeQueryInternal(
  queryText: string,
  includeZhSubgrams = DEFAULT_INCLUDE_ZH_SUBGRAMS,
): {
  readonly tokens: Bm25fQueryToken[];
  readonly unitCount: number;
} {
  const norm = normalizeText(queryText).trim();
  if (norm.length === 0) {
    return { tokens: [], unitCount: 0 };
  }
  const weights = new Map<
    string,
    { weight: number; strong: boolean; inDenom: boolean }
  >();
  const setMaxWeight = (
    key: string,
    weight: number,
    strong: boolean,
    inDenom = strong,
  ): void => {
    const prev = weights.get(key);
    if (prev === undefined) {
      weights.set(key, { weight, strong, inDenom });
      return;
    }
    weights.set(key, {
      weight: Math.max(prev.weight, weight),
      strong: prev.strong || strong,
      inDenom: prev.inDenom || inDenom,
    });
  };

  let unitCount = 0;
  for (const clause of norm.split(/\s+/u)) {
    if (clause.length === 0) {
      continue;
    }
    const clauseChars = Array.from(clause);
    const isStandaloneSingleHan =
      clauseChars.length === 1 && HAN_CHAR_RE.test(clause);
    if (isStandaloneSingleHan) {
      setMaxWeight(`w:${clause}`, 1, true);
      unitCount += 1;
      continue;
    }
    // ICU offsets are UTF-16. Adjacent code points share the same span object
    // exactly when they belong to the same segmented dictionary word.
    const wordAt = Array.from<{ size: number } | undefined>({
      length: clause.length,
    });
    for (const part of zhWordSegmenter.segment(clause)) {
      if (!part.isWordLike) {
        continue;
      }
      const seg = part.segment;
      const isHan = HAN_CHAR_RE.test(seg);
      if (!isHan && seg.length < 2) {
        continue;
      }
      const segLen = isHan ? Array.from(seg).length : seg.length;
      const isInnerSingle = isHan && segLen === 1;
      if (isInnerSingle) {
        setMaxWeight(`w:${seg}`, HAN_FRAGMENT_WEIGHT, false);
        continue;
      }
      unitCount += 1;
      if (isHan && includeZhSubgrams) {
        wordAt.fill({ size: segLen }, part.index, part.index + seg.length);
        setMaxWeight(`w:${seg}`, 1 - HAN_FRAGMENT_WEIGHT, true);
      } else {
        setMaxWeight(`w:${seg}`, 1, true);
      }
    }
    if (includeZhSubgrams) {
      HAN_RUN_RE.lastIndex = 0;
      let match = HAN_RUN_RE.exec(clause);
      while (match !== null) {
        const chars = Array.from(match[0]);
        let offset = match.index;
        let oovBigramsInRun = 0;
        for (let i = 0; i < chars.length - 1; i += 1) {
          const leftSpan = wordAt[offset];
          offset += chars[i]!.length;
          const rightSpan = wordAt[offset];
          const key = `b:${chars[i]!}${chars[i + 1]!}`;
          if (leftSpan && leftSpan === rightSpan) {
            setMaxWeight(key, HAN_FRAGMENT_WEIGHT / (leftSpan.size - 1), true);
          } else if (leftSpan && rightSpan) {
            // A bridge between two known dictionary words refines rank, never admission.
            setMaxWeight(key, PHRASE_WEIGHT, false);
          } else {
            // A seam with an orphan Han character can trigger admission without
            // double-counting the adjoining dictionary word in the denominator.
            const standalone = !leftSpan && !rightSpan;
            setMaxWeight(key, HAN_OOV_BIGRAM_WEIGHT, true, standalone);
            if (standalone) {
              oovBigramsInRun += 1;
            }
          }
        }
        unitCount += Math.ceil(oovBigramsInRun / 2);
        match = HAN_RUN_RE.exec(clause);
      }
    }
  }

  // Emit adjacent non-Han word pairs (`p:<w1> <w2>`) across spaces/hyphens only.
  let prevNonHan: string | null = null;
  let prevNonHanEnd = -1;
  for (const part of zhWordSegmenter.segment(norm)) {
    if (!part.isWordLike) {
      continue;
    }
    const seg = part.segment;
    const isHan = HAN_CHAR_RE.test(seg);
    if (!isHan && seg.length >= 2) {
      if (
        prevNonHan !== null &&
        PHRASE_GAP_RE.test(norm.slice(prevNonHanEnd, part.index))
      ) {
        setMaxWeight(`p:${prevNonHan} ${seg}`, PHRASE_WEIGHT, false);
      }
      prevNonHan = seg;
      prevNonHanEnd = part.index + seg.length;
    } else {
      prevNonHan = null;
      prevNonHanEnd = -1;
    }
  }

  return {
    tokens: Array.from(weights.entries(), ([key, info]) => ({
      key,
      weight: info.weight,
      canTriggerStandalone: info.strong,
      ...(info.strong && !info.inDenom ? { countsInCoverageDenom: false } : {}),
    })),
    unitCount,
  };
}

/**
 * Tokenizes a Chinese/bilingual retrieval query with built-in ICU
 * `Intl.Segmenter("zh-CN")`, preserving standalone single-character names,
 * weight-balanced Han bigrams, and non-Han adjacent phrase pairs.
 */
export function tokenizeQuery(
  queryText: string,
  includeZhSubgrams = DEFAULT_INCLUDE_ZH_SUBGRAMS,
): Bm25fQueryToken[] {
  return tokenizeQueryInternal(queryText, includeZhSubgrams).tokens;
}

export function normalizeMustIncludeTerms(
  rawTerms: readonly string[] | undefined,
): string[] {
  if (!rawTerms || rawTerms.length === 0) {
    return [];
  }
  const result: string[] = [];
  const seen = new Set<string>();
  for (const raw of rawTerms) {
    const trimmed = raw.trim();
    if (trimmed.length === 0) {
      continue;
    }
    const chars = Array.from(trimmed);
    const bounded =
      chars.length <= MAX_MUST_INCLUDE_TERM_CHARS
        ? trimmed
        : chars.slice(0, MAX_MUST_INCLUDE_TERM_CHARS).join("").trim();
    const norm = normalizeText(bounded);
    if (norm.length === 0 || seen.has(norm)) {
      continue;
    }
    seen.add(norm);
    result.push(bounded);
    if (result.length >= MAX_MUST_INCLUDE_TERMS) {
      break;
    }
  }
  return result;
}
