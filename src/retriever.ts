import { buildKwicSnippet, DEFAULT_KWIC_WINDOW_CHARS } from "./kwic.ts";
import {
  DEFAULT_INCLUDE_ZH_SUBGRAMS,
  forEachFieldToken,
  normalizeMustIncludeTerms,
  tokenizeQueryInternal,
} from "./tokenizer.ts";
import type {
  Bm25fQueryToken,
  BuildIndexOptions,
  FusionStrategy,
  HybridSearchHit,
  HybridSearchOptions,
  HybridSearchResult,
  MustIncludeStatus,
  PlainBm25Document,
  PlainBm25Hit,
  SearchDocument,
} from "./types.ts";
import {
  compareCodePoints,
  normalizeText,
  scoreDocumentVectors,
  toFloat32Array,
} from "./utils.ts";

export const DEFAULT_FUSION_STRATEGY: FusionStrategy = "rsf";
export const DEFAULT_CANDIDATE_POOL_PER_CHANNEL = 40;
export const DEFAULT_RRF_K = 60;
export const DEFAULT_CONVEX_VECTOR_ALPHA = 0.2;
export const DEFAULT_ACTIVE_VECTOR_ONLY_MIN_COSINE = 0.38;
export const DEFAULT_ACTIVE_VECTOR_ONLY_MIN_Z_SCORE = 2.5;
export const DEFAULT_PASSIVE_VECTOR_ONLY_MIN_Z_SCORE = 2.85;

const MAX_ADAPTIVE_ALPHA = 0.9;
const ADAPTIVE_COSINE_FLOOR = 0.2;
const FULL_VECTOR_SPAN = 0.5;
const CLEAR_LEXICAL_LEAD = 0.25;

const BM25F_K1 = 1.2;
const METADATA_WEIGHT = 2;
const FIELD_B = 0.5;
const MIN_CORPUS_FOR_STATS = 15;
const MAD_TO_SIGMA = 1.4826;
const MIN_LEXICAL_INFO_MASS = 0.1;
const SCORE_EPSILON = 1e-9;
const PLAIN_BM25_B = 0.65;
const PLAIN_BM25_CONTEXT_WEIGHT = 0.25;

interface IndexedDocMeta<TMeta> {
  readonly document: SearchDocument<TMeta>;
  readonly normTitle: string;
  readonly normAliases: string;
  readonly names: readonly string[];
  readonly normSummary: string;
  readonly normContent: string;
  readonly embedding: Float32Array | null;
  readonly embeddingModel: string | undefined;
}

interface Bm25Field {
  readonly weight: number;
  readonly b: number;
  readonly lengths: number[];
  totalLength: number;
}

/** Each posting is a pair [docIdx * fieldCount + fieldIdx, tf], in ascending order. */
type TermPostings = [docFreq: number, ...pairs: number[]];

interface LexicalIndex {
  readonly docCount: number;
  readonly fields: readonly Bm25Field[];
  readonly terms: ReadonlyMap<string, TermPostings>;
}

declare const hybridIndexBrand: unique symbol;

interface InternalHybridIndex<TMeta> extends LexicalIndex {
  readonly _docs: readonly IndexedDocMeta<TMeta>[];
}

const INDEX_INTERNALS = new WeakMap<object, InternalHybridIndex<unknown>>();

/**
 * Opaque, immutable in-memory inverted BM25F index returned by `buildHybridIndex`.
 */
export interface HybridIndex<TMeta = unknown> {
  readonly docCount: number;
  readonly includeZhSubgrams: boolean;
  readonly [hybridIndexBrand]?: (meta: TMeta) => TMeta;
}

function unwrapIndex<TMeta>(
  index: HybridIndex<TMeta>,
): InternalHybridIndex<TMeta> {
  const internal = INDEX_INTERNALS.get(index);
  if (!internal) {
    throw new TypeError(
      "Invalid HybridIndex handle; create it via buildHybridIndex().",
    );
  }
  return internal as InternalHybridIndex<TMeta>;
}

function smoothedIdf(docCount: number, docFreq: number): number {
  // Clamp unseen terms to df = 1 so they match a 1-in-N entity instead of exceeding df = 1.
  const effectiveDf = Math.max(1, docFreq);
  return Math.log((docCount - effectiveDf + 0.5) / (effectiveDf + 0.5) + 1);
}

function createField(weight: number, b: number): Bm25Field {
  return { weight, b, lengths: [], totalLength: 0 };
}

function indexDocument(
  fields: readonly Bm25Field[],
  terms: Map<string, TermPostings>,
  normalizedTexts: readonly string[],
  includeZhSubgrams: boolean,
): void {
  const docIdx = fields[0]!.lengths.length;
  const firstSlot = docIdx * fields.length;
  for (let fieldIdx = 0; fieldIdx < fields.length; fieldIdx += 1) {
    const field = fields[fieldIdx]!;
    const slot = firstSlot + fieldIdx;
    const length = forEachFieldToken(
      normalizedTexts[fieldIdx]!,
      includeZhSubgrams,
      (term) => {
        const list = terms.get(term);
        if (!list) {
          terms.set(term, [1, slot, 1]);
          return;
        }
        // Only the last posting can belong to the current document or field.
        const lastSlot = list[list.length - 2]!;
        if (lastSlot === slot) {
          list[list.length - 1]! += 1;
          return;
        }
        if (lastSlot < firstSlot) {
          list[0] += 1;
        }
        list.push(slot, 1);
      },
    );
    field.lengths.push(length);
    field.totalLength += length;
  }
}

function normalizeAliases(
  normTitle: string,
  validAliases: readonly string[],
): string[] {
  const seen = new Set([normTitle.trim()]);
  const values: string[] = [];
  for (const alias of validAliases) {
    const norm = normalizeText(alias);
    if (seen.has(norm)) {
      continue;
    }
    seen.add(norm);
    values.push(norm);
  }
  return values;
}

/**
 * Compiles an immutable in-memory inverted BM25F index over `documents`.
 * Build once when documents change and reuse across queries for millisecond latency.
 */
export function buildHybridIndex<TMeta = unknown>(
  documents: readonly SearchDocument<TMeta>[],
  options: BuildIndexOptions = {},
): HybridIndex<TMeta> {
  const includeZhSubgrams =
    options.includeZhSubgrams ?? DEFAULT_INCLUDE_ZH_SUBGRAMS;
  const skipSlashPrefixed = options.skipSlashPrefixedAliases ?? true;

  const docs: IndexedDocMeta<TMeta>[] = [];
  const terms = new Map<string, TermPostings>();
  const fields = [
    createField(METADATA_WEIGHT, FIELD_B),
    createField(METADATA_WEIGHT, FIELD_B),
    createField(METADATA_WEIGHT, FIELD_B),
    createField(1, FIELD_B),
  ];

  for (const doc of documents) {
    const rawTitle = doc.title?.trim() ?? "";
    const validAliases = (doc.aliases ?? [])
      .map((raw) => raw.trim())
      .filter(
        (trimmed) => trimmed.length > 0 && !(skipSlashPrefixed && trimmed.startsWith("/")),
      );
    const summary = doc.summary?.trim() ?? "";
    const content = doc.content?.trim() ?? "";
    if (
      rawTitle.length === 0 &&
      validAliases.length === 0 &&
      summary.length === 0 &&
      content.length === 0
    ) {
      continue;
    }
    const name = rawTitle || validAliases[0];
    const normTitle = normalizeText(name || doc.id);
    const names = normalizeAliases(normTitle, validAliases);
    // Keep alias boundaries for exact comparisons, even for multiline names.
    const normAliases = names.join("\n");
    if (name) {
      names.push(normTitle);
    }
    const normSummary = normalizeText(summary);
    const normContent = normalizeText(content);
    indexDocument(
      fields,
      terms,
      [normTitle, normAliases, normSummary, normContent],
      includeZhSubgrams,
    );

    docs.push({
      document: doc,
      names,
      normTitle,
      normAliases,
      normSummary,
      normContent,
      embedding:
        doc.embedding && doc.embedding.length > 0
          ? toFloat32Array(doc.embedding)
          : null,
      embeddingModel: doc.embeddingModel,
    });
  }

  const handle: HybridIndex<TMeta> = Object.freeze({
    docCount: docs.length,
    includeZhSubgrams,
  });
  INDEX_INTERNALS.set(handle, {
    docCount: docs.length,
    _docs: docs,
    terms,
    fields,
  });
  return handle;
}

function weightedFieldTf(field: Bm25Field, docIdx: number, tf: number): number {
  const { weight, b, lengths, totalLength } = field;
  if (totalLength <= 0) {
    return 0;
  }
  const avgLen = totalLength / lengths.length;
  const normDenom = 1 - b + b * (lengths[docIdx]! / avgLen);
  return weight * (tf / (normDenom > SCORE_EPSILON ? normDenom : 1));
}

function computeBm25fScores(
  snapshot: LexicalIndex,
  queryTokens: readonly Bm25fQueryToken[],
  unitCount: number,
  isEligible: (docIdx: number) => boolean,
): {
  readonly scores: Map<number, number>;
  readonly strongDocIds: Set<number>;
  readonly wordDocIds: Set<number>;
  readonly subgramDocIds: Set<number>;
  readonly termIdfs: Map<string, number>;
} {
  const scores = new Map<number, number>();
  const strongDocIds = new Set<number>();
  const wordDocIds = new Set<number>();
  const subgramDocIds = new Set<number>();
  const termIdfs = new Map<string, number>();
  if (snapshot.docCount === 0 || queryTokens.length === 0) {
    return { scores, strongDocIds, wordDocIds, subgramDocIds, termIdfs };
  }

  const matchedCoreMass = new Map<number, number>();
  const n = snapshot.docCount;
  const fieldCount = snapshot.fields.length;
  const useIdfCoverage = n >= MIN_CORPUS_FOR_STATS;
  let totalCoreMass = 0;

  for (const token of queryTokens) {
    const postings = snapshot.terms.get(token.key);
    const docFreq = postings?.[0] ?? 0;
    const termFactor = token.weight * smoothedIdf(n, docFreq);
    const covMass = useIdfCoverage ? termFactor : token.weight;
    if (token.canTriggerStandalone && token.countsInCoverageDenom !== false) {
      totalCoreMass += covMass;
    }
    if (!postings) {
      continue;
    }
    termIdfs.set(token.key, termFactor);
    const isSubgram = token.key.startsWith("b:");
    // Gather all fields for this document before applying BM25 saturation.
    let i = 1;
    while (i < postings.length) {
      const docIdx = Math.floor(postings[i]! / fieldCount);
      const firstSlot = docIdx * fieldCount;
      let tfHat = 0;
      do {
        const field = snapshot.fields[postings[i]! - firstSlot]!;
        tfHat += weightedFieldTf(field, docIdx, postings[i + 1]!);
        i += 2;
      } while (i < postings.length && postings[i]! < firstSlot + fieldCount);
      if (tfHat === 0 || !isEligible(docIdx)) {
        continue;
      }
      if (token.canTriggerStandalone) {
        matchedCoreMass.set(
          docIdx,
          (matchedCoreMass.get(docIdx) ?? 0) + covMass,
        );
      }
      if (isSubgram) {
        subgramDocIds.add(docIdx);
      } else {
        wordDocIds.add(docIdx);
      }
      const saturated = (tfHat * (BM25F_K1 + 1)) / (tfHat + BM25F_K1);
      scores.set(docIdx, (scores.get(docIdx) ?? 0) + termFactor * saturated);
    }
  }

  if (totalCoreMass > SCORE_EPSILON) {
    const requiredCoverage = 1 / (Math.max(1, unitCount) + 1);
    const minInfoMass =
      n >= MIN_CORPUS_FOR_STATS && totalCoreMass >= MIN_LEXICAL_INFO_MASS
        ? MIN_LEXICAL_INFO_MASS
        : 0;
    for (const [docIdx, matchedMass] of matchedCoreMass) {
      if (
        matchedMass > SCORE_EPSILON &&
        matchedMass >= minInfoMass &&
        matchedMass / totalCoreMass >= requiredCoverage
      ) {
        strongDocIds.add(docIdx);
      }
    }
  }

  return { scores, strongDocIds, wordDocIds, subgramDocIds, termIdfs };
}

function computeMedianSorted(sorted: Float64Array): number {
  const len = sorted.length;
  const mid = len >> 1;
  return len % 2 === 1
    ? sorted[mid]!
    : (sorted[mid - 1]! + sorted[mid]!) * 0.5;
}

/**
 * Estimates background cosine center and spread using `median + 1.4826 * MAD`
 * so multi-positive semantic clusters do not inflate variance and mask themselves.
 * Falls back to Welford mean/std if MAD collapses to 0 on quantized corpora.
 */
function computeRobustCosineStats(
  values: readonly number[],
  poolSize: number,
): { center: number; scale: number; poolFloor: number } | null {
  const n = values.length;
  if (n < MIN_CORPUS_FOR_STATS) {
    return null;
  }
  const sorted = Float64Array.from(values).sort();
  // Reuse this sort to find the exact top-k boundary before converting to MAD.
  const poolFloor = sorted[n - poolSize] ?? -Infinity;
  const median = computeMedianSorted(sorted);
  for (let i = 0; i < n; i += 1) {
    sorted[i] = Math.abs(sorted[i]! - median);
  }
  const madSigma = MAD_TO_SIGMA * computeMedianSorted(sorted.sort());
  if (madSigma > SCORE_EPSILON) {
    return { center: median, scale: madSigma, poolFloor };
  }
  let meanAcc = 0;
  let m2Acc = 0;
  for (let i = 0; i < n; i += 1) {
    const v = values[i]!;
    const delta = v - meanAcc;
    meanAcc += delta / (i + 1);
    m2Acc += delta * (v - meanAcc);
  }
  const std = Math.sqrt(Math.max(0, m2Acc / n));
  return { center: meanAcc, scale: std, poolFloor };
}

function resolveDocVector<TMeta>(
  doc: IndexedDocMeta<TMeta>,
  expectedModel: string | undefined,
  expectedDim: number,
  vectorMap: ReadonlyMap<string, Float32Array> | undefined,
  vectorMapModel: string | undefined,
): Float32Array | null {
  if (
    vectorMap &&
    (expectedModel === undefined ||
      vectorMapModel === undefined ||
      vectorMapModel === expectedModel)
  ) {
    const direct = vectorMap.get(doc.document.id);
    if (direct && direct.length === expectedDim) {
      return direct;
    }
  }
  if (!doc.embedding || doc.embedding.length !== expectedDim) {
    return null;
  }
  if (
    expectedModel !== undefined &&
    doc.embeddingModel !== undefined &&
    doc.embeddingModel !== expectedModel
  ) {
    return null;
  }
  return doc.embedding;
}

function normalizeDbsf(
  ordered: ReadonlyArray<readonly [number, number]>,
): Map<number, number> {
  const out = new Map<number, number>();
  if (ordered.length === 0) {
    return out;
  }
  let sum = 0;
  for (const [, score] of ordered) {
    sum += score;
  }
  const mean = sum / ordered.length;
  let variance = 0;
  for (const [, score] of ordered) {
    const diff = score - mean;
    variance += diff * diff;
  }
  const std = Math.sqrt(variance / ordered.length);
  if (std <= SCORE_EPSILON) {
    for (const [docIdx] of ordered) {
      out.set(docIdx, 1.0);
    }
    return out;
  }
  const low = mean - 3 * std;
  const span = 6 * std;
  for (const [docIdx, score] of ordered) {
    const clamped = Math.max(low, Math.min(low + span, score));
    out.set(docIdx, (clamped - low) / span);
  }
  return out;
}

function adaptiveVectorWeight(span: number, lexicalLead: number): number {
  // Discount the semantic channel only when the cosine tail is narrow AND
  // the lexical winner is isolated. Squaring keeps the transition gradual.
  const uncertainty = Math.min(1, Math.max(0, 2 * (1 - span / FULL_VECTOR_SPAN)));
  const separation = Math.min(1, lexicalLead / CLEAR_LEXICAL_LEAD);
  return MAX_ADAPTIVE_ALPHA -
    (MAX_ADAPTIVE_ALPHA - DEFAULT_CONVEX_VECTOR_ALPHA) * uncertainty ** 2 * separation;
}

function fuseChannelCandidates(args: {
  readonly bm25Top: ReadonlyArray<readonly [number, number]>;
  readonly vecTop: ReadonlyArray<readonly [number, number]>;
  readonly bm25Scores: ReadonlyMap<number, number>;
  readonly cosines: ReadonlyMap<number, number>;
  readonly vectorFloor: number;
  readonly candidateDocIds: ReadonlySet<number>;
  readonly strategy: FusionStrategy;
  readonly rrfK: number;
  readonly convexVectorAlpha: number;
  readonly adaptive: boolean;
  readonly exactNames: ReadonlySet<number>;
}): Map<number, number> {
  const fused = new Map<number, number>();
  if (args.strategy === "rrf") {
    const bm25Rank = new Map<number, number>();
    for (let i = 0; i < args.bm25Top.length; i += 1) {
      bm25Rank.set(args.bm25Top[i]![0], i);
    }
    const vecRank = new Map<number, number>();
    for (let i = 0; i < args.vecTop.length; i += 1) {
      vecRank.set(args.vecTop[i]![0], i);
    }
    for (const docIdx of args.candidateDocIds) {
      const rLex = bm25Rank.get(docIdx);
      const rVec = vecRank.get(docIdx);
      let score = 0;
      if (rLex !== undefined) {
        score += 1 / (args.rrfK + rLex + 1);
      }
      if (rVec !== undefined) {
        score += 1 / (args.rrfK + rVec + 1);
      }
      fused.set(docIdx, score);
    }
    return fused;
  }

  if (args.strategy === "rsf") {
    const maxLex = args.bm25Top.length > 0 ? args.bm25Top[0]![1] : 0;
    const hasLex = maxLex > SCORE_EPSILON;
    const vecFloor = args.vectorFloor;
    const maxVec =
      args.vecTop.length > 0 ? args.vecTop[0]![1] : Number.NEGATIVE_INFINITY;
    const vecSpan = maxVec - vecFloor;
    const hasVec = args.vecTop.length > 0 && vecSpan > SCORE_EPSILON;
    const lexicalLead = hasLex ? 1 - (args.bm25Top[1]?.[1] ?? 0) / maxLex : 0;
    const weight = args.adaptive
      ? adaptiveVectorWeight(vecSpan, lexicalLead)
      : args.convexVectorAlpha;
    const alpha = hasLex && hasVec ? weight : hasVec ? 1 : 0;

    for (const docIdx of args.candidateDocIds) {
      const rawLex = args.bm25Scores.get(docIdx) ?? 0;
      const sLex = hasLex ? Math.min(1, Math.max(0, rawLex) / maxLex) : 0;
      const rawCos = args.cosines.get(docIdx);
      const sVec =
        hasVec && rawCos !== undefined
          ? Math.min(1, Math.max(0, rawCos - vecFloor) / vecSpan)
          : 0;
      const lexical = args.adaptive && hasVec ? sLex * sLex : sLex;
      const score = alpha * sVec + (1 - alpha) * lexical;
      // Keep exact names in a separate score band without changing the order
      // among multiple records sharing the same name.
      const band = args.exactNames.has(docIdx) ? 2 : 0;
      fused.set(docIdx, !hasVec || args.exactNames.size === 0 ? score : (score + band) / 3);
    }
    return fused;
  }

  const normLex = normalizeDbsf(args.bm25Top);
  const normVec = normalizeDbsf(args.vecTop);
  const hasLex = normLex.size > 0;
  const hasVec = normVec.size > 0;
  const alpha = hasLex && hasVec ? args.convexVectorAlpha : hasVec ? 1 : 0;

  for (const docIdx of args.candidateDocIds) {
    const sLex = normLex.get(docIdx) ?? 0;
    const sVec = normVec.get(docIdx) ?? 0;
    fused.set(docIdx, alpha * sVec + (1 - alpha) * sLex);
  }
  return fused;
}

function docMatchesAllTerms<TMeta>(
  doc: IndexedDocMeta<TMeta>,
  normMustTerms: readonly string[],
): boolean {
  for (const term of normMustTerms) {
    if (
      !doc.normTitle.includes(term) &&
      !doc.normAliases.includes(term) &&
      !doc.normSummary.includes(term) &&
      !doc.normContent.includes(term)
    ) {
      return false;
    }
  }
  return true;
}

/**
 * Queries a compiled `HybridIndex` using multi-field Okapi BM25F, exact
 * `Float32Array` cosine similarity with robust median/MAD tail gating,
 * lower-bound anchored RSF/RRF/DBSF fusion, full-corpus `mustInclude`
 * intersection with soft fallback, and O(N) difference-array KWIC snippets.
 */
export function searchHybridIndex<TMeta = unknown>(
  index: HybridIndex<TMeta>,
  options: HybridSearchOptions,
): HybridSearchResult<TMeta> {
  const internal = unwrapIndex(index);
  const cleanQuery = options.queryText.trim();
  const mustIncludeTerms = normalizeMustIncludeTerms(options.mustInclude);
  if (cleanQuery.length === 0 && mustIncludeTerms.length === 0) {
    return {
      hits: [],
      mustIncludeTerms: [],
      mustIncludeStatus: "none",
      bm25HitCount: 0,
      vectorHitCount: 0,
      topCosine: null,
      queryTermIdfs: new Map(),
    };
  }

  if (index.docCount === 0) {
    return {
      hits: [],
      mustIncludeTerms,
      mustIncludeStatus: mustIncludeTerms.length > 0 ? "relaxed" : "none",
      bm25HitCount: 0,
      vectorHitCount: 0,
      topCosine: null,
      queryTermIdfs: new Map(),
    };
  }

  const strategy = options.strategy ?? DEFAULT_FUSION_STRATEGY;
  const rrfK = options.rrfK ?? DEFAULT_RRF_K;
  const convexVectorAlpha =
    options.convexVectorAlpha ?? DEFAULT_CONVEX_VECTOR_ALPHA;
  const minVectorOnlyCosine =
    options.minVectorOnlyCosine ?? DEFAULT_ACTIVE_VECTOR_ONLY_MIN_COSINE;
  const lexicalMode = options.lexicalMode ?? "hybrid";
  const limit = Math.max(1, Math.floor(options.limit ?? 10));
  const poolSize = Math.max(
    limit,
    Math.floor(options.candidatePoolSize ?? DEFAULT_CANDIDATE_POOL_PER_CHANNEL),
  );
  const kwicWindowChars = options.kwicWindowChars ?? DEFAULT_KWIC_WINDOW_CHARS;

  const isEligible = (docIdx: number): boolean => {
    const id = internal._docs[docIdx]!.document.id;
    return !options.excludeIds?.has(id);
  };

  const { tokens: queryTokens, unitCount } = tokenizeQueryInternal(
    cleanQuery,
    index.includeZhSubgrams,
  );
  const {
    scores: bm25Scores,
    strongDocIds,
    wordDocIds,
    subgramDocIds,
    termIdfs,
  } = computeBm25fScores(internal, queryTokens, unitCount, isEligible);

  const cosines = new Map<number, number>();
  let allSims: number[] = [];
  let topCosine: number | null = null;
  const qEmb = options.queryEmbedding;
  if (qEmb && qEmb.vector.length > 0) {
    const queryVec = toFloat32Array(qEmb.vector);
    const docIds: number[] = [];
    const vectors: Float32Array[] = [];
    for (let docIdx = 0; docIdx < internal.docCount; docIdx += 1) {
      if (!isEligible(docIdx)) {
        continue;
      }
      const vec = resolveDocVector(
        internal._docs[docIdx]!,
        qEmb.model,
        queryVec.length,
        options.vectorMap,
        options.vectorMapModel,
      );
      if (!vec) {
        continue;
      }
      docIds.push(docIdx);
      vectors.push(vec);
    }
    allSims = scoreDocumentVectors(queryVec, vectors);
    for (let i = 0; i < allSims.length; i += 1) {
      const sim = allSims[i]!;
      cosines.set(docIds[i]!, sim);
      if (topCosine === null || sim > topCosine) {
        topCosine = sim;
      }
    }
  }

  const robustStats = computeRobustCosineStats(allSims, poolSize);
  const adaptive =
    strategy === "rsf" &&
    lexicalMode === "hybrid" &&
    options.convexVectorAlpha === undefined &&
    cosines.size > 0;
  const useAdaptiveFloor =
    adaptive &&
    options.minVectorOnlyCosine === undefined &&
    options.minVectorOnlyZScore === undefined &&
    robustStats !== null &&
    robustStats.scale > SCORE_EPSILON;
  const cosineFloor = useAdaptiveFloor ? ADAPTIVE_COSINE_FLOOR : minVectorOnlyCosine;
  const defaultZ =
    lexicalMode === "hybrid"
      ? DEFAULT_ACTIVE_VECTOR_ONLY_MIN_Z_SCORE
      : DEFAULT_PASSIVE_VECTOR_ONLY_MIN_Z_SCORE;
  const { minVectorOnlyZScore: effectiveZ = defaultZ } = options;
  const effectiveVectorOnlyMinCosine =
    effectiveZ !== null &&
    Number.isFinite(effectiveZ) &&
    effectiveZ > 0 &&
    robustStats !== null &&
    robustStats.scale > SCORE_EPSILON
      ? Math.max(
          cosineFloor,
          robustStats.center + effectiveZ * robustStats.scale,
        )
      : cosineFloor;

  if (lexicalMode === "rerank_only") {
    for (const [docIdx, sim] of cosines) {
      if (sim < effectiveVectorOnlyMinCosine) {
        cosines.delete(docIdx);
      }
    }
    if (cosines.size === 0) {
      return {
        hits: [],
        mustIncludeTerms,
        mustIncludeStatus: mustIncludeTerms.length > 0 ? "relaxed" : "none",
        bm25HitCount: 0,
        vectorHitCount: 0,
        topCosine,
        queryTermIdfs: termIdfs,
      };
    }
  }

  const sortDescByScore = (
    a: readonly [number, number],
    b: readonly [number, number],
  ): number =>
    b[1] !== a[1]
      ? b[1] - a[1]
      : compareCodePoints(
          internal._docs[a[0]]!.document.id,
          internal._docs[b[0]]!.document.id,
        );

  const qualifiesLexically = (docIdx: number): boolean =>
    strongDocIds.has(docIdx) ||
    (cosines.get(docIdx) ?? -Infinity) >= effectiveVectorOnlyMinCosine;

  // A vector match must not consume a lexical pool slot. Weak lexical evidence
  // still contributes to fusion after admission through the vector channel.
  const bm25Entries = Array.from(bm25Scores.entries()).filter(
    ([docIdx, score]) =>
      score > 0 &&
      (lexicalMode === "rerank_only" ? cosines.has(docIdx) : strongDocIds.has(docIdx)),
  );
  bm25Entries.sort(sortDescByScore);
  // mustInclude may select a document outside the normal pool. Keep all such
  // scores. Otherwise only ties at or above the known boundary need sorting.
  const poolFloor = mustIncludeTerms.length ? -Infinity : robustStats?.poolFloor ?? -Infinity;
  const vecEntries: Array<[number, number]> = [];
  let vectorHitCount = 0;
  for (const [docIdx, sim] of cosines) {
    if (sim >= effectiveVectorOnlyMinCosine) {
      vectorHitCount += 1;
    }
    if (sim >= poolFloor) {
      vecEntries.push([docIdx, sim]);
    }
  }
  vecEntries.sort(sortDescByScore);

  const bm25Top = bm25Entries.slice(0, poolSize);
  const vecTop = vecEntries.slice(0, poolSize);

  const candidateDocIds = new Set<number>();
  for (const [docIdx] of bm25Top) {
    candidateDocIds.add(docIdx);
  }
  for (const [docIdx, sim] of vecTop) {
    if (strongDocIds.has(docIdx) || sim >= effectiveVectorOnlyMinCosine) {
      candidateDocIds.add(docIdx);
    }
  }

  const normMustTerms = mustIncludeTerms.map((term) => normalizeText(term));
  let mustIncludeStatus: MustIncludeStatus = "none";
  const strictDocIds = new Set<number>();
  if (normMustTerms.length > 0) {
    for (let docIdx = 0; docIdx < index.docCount; docIdx += 1) {
      if (!isEligible(docIdx)) {
        continue;
      }
      if (lexicalMode === "rerank_only" && !cosines.has(docIdx)) {
        continue;
      }
      if (
        cleanQuery.length > 0 &&
        lexicalMode !== "rerank_only" &&
        !qualifiesLexically(docIdx)
      ) {
        continue;
      }
      if (docMatchesAllTerms(internal._docs[docIdx]!, normMustTerms)) {
        strictDocIds.add(docIdx);
      }
    }
    mustIncludeStatus = strictDocIds.size > 0 ? "matched" : "relaxed";
  }

  const activeDocIds =
    mustIncludeStatus === "matched" ? strictDocIds : candidateDocIds;
  if (activeDocIds.size === 0) {
    return {
      hits: [],
      mustIncludeTerms,
      mustIncludeStatus,
      bm25HitCount: bm25Entries.length,
      vectorHitCount,
      topCosine,
      queryTermIdfs: termIdfs,
    };
  }

  const bm25Pool =
    mustIncludeStatus === "matched"
      ? bm25Entries.filter(([docIdx]) => strictDocIds.has(docIdx))
      : bm25Top;
  const vecPool =
    mustIncludeStatus === "matched"
      ? vecEntries.filter(([docIdx]) => strictDocIds.has(docIdx))
      : vecTop.filter(([docIdx]) => candidateDocIds.has(docIdx));

  const exactNames = new Set<number>();
  if (adaptive && cleanQuery.length > 0) {
    const name = normalizeText(cleanQuery);
    for (const docIdx of activeDocIds) {
      if (internal._docs[docIdx]!.names.includes(name)) {
        exactNames.add(docIdx);
      }
    }
  }
  const fusedScores = fuseChannelCandidates({
    bm25Top: bm25Pool,
    vecTop: vecPool,
    bm25Scores,
    cosines,
    vectorFloor: robustStats?.center ?? 0,
    candidateDocIds: activeDocIds,
    strategy,
    rrfK,
    convexVectorAlpha,
    adaptive,
    exactNames,
  });

  const orderedDocIds = Array.from(activeDocIds).toSorted((a, b) => {
    const scoreDiff = (fusedScores.get(b) ?? 0) - (fusedScores.get(a) ?? 0);
    if (Math.abs(scoreDiff) > SCORE_EPSILON) {
      return scoreDiff;
    }
    const bm25Diff = (bm25Scores.get(b) ?? 0) - (bm25Scores.get(a) ?? 0);
    if (Math.abs(bm25Diff) > SCORE_EPSILON) {
      return bm25Diff;
    }
    const cosA = cosines.get(a) ?? -Infinity;
    const cosB = cosines.get(b) ?? -Infinity;
    if (cosB !== cosA) {
      return cosB - cosA;
    }
    return compareCodePoints(
      internal._docs[a]!.document.id,
      internal._docs[b]!.document.id,
    );
  });

  const hits: HybridSearchHit<TMeta>[] = [];
  for (const docIdx of orderedDocIds.slice(0, limit)) {
    const doc = internal._docs[docIdx]!;
    hits.push({
      id: doc.document.id,
      document: doc.document,
      score: fusedScores.get(docIdx) ?? 0,
      bm25Score: bm25Scores.get(docIdx) ?? 0,
      lexicalStrong: strongDocIds.has(docIdx),
      matchedWord: wordDocIds.has(docIdx),
      matchedSubgram: subgramDocIds.has(docIdx),
      cosine: cosines.get(docIdx) ?? null,
      kwicSnippet: buildKwicSnippet(
        doc.document.content ?? "",
        termIdfs,
        mustIncludeTerms,
        kwicWindowChars,
      ),
      matchedMustInclude: strictDocIds.has(docIdx),
    });
  }

  return {
    hits,
    mustIncludeTerms,
    mustIncludeStatus,
    bm25HitCount: bm25Entries.length,
    vectorHitCount,
    topCosine,
    queryTermIdfs: termIdfs,
  };
}

/**
 * Convenience one-shot helper that builds an index and runs a single query.
 * For repeated queries against the same corpus, call `buildHybridIndex` once
 * and reuse it with `searchHybridIndex`.
 */
export function searchDocuments<TMeta = unknown>(
  documents: readonly SearchDocument<TMeta>[],
  options: HybridSearchOptions & BuildIndexOptions,
): HybridSearchResult<TMeta> {
  const index = buildHybridIndex(documents, options);
  return searchHybridIndex(index, options);
}

/**
 * Single-field Okapi BM25 scorer reusing the same ICU `zh-CN` tokenizer,
 * balanced Han bigrams, smoothed IDF, and Laplace `1 / (U + 1)` coverage core.
 * Supports a primary query plus optional trailing context text (`0.25x` weight).
 */
export function scorePlainDocumentsBm25(args: {
  readonly docs: readonly PlainBm25Document[];
  readonly queryText: string;
  readonly contextQueryText?: string;
  readonly includeZhSubgrams?: boolean;
}): readonly PlainBm25Hit[] {
  const includeZhSubgrams =
    args.includeZhSubgrams ?? DEFAULT_INCLUDE_ZH_SUBGRAMS;
  const primaryQuery = args.queryText.trim();
  const contextQuery = args.contextQueryText?.trim() ?? "";
  if (
    args.docs.length === 0 ||
    (primaryQuery.length === 0 && contextQuery.length === 0)
  ) {
    return [];
  }

  const docIds: string[] = [];
  const fields = [createField(1, PLAIN_BM25_B)];
  const terms = new Map<string, TermPostings>();

  for (const doc of args.docs) {
    const text = doc.text.trim();
    if (text.length === 0) {
      continue;
    }
    docIds.push(doc.id);
    indexDocument(fields, terms, [normalizeText(text)], includeZhSubgrams);
  }

  const snapshot = { docCount: docIds.length, fields, terms };
  const score = (query: string) => {
    const { tokens, unitCount } = tokenizeQueryInternal(
      query,
      includeZhSubgrams,
    );
    return computeBm25fScores(snapshot, tokens, unitCount, () => true);
  };
  const primary = score(primaryQuery);
  const context = contextQuery ? score(contextQuery) : null;

  const hits: PlainBm25Hit[] = [];
  for (let docIdx = 0; docIdx < docIds.length; docIdx += 1) {
    const pStrong = primary.strongDocIds.has(docIdx);
    const cStrong = context?.strongDocIds.has(docIdx) ?? false;
    if (!pStrong && !cStrong) {
      continue;
    }
    const pScore = pStrong ? (primary.scores.get(docIdx) ?? 0) : 0;
    const cScore = cStrong ? (context?.scores.get(docIdx) ?? 0) : 0;
    const combined = pScore + cScore * PLAIN_BM25_CONTEXT_WEIGHT;
    if (combined <= SCORE_EPSILON) {
      continue;
    }
    hits.push({
      id: docIds[docIdx]!,
      score: combined,
      lexicalStrong: true,
      matchedPrimary: pStrong,
    });
  }

  hits.sort((a, b) => {
    if (a.matchedPrimary !== b.matchedPrimary) {
      return a.matchedPrimary ? -1 : 1;
    }
    if (Math.abs(b.score - a.score) > SCORE_EPSILON) {
      return b.score - a.score;
    }
    return compareCodePoints(a.id, b.id);
  });
  return hits;
}
