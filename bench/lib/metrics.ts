/**
 * Ranking metrics. Every function takes the engine's returned id list (best
 * first) and the set of relevant ids, and returns a value in `[0, 1]`.
 *
 * Abstention is represented by an empty ranking: it scores 0 on every positive
 * metric and counts as "did not return anything" for the no-answer metric.
 */

const EPSILON = 1e-12;

/** Reciprocal rank of the first relevant hit within the top `k`. */
export function reciprocalRankAt(
  ranking: readonly string[],
  relevant: ReadonlySet<string>,
  k: number,
): number {
  const limit = Math.min(k, ranking.length);
  for (let i = 0; i < limit; i += 1) {
    if (relevant.has(ranking[i] as string)) {
      return 1 / (i + 1);
    }
  }
  return 0;
}

/** Fraction of relevant documents found within the top `k`. */
export function recallAt(
  ranking: readonly string[],
  relevant: ReadonlySet<string>,
  k: number,
): number {
  if (relevant.size === 0) {
    return Number.NaN;
  }
  let found = 0;
  const limit = Math.min(k, ranking.length);
  for (let i = 0; i < limit; i += 1) {
    if (relevant.has(ranking[i] as string)) {
      found += 1;
    }
  }
  return found / relevant.size;
}

/**
 * Binary-relevance nDCG@k with the usual `1 / log2(i + 2)` discount.
 *
 * Only document ids in `relevant` earn gain. The ideal DCG uses
 * `min(|relevant|, k)` documents, so a query with more relevant documents than
 * `k` can still reach 1.0.
 */
export function ndcgAt(
  ranking: readonly string[],
  relevant: ReadonlySet<string>,
  k: number,
): number {
  if (relevant.size === 0) {
    return Number.NaN;
  }
  let dcg = 0;
  const limit = Math.min(k, ranking.length);
  for (let i = 0; i < limit; i += 1) {
    if (relevant.has(ranking[i] as string)) {
      dcg += 1 / Math.log2(i + 2);
    }
  }
  const idealHits = Math.min(relevant.size, k);
  let idcg = 0;
  for (let i = 0; i < idealHits; i += 1) {
    idcg += 1 / Math.log2(i + 2);
  }
  return idcg < EPSILON ? 0 : dcg / idcg;
}

export interface MetricSummary {
  readonly count: number;
  readonly recall5: number;
  readonly recall10: number;
  readonly mrr10: number;
  readonly ndcg10: number;
}

function mean(values: readonly number[]): number {
  if (values.length === 0) {
    return Number.NaN;
  }
  let sum = 0;
  for (const value of values) {
    sum += value;
  }
  return sum / values.length;
}

export function summarize(
  rows: readonly {
    readonly recall5: number;
    readonly recall10: number;
    readonly rr10: number;
    readonly ndcg10: number;
  }[],
): MetricSummary {
  return {
    count: rows.length,
    recall5: mean(rows.map((row) => row.recall5)),
    recall10: mean(rows.map((row) => row.recall10)),
    mrr10: mean(rows.map((row) => row.rr10)),
    ndcg10: mean(rows.map((row) => row.ndcg10)),
  };
}

/**
 * Fraction of no-answer queries for which the engine returned at least one
 * document. Lower is better; engines with no abstention mechanism score ~1.
 */
export function falseRecallRate(
  outcomes: readonly { readonly returned: number }[],
): number {
  if (outcomes.length === 0) {
    return Number.NaN;
  }
  const recalled = outcomes.filter((row) => row.returned >= 1).length;
  return recalled / outcomes.length;
}
