/**
 * Paired significance testing for `--compare A B`.
 *
 * The bootstrap resamples *queries* (keeping each query's two paired RR values
 * together) and is driven by a fixed seed, so a comparison is reproducible.
 */

import { mulberry32 } from "./random.ts";

export interface SignTestResult {
  /** Queries where A scored strictly higher. */
  readonly wins: number;
  /** Queries where both scored the same. */
  readonly ties: number;
  /** Queries where B scored strictly higher. */
  readonly losses: number;
  /** Exact two-sided binomial p-value under H0: wins == losses. */
  readonly pValue: number;
}

const EPSILON = 1e-12;

/**
 * Exact two-sided sign test. Ties are dropped (the usual conservative
 * convention); with zero non-tied pairs the p-value is 1.
 */
export function signTest(
  a: readonly number[],
  b: readonly number[],
): SignTestResult {
  if (a.length !== b.length) {
    throw new Error("signTest: length mismatch between paired samples");
  }
  let wins = 0;
  let ties = 0;
  let losses = 0;
  for (let i = 0; i < a.length; i += 1) {
    const delta = (a[i] as number) - (b[i] as number);
    if (Math.abs(delta) <= EPSILON) {
      ties += 1;
    } else if (delta > 0) {
      wins += 1;
    } else {
      losses += 1;
    }
  }
  const n = wins + losses;
  if (n === 0) {
    return { wins, ties, losses, pValue: 1 };
  }
  // Two-sided exact p: 2 * P(X <= min(wins, losses)) for X ~ Binomial(n, 0.5).
  const tail = Math.min(wins, losses);
  let cumulative = 0;
  for (let k = 0; k <= tail; k += 1) {
    cumulative += binomialProbability(n, k);
  }
  return { wins, ties, losses, pValue: Math.min(1, 2 * cumulative) };
}

function binomialProbability(n: number, k: number): number {
  // Work in log space to avoid overflow for large n.
  const logChoose =
    logGamma(n + 1) - logGamma(k + 1) - logGamma(n - k + 1);
  return Math.exp(logChoose - n * Math.log(2));
}

/** Lanczos log-gamma approximation; accurate enough for p-values. */
function logGamma(z: number): number {
  const coefficients = [
    676.5203681218851, -1259.1392167224028, 771.32342877765313,
    -176.61502916214059, 12.507343278686905, -0.13857109526572012,
    9.9843695780195716e-6, 1.5056327351493116e-7,
  ];
  if (z < 0.5) {
    return Math.log(Math.PI / Math.sin(Math.PI * z)) - logGamma(1 - z);
  }
  const zz = z - 1;
  let x = 0.99999999999980993;
  for (let i = 0; i < coefficients.length; i += 1) {
    x += (coefficients[i] as number) / (zz + i + 1);
  }
  const t = zz + coefficients.length - 0.5;
  return (
    0.5 * Math.log(2 * Math.PI) + (zz + 0.5) * Math.log(t) - t + Math.log(x)
  );
}

export interface BootstrapResult {
  /** Observed mean difference `mean(A - B)`. */
  readonly delta: number;
  readonly lower: number;
  readonly upper: number;
  readonly confidence: number;
  readonly resamples: number;
}

/**
 * Paired bootstrap over per-query differences of `metricOfA - metricOfB`.
 *
 * Both arrays are per-query values in the same query order. The interval is a
 * percentile interval, which is what the protocol calls for.
 */
export function pairedBootstrap(
  a: readonly number[],
  b: readonly number[],
  options: { readonly seed: number; readonly resamples?: number; readonly confidence?: number },
): BootstrapResult {
  if (a.length !== b.length) {
    throw new Error("pairedBootstrap: length mismatch between paired samples");
  }
  const resamples = options.resamples ?? 10_000;
  const confidence = options.confidence ?? 0.95;
  const n = a.length;
  if (n === 0) {
    return {
      delta: Number.NaN,
      lower: Number.NaN,
      upper: Number.NaN,
      confidence,
      resamples,
    };
  }
  const diffs = new Float64Array(n);
  let observed = 0;
  for (let i = 0; i < n; i += 1) {
    const d = (a[i] as number) - (b[i] as number);
    diffs[i] = d;
    observed += d;
  }
  observed /= n;

  const rand = mulberry32(options.seed);
  const means = new Float64Array(resamples);
  for (let r = 0; r < resamples; r += 1) {
    let sum = 0;
    for (let i = 0; i < n; i += 1) {
      const pick = Math.floor(rand() * n);
      sum += diffs[pick] as number;
    }
    means[r] = sum / n;
  }
  const sorted = Array.from(means).sort((x, y) => x - y);
  const alpha = (1 - confidence) / 2;
  const lowerIndex = Math.floor(alpha * resamples);
  const upperIndex = Math.min(resamples - 1, Math.ceil((1 - alpha) * resamples) - 1);
  return {
    delta: observed,
    lower: sorted[lowerIndex] as number,
    upper: sorted[upperIndex] as number,
    confidence,
    resamples,
  };
}
