/**
 * Deterministic randomness and small deterministic helpers.
 *
 * Every sampling decision in `bench/` goes through `mulberry32`, so a fixed
 * seed reproduces a byte-identical dataset on any machine.
 */

/** 32-bit PRNG. Same algorithm in every JS engine → byte-identical draws. */
export function mulberry32(seed: number): () => number {
  let state = seed >>> 0;
  return (): number => {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = state;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** Fisher–Yates over a copy; never mutates the input. */
export function shuffled<T>(items: readonly T[], seed: number): T[] {
  const out = items.slice();
  const rand = mulberry32(seed);
  for (let i = out.length - 1; i > 0; i -= 1) {
    const j = Math.floor(rand() * (i + 1));
    const tmp = out[i] as T;
    out[i] = out[j] as T;
    out[j] = tmp;
  }
  return out;
}

/**
 * Take `count` items scattered uniformly across the list, so a sample is not
 * biased toward either end of a source file. Deterministic given `seed`.
 */
export function sampleSpread<T>(
  items: readonly T[],
  count: number,
  seed: number,
): T[] {
  if (count >= items.length) {
    return items.slice();
  }
  const order = shuffled(
    Array.from({ length: items.length }, (_, i) => i),
    seed,
  );
  const chosen = order
    .slice(0, count)
    .sort((a, b) => a - b)
    .map((i) => items[i] as T);
  return chosen;
}
