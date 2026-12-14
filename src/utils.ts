export function normalizeText(text: string): string {
  return text.normalize("NFKC").toLowerCase();
}

export function compareCodePoints(a: string, b: string): number {
  return a < b ? -1 : a > b ? 1 : 0;
}

export function codePointLength(text: string): number {
  return Array.from(text).length;
}

export function truncateCodePoints(text: string, maxChars: number): string {
  const trimmed = text.trim();
  if (maxChars <= 0 || trimmed.length === 0) {
    return "";
  }
  const chars = Array.from(trimmed);
  if (chars.length <= maxChars) {
    return trimmed;
  }
  if (maxChars === 1) {
    return "…";
  }
  return `${chars.slice(0, maxChars - 1).join("").trimEnd()}…`;
}

export function toFloat32Array(
  vec: Float32Array | readonly number[],
): Float32Array {
  return vec instanceof Float32Array ? vec : Float32Array.from(vec);
}

function normalizedDot(dot: number, normA: number, normB: number): number {
  if (normA <= 1e-12 || normB <= 1e-12) {
    return 0;
  }
  const similarity = dot / Math.sqrt(normA * normB);
  if (!Number.isFinite(similarity)) {
    return 0;
  }
  return Math.max(-1, Math.min(1, similarity));
}

export function cosineSimilarity(a: Float32Array, b: Float32Array): number {
  const n = a.length;
  if (n === 0 || n !== b.length) {
    return 0;
  }
  let dot = 0;
  let normA = 0;
  let normB = 0;
  for (let i = 0; i < n; i += 1) {
    const va = a[i]!;
    const vb = b[i]!;
    dot += va * vb;
    normA += va * va;
    normB += vb * vb;
  }
  return normalizedDot(dot, normA, normB);
}

/** Inputs are dimension-checked by resolveDocVector. No norms survive this query. */
export function scoreDocumentVectors(
  query: Float32Array,
  docs: readonly Float32Array[],
): number[] {
  const values = Array.from(query);
  const n = values.length;
  let norm = 0;
  for (const x of values) {
    norm += x * x;
  }
  const scores: number[] = [];
  let j = 0;
  // Four independent reductions share each query load without reordering any
  // dot product. Reading the document norms here also handles mutable vectorMap entries.
  for (; j + 3 < docs.length; j += 4) {
    const a = docs[j]!, b = docs[j + 1]!, c = docs[j + 2]!, d = docs[j + 3]!;
    let dotA = 0, dotB = 0, dotC = 0, dotD = 0;
    let normA = 0, normB = 0, normC = 0, normD = 0;
    for (let i = 0; i < n; i += 1) {
      const q = values[i]!;
      const x = a[i]!, y = b[i]!, z = c[i]!, w = d[i]!;
      dotA += q * x;
      dotB += q * y;
      dotC += q * z;
      dotD += q * w;
      normA += x * x;
      normB += y * y;
      normC += z * z;
      normD += w * w;
    }
    scores.push(
      normalizedDot(dotA, norm, normA),
      normalizedDot(dotB, norm, normB),
      normalizedDot(dotC, norm, normC),
      normalizedDot(dotD, norm, normD),
    );
  }
  for (; j < docs.length; j += 1) {
    scores.push(cosineSimilarity(query, docs[j]!));
  }
  return scores;
}
