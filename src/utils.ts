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

export function cosineSimilarity(a: Float32Array, b: Float32Array): number {
  if (a.length === 0 || a.length !== b.length) {
    return 0;
  }
  let dot = 0;
  let normA = 0;
  let normB = 0;
  for (let i = 0; i < a.length; i += 1) {
    const va = a[i] ?? 0;
    const vb = b[i] ?? 0;
    dot += va * vb;
    normA += va * va;
    normB += vb * vb;
  }
  if (normA <= 1e-12 || normB <= 1e-12) {
    return 0;
  }
  const similarity = dot / Math.sqrt(normA * normB);
  if (!Number.isFinite(similarity)) {
    return 0;
  }
  return Math.max(-1, Math.min(1, similarity));
}
