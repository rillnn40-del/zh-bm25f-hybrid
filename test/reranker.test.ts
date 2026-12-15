import assert from "node:assert/strict";
import test from "node:test";
import {
  formatRerankDocument,
  rerankCandidates,
  rerankWithLocalOverlap,
} from "../src/index.ts";

test("formatRerankDocument places header, deduplicated KWIC, then opening lead within budget", () => {
  const doc = formatRerankDocument({
    title: "青铜灯塔",
    aliases: ["潮汐塔", "港口旧塔"],
    summary: "守望雾港入口的古老灯塔。",
    kwicSnippet: "…顶层藏有一台能够反射星光的棱镜装置…",
    fallbackContent: "青铜灯塔建于三百年前，塔身由暗青色铜板铆接而成，面向外海。",
  });
  assert.ok(doc.includes("青铜灯塔（潮汐塔 / 港口旧塔） — 守望雾港入口的古老灯塔。"));
  assert.ok(doc.includes("棱镜装置"));
  assert.ok(doc.includes("三百年前"));
  assert.ok(Array.from(doc).length <= 650);
});

test("formatRerankDocument falls back to opening body when KWIC is empty (vector-only hit)", () => {
  const doc = formatRerankDocument({
    title: "沉没钟楼",
    kwicSnippet: "",
    fallbackContent: "退潮时才会露出水面的古旧石塔，钟声能传出十里之外。",
  });
  assert.equal(
    doc,
    "沉没钟楼\n退潮时才会露出水面的古旧石塔，钟声能传出十里之外。",
  );
});

test("applies unit-interval cutoff and preserves raw reranker order by default, with opt-in stage1RankBonus", async () => {
  const mockFetch: typeof fetch = async (_input, init) => {
    const parsed = JSON.parse(String(init?.body)) as { top_n: number };
    assert.equal(parsed.top_n, 3);
    return new Response(
      JSON.stringify({
        results: [
          { index: 0, relevance_score: 0.6 }, // with bonus: 0.6 * (1 + 1/1) = 1.20
          { index: 1, relevance_score: 0.72 }, // with bonus: 0.72 * (1 + 1/2) = 1.08
          { index: 2, relevance_score: 0.12 }, // filtered (< max(0.15, 0.72 * 0.28 = 0.2016))
        ],
      }),
      { status: 200, headers: { "Content-Type": "application/json" } },
    );
  };

  const baseArgs = {
    query: "雾港棱镜",
    candidates: [
      { id: "c0", text: "候选零" },
      { id: "c1", text: "候选一" },
      { id: "c2", text: "候选二" },
    ],
    topN: 3,
    endpoint: { baseUrl: "https://rerank.example.test/v1", model: "rerank-v1" },
    fetchImpl: mockFetch,
  };

  // Default: trust reranker's own score ordering among survivors.
  const defaultRes = await rerankCandidates(baseArgs);
  assert.equal(defaultRes.applied, true);
  assert.equal(defaultRes.abstained, false);
  assert.equal(defaultRes.lowConfidence, false);
  assert.equal(defaultRes.filteredOutCount, 1);
  assert.deepEqual(
    defaultRes.items.map((item) => [item.id, item.score]),
    [
      ["c1", 0.72],
      ["c0", 0.6],
    ],
  );

  // Opt-in stage1RankBonus: favor Stage-1 rank among survivors without mutating raw scores.
  const fusedRes = await rerankCandidates({
    ...baseArgs,
    stage1RankBonus: true,
  });
  assert.equal(fusedRes.applied, true);
  assert.equal(fusedRes.filteredOutCount, 1);
  assert.deepEqual(
    fusedRes.items.map((item) => [item.id, item.score]),
    [
      ["c0", 0.6],
      ["c1", 0.72],
    ],
  );
});

test("abstains cleanly when all unit-interval scores fall below the floor", async () => {
  const mockFetch: typeof fetch = async () =>
    new Response(
      JSON.stringify({
        results: [
          { index: 0, relevance_score: 0.08 },
          { index: 1, relevance_score: 0.03 },
        ],
      }),
      { status: 200, headers: { "Content-Type": "application/json" } },
    );

  const res = await rerankCandidates({
    query: "无关查询",
    candidates: [
      { id: "a", text: "文本A" },
      { id: "b", text: "文本B" },
    ],
    topN: 2,
    endpoint: { baseUrl: "https://rerank.example.test/v1", model: "rerank-v1" },
    fetchImpl: mockFetch,
  });

  assert.equal(res.applied, true);
  assert.equal(res.abstained, true);
  assert.equal(res.items.length, 0);
  assert.equal(res.filteredOutCount, 2);
});

test("bypasses probability gating and rank fusion for unbounded logit scores", async () => {
  const mockFetch: typeof fetch = async () =>
    new Response(
      JSON.stringify({
        results: [
          { index: 0, relevance_score: 1.5 },
          { index: 1, relevance_score: 4.2 },
        ],
      }),
      { status: 200, headers: { "Content-Type": "application/json" } },
    );

  const res = await rerankCandidates({
    query: "logit test",
    candidates: [
      { id: "first", text: "one" },
      { id: "second", text: "two" },
    ],
    topN: 2,
    endpoint: { baseUrl: "https://rerank.example.test/v1", model: "logit-rerank" },
    fetchImpl: mockFetch,
  });

  assert.equal(res.applied, true);
  assert.equal(res.abstained, false);
  assert.deepEqual(
    res.items.map((i) => i.id),
    ["second", "first"],
  );
});

test("fails open to Stage-1 ordering on timeout or out-of-range index", async () => {
  const invalidFetch: typeof fetch = async () =>
    new Response(
      JSON.stringify({ results: [{ index: 99, relevance_score: 0.9 }] }),
      { status: 200, headers: { "Content-Type": "application/json" } },
    );

  const invalidRes = await rerankCandidates({
    query: "test",
    candidates: [
      { id: "a", text: "alpha" },
      { id: "b", text: "beta" },
    ],
    topN: 2,
    endpoint: { baseUrl: "https://rerank.example.test/v1", model: "m" },
    fetchImpl: invalidFetch,
  });
  assert.equal(invalidRes.applied, false);
  assert.equal(invalidRes.degradedReason, "invalid_response");
  assert.deepEqual(
    invalidRes.items.map((i) => i.id),
    ["a", "b"],
  );

  const slowFetch: typeof fetch = async (_input, init) =>
    new Promise((_resolve, reject) => {
      init?.signal?.addEventListener("abort", () => reject(new Error("aborted")), {
        once: true,
      });
    });

  const timeoutRes = await rerankCandidates({
    query: "test",
    candidates: [
      { id: "a", text: "alpha" },
      { id: "b", text: "beta" },
    ],
    topN: 2,
    timeoutMs: 25,
    endpoint: { baseUrl: "https://rerank.example.test/v1", model: "m" },
    fetchImpl: slowFetch,
  });
  assert.equal(timeoutRes.applied, false);
  assert.equal(timeoutRes.degradedReason, "timeout");
});

test("rerankWithLocalOverlap provides deterministic offline ranking", () => {
  const res = rerankWithLocalOverlap(
    "星图 棱镜",
    [
      { id: "x", text: "普通港口的商船记录" },
      { id: "y", text: "顶层棱镜可以投射星图" },
    ],
    2,
  );
  assert.equal(res.applied, true);
  assert.equal(res.items[0]?.id, "y");
});

function scoredRequest(
  scores: number[],
  priors: (number | undefined)[],
  fusion: "raw" | "joint" = "joint",
) {
  return {
    query: "north harbor",
    candidates: priors.map((stage1Score, i) => ({
      id: String(i), text: `document ${i}`, stage1Score,
    })),
    topN: priors.length,
    fusion,
    endpoint: { baseUrl: "https://rerank.example.test/v1", model: "test" },
    fetchImpl: async () => Response.json({
      results: scores.map((relevance_score, index) => ({ index, relevance_score })),
    }),
  };
}

test("joint order respects the absolute floor and raw mode ignores stage1Score by default", async () => {
  const args = scoredRequest([0.6, 0.85, 0.03, 0.01], [1, 0.8, 0.7, 0]);
  const res = await rerankCandidates(args);
  assert.deepEqual(res.items.map((item) => [item.id, item.score]), [
    ["0", 0.6], ["1", 0.85],
  ]);
  assert.equal(res.filteredOutCount, 2);
  assert.equal(res.lowConfidence, false);
  const defaultRaw = await rerankCandidates(
    scoredRequest([0.6, 0.85, 0.03, 0.01], [1, 0.8, 0.7, 0], "raw"),
  );
  assert.deepEqual(defaultRaw.items.map((item) => item.id), ["1", "0"]);
  const omittedFusion = await rerankCandidates({ ...args, fusion: undefined });
  assert.deepEqual(omittedFusion.items.map((item) => item.id), ["1", "0"]);
});

test("a high prior cannot rescue a sub-floor tail or hide the first passing result", async () => {
  for (const fusion of ["joint", "raw"] as const) {
    const result = await rerankCandidates({
      ...scoredRequest([0.19, 0.2, 0.18, 0.4], [1, 0.9, 0.85, 0.1], fusion),
      minRelevanceScore: 0.2,
      relativeMinRatio: 0,
    });
    assert.equal(result.abstained, false);
    assert.equal(result.filteredOutCount, 2);
    assert.deepEqual(result.items.map((h) => h.id), fusion === "joint" ? ["1", "3"] : ["3", "1"]);
    assert.equal(result.lowConfidence, fusion === "joint");
  }
});

test("rejects weak evidence only when every candidate falls below floor and supports retrieval without abstention", async () => {
  const args = scoredRequest([0.05, 0.03], [1, 0.8]);
  const res = await rerankCandidates(args);
  assert.equal(res.abstained, true);
  assert.equal(res.filteredOutCount, 2);
  const retrieval = await rerankCandidates({ ...args, minRelevanceScore: 0 });
  assert.equal(retrieval.lowConfidence, true);
  assert.equal(retrieval.items.length, 2);
});

test("falls back to raw order for incomplete or invalid priors and unbounded logits", async () => {
  for (const bad of [undefined, NaN, Infinity, -0.1, 2]) {
    const res = await rerankCandidates(scoredRequest([0.6, 0.7], [1, bad]));
    assert.deepEqual(res.items.map((item) => item.id), ["1", "0"]);
  }
  const logits = await rerankCandidates(scoredRequest([-1, 0.1], [1, 0]));
  assert.deepEqual(logits.items.map((item) => item.score), [0.1, -1]);
});

test("joint filtering anchors on the first passing candidate instead of letting a low-r prior abstain", async () => {
  const rescued = await rerankCandidates(scoredRequest([0.01, 0.6], [1, 0.1]));
  assert.equal(rescued.abstained, false);
  assert.deepEqual(rescued.items.map((h) => [h.id, h.score]), [["1", 0.6]]);
  assert.equal(rescued.filteredOutCount, 1);

  const below = await rerankCandidates({
    ...scoredRequest([0.3, 0.25, 0.24], [0.85, 0.375, 0.375]),
    relativeMinRatio: 0.5,
  });
  assert.deepEqual(below.items.map((h) => h.id), ["0", "1"]);
  assert.equal(below.filteredOutCount, 1);
  assert.equal(below.lowConfidence, true);
});

test("joint ranking never sends priors upstream or revives missing scores", async () => {
  const request = scoredRequest([0.4, 0.6], [0.8, 0.1]);
  let body: unknown;
  const res = await rerankCandidates({
    ...request,
    fetchImpl: async (_, init) => {
      body = JSON.parse(String(init?.body));
      return Response.json({ results: [{ index: 1, relevance_score: 0.6 }] });
    },
  });
  assert.deepEqual(body, {
    query: request.query, documents: ["document 0", "document 1"],
    model: "test", top_n: 2, return_documents: false,
  });
  assert.deepEqual(res.items, [{ id: "1", index: 1, score: 0.6 }]);
});
