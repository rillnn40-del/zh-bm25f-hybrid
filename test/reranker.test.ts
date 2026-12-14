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
