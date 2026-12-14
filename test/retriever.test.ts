import assert from "node:assert/strict";
import test from "node:test";
import {
  buildHybridIndex,
  scorePlainDocumentsBm25,
  searchDocuments,
  searchHybridIndex,
  type SearchDocument,
} from "../src/index.ts";

function makeNormalizedVector(dim: number, weights: Record<number, number>): Float32Array {
  const vec = new Float32Array(dim);
  let normSq = 0;
  for (const [idxStr, val] of Object.entries(weights)) {
    const idx = Number(idxStr);
    vec[idx] = val;
    normSq += val * val;
  }
  const norm = Math.sqrt(normSq);
  if (norm > 0) {
    for (let i = 0; i < dim; i += 1) {
      vec[i] = vec[i]! / norm;
    }
  }
  return vec;
}

const sampleCorpus: SearchDocument[] = [
  {
    id: "doc-observatory",
    title: "星穹观象台",
    aliases: ["观象台", "北丘天文站", "/^ignore-regex$/"],
    summary: "建在北丘崖顶的黄铜圆顶建筑，用于校准潮汐历。",
    content: "星穹观象台每隔七夜开启一次穹顶，记录南方航线的星位与潮汐周期。",
  },
  {
    id: "doc-lighthouse",
    title: "青铜灯塔",
    aliases: ["潮汐塔", "港口旧塔"],
    summary: "守望雾港入口的古老灯塔。",
    content: "青铜灯塔在浓雾夜里点燃琥珀油灯，为远航商船指引北港航道。",
  },
  {
    id: "doc-archivist",
    title: "林栖",
    aliases: ["林馆长"],
    summary: "负责整理旧航海志的档案员。",
    content: "林栖常年待在地下书库，戴着圆框眼镜，擅长辨认泛黄的潮汐图谱。",
  },
  {
    id: "doc-en-citadel",
    title: "Ironspire Citadel",
    aliases: ["North Bastion"],
    summary: "Fortress overlooking the frozen strait.",
    content: "Ironspire Citadel guards the northern sea passage with basalt ramparts.",
  },
];

test("ranks title and alias matches ahead of body-only mentions and ignores slash regex aliases", () => {
  const index = buildHybridIndex(sampleCorpus);
  const res = searchHybridIndex(index, { queryText: "观象台 潮汐" });
  assert.ok(res.hits.length >= 1);
  assert.equal(res.hits[0]?.id, "doc-observatory");
  assert.equal(res.hits[0]?.lexicalStrong, true);

  const regexProbe = searchHybridIndex(index, { queryText: "ignore-regex" });
  assert.equal(regexProbe.hits.length, 0);
});

test("reuses compiled index across queries and respects excludeIds", () => {
  const index = buildHybridIndex(sampleCorpus);
  const first = searchHybridIndex(index, { queryText: "潮汐" });
  const second = searchHybridIndex(index, {
    queryText: "潮汐",
    excludeIds: new Set(["doc-observatory"]),
  });
  assert.ok(first.hits.some((h) => h.id === "doc-observatory"));
  assert.ok(!second.hits.some((h) => h.id === "doc-observatory"));
});

test("handles median/MAD vector tail gating on N >= 15 corpora", () => {
  const dim = 24;
  const docs: SearchDocument[] = [];
  // 18 background docs sharing a baseline cluster around dimension 0
  for (let i = 0; i < 18; i += 1) {
    docs.push({
      id: `bg-${String(i).padStart(2, "0")}`,
      title: `日常记录${i}`,
      content: `这是第${i}条关于港口补给和气候观测的常规档案。`,
      embedding: makeNormalizedVector(dim, { 0: 0.92, [(i % 10) + 1]: 0.39 }),
      embeddingModel: "demo-embed",
    });
  }
  // 1 semantic-only target aligned with dimension 20
  docs.push({
    id: "semantic-target",
    title: "沉没钟楼",
    content: "退潮时才会露出水面的古旧石塔，钟声能传出十里之外。",
    embedding: makeNormalizedVector(dim, { 0: 0.45, 20: 0.89 }),
    embeddingModel: "demo-embed",
  });

  const index = buildHybridIndex(docs);
  const queryVec = makeNormalizedVector(dim, { 0: 0.48, 20: 0.87 });

  const hitRes = searchHybridIndex(index, {
    queryText: "水下古建筑传来的铃响",
    queryEmbedding: { model: "demo-embed", vector: queryVec },
    strategy: "rsf",
  });
  assert.equal(hitRes.hits[0]?.id, "semantic-target");
  assert.equal(hitRes.hits[0]?.lexicalStrong, false);
  assert.ok((hitRes.hits[0]?.cosine ?? 0) > 0.95);

  // An orthogonal unrelated query vector near the background cluster should not admit noise
  const noiseQuery = makeNormalizedVector(dim, { 0: 0.65, 22: 0.76 });
  const noiseRes = searchHybridIndex(index, {
    queryText: "完全无关的太空飞船引擎",
    queryEmbedding: { model: "demo-embed", vector: noiseQuery },
    minVectorOnlyCosine: 0.38,
    minVectorOnlyZScore: 2.5,
  });
  assert.equal(noiseRes.hits.length, 0);
});

test("supports rsf, rrf, and dbsf fusion strategies deterministically", () => {
  const index = buildHybridIndex(sampleCorpus);
  for (const strategy of ["rsf", "rrf", "dbsf"] as const) {
    const res = searchHybridIndex(index, {
      queryText: "Ironspire fortress",
      strategy,
    });
    assert.equal(res.hits[0]?.id, "doc-en-citadel");
  }
});

test("intersects mustInclude across qualified docs and falls back cleanly when unmatched", () => {
  const matched = searchDocuments(sampleCorpus, {
    queryText: "潮汐",
    mustInclude: ["地下书库"],
  });
  assert.equal(matched.mustIncludeStatus, "matched");
  assert.deepEqual(
    matched.hits.map((h) => h.id),
    ["doc-archivist"],
  );

  const relaxed = searchDocuments(sampleCorpus, {
    queryText: "潮汐",
    mustInclude: ["绝不存在的暗号"],
  });
  assert.equal(relaxed.mustIncludeStatus, "relaxed");
  assert.ok(relaxed.hits.length >= 1);
});

test("scorePlainDocumentsBm25 ranks primary matches above context-only matches", () => {
  const hits = scorePlainDocumentsBm25({
    docs: [
      { id: "m1", text: "林栖在地下书库找到了一枚琥珀印章。" },
      { id: "m2", text: "港口昨晚降下大雾，商船推迟出港。" },
    ],
    queryText: "琥珀印章",
    contextQueryText: "商船大雾",
  });
  assert.equal(hits.length, 2);
  assert.equal(hits[0]?.id, "m1");
  assert.equal(hits[0]?.matchedPrimary, true);
  assert.equal(hits[1]?.id, "m2");
  assert.equal(hits[1]?.matchedPrimary, false);
});

test("indexes glossary entries with empty/omitted content while skipping all-empty documents", () => {
  const index = buildHybridIndex([
    {
      id: "glossary-1",
      title: "星穹观象台",
      aliases: ["观象台"],
      content: "",
    },
    {
      id: "glossary-2",
      aliases: ["旧港口钟楼"],
    },
    {
      id: "empty-doc",
      title: "   ",
      aliases: ["", "/^regex-only$/"],
      summary: "   ",
      content: "   ",
    },
  ]);

  assert.equal(index.docCount, 2);
  // HybridIndex must remain an opaque handle without leaking internal tables.
  assert.deepEqual(Object.keys(index).sort(), ["docCount", "includeZhSubgrams"]);

  const hitByAlias = searchHybridIndex(index, { queryText: "观象台" });
  assert.equal(hitByAlias.hits[0]?.id, "glossary-1");
  assert.equal(hitByAlias.hits[0]?.kwicSnippet, "");

  const hitByOnlyAlias = searchHybridIndex(index, { queryText: "旧港口钟楼" });
  assert.equal(hitByOnlyAlias.hits[0]?.id, "glossary-2");
});
