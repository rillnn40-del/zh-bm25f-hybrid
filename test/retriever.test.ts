import assert from "node:assert/strict";
import test from "node:test";
import {
  buildHybridIndex,
  cosineSimilarity,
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

test("allows a shared alias to stand alone even when its IDF is very small", () => {
  const docs = Array.from({ length: 15 }, (_, i) => ({
    id: String(i),
    title: `station ${i}`,
    aliases: ["灯塔"],
  }));
  const index = buildHybridIndex(docs);
  const result = searchHybridIndex(index, { queryText: "灯塔" });
  assert.equal(result.bm25HitCount, docs.length);
  assert.equal(searchHybridIndex(index, { queryText: "灯塔 孤星" }).bm25HitCount, 0);
});

test("unseen words use smoothed df=0 without adding phantom score terms", () => {
  const docs = Array.from({ length: 15 }, (_, i) => ({
    id: String(i),
    text: i < 4 ? "harbor" : "inland",
  }));
  // For two units, 2 log(16/4.5) exceeds log(16/1.5) but not log(16/0.5).
  const queryText = "harbor unknown";
  assert.deepEqual(scorePlainDocumentsBm25({ docs, queryText }), []);
  const index = buildHybridIndex(docs.map(({ id, text }) => ({ id, content: text })));
  const result = searchHybridIndex(index, { queryText });
  assert.equal(result.bm25HitCount, 0);
  assert.equal(result.queryTermIdfs.has("w:unknown"), false);
  assert.equal(searchHybridIndex(index, { queryText: "harbor" }).bm25HitCount, 4);
  const unique = docs.map((doc, i) => i === 4 ? { ...doc, text: "unknown" } : doc);
  assert.equal(scorePlainDocumentsBm25({ docs: unique, queryText }).length, 5);
});

test("a rare orphan seam survives unseen modifiers without admitting glue or dictionary bridges", () => {
  const index = buildHybridIndex([
    ...Array.from({ length: 30 }, (_, i) => ({
      id: `bg_${i}`,
      title: `常驻角色${i}`,
      content: `这是第${i}位港务人员，留着普通短发，身穿制服，他的尾巴或者腰带垂在身后，平日负责港口巡逻。`,
    })),
    {
      id: "dragon",
      title: "白曜",
      content: "性别：男，身高188cm，留着黑色与白色相间长发，生有一条修长的白色龙尾。",
    },
    {
      id: "glue",
      title: "杂役档案",
      content: "他在旧仓库的尾端放置了木箱与绳索，未配备任何饰品。",
    },
    {
      id: "law",
      title: "帝国法学典籍",
      content: "本书系统论述近代法学原则与条约解释，与任何奇幻法术或校舍无关。",
    },
  ]);
  const search = (queryText: string) =>
    searchHybridIndex(index, { queryText, queryEmbedding: null, limit: 40 });
  assert.ok(search("龙尾巴").hits.some((hit) => hit.id === "dragon"));
  const multi = search("黑白 头发 龙尾巴 男性 高挑");
  assert.deepEqual(multi.hits.map((hit) => hit.id), ["dragon"]);
  assert.equal(multi.queryTermIdfs.get("b:龙尾"), 0.85 * Math.log(34 / 1.5));
  assert.ok(!search("魔法学院").hits.some((hit) => hit.id === "law"));
  const glue = search("的尾巴");
  assert.equal(glue.bm25HitCount, 30);
  assert.ok(!glue.hits.some((hit) => hit.id === "glue"));
  assert.ok(glue.queryTermIdfs.has("b:的尾"));
});

test("a seam in half the corpus cannot independently qualify a plain document", () => {
  const docs = Array.from({ length: 16 }, (_, i) => ({
    id: String(i),
    text: i === 0 ? "他的尾端" : i < 8 ? "他的尾巴" : "尾巴",
  }));
  const hits = scorePlainDocumentsBm25({ docs, queryText: "的尾巴" });
  assert.equal(hits.length, 15);
  assert.ok(!hits.some((hit) => hit.id === "0"));
});

test("counts each document once across fields and saturates repeated terms after weighting", () => {
  const index = buildHybridIndex([
    { id: "one", title: "echo", aliases: ["echo echo"], summary: "echo", content: "echo echo" },
    { id: "skip", content: "" },
    { id: "two", title: "land", aliases: ["cold wind"], summary: "wind", content: "echo wind" },
    { id: "three", title: "sea", aliases: ["cold tide"], summary: "tide", content: "sea tide" },
  ]);
  const result = searchHybridIndex(index, { queryText: "echo" });
  const idf = Math.log(1 + 1.5 / 2.5);
  assert.equal(result.queryTermIdfs.get("w:echo"), idf);
  // All field lengths equal their respective averages. Weighted TF is 10 or 1.
  assert.deepEqual(result.hits.map((hit) => hit.id), ["one", "two"]);
  assert.equal(result.hits[0]?.bm25Score, idf * ((10 * 2.2) / 11.2));
  assert.equal(result.hits[1]?.bm25Score, idf);
});

test("preserves metadata priority, alias boundaries and the optional bigram channel", () => {
  const docs = [
    { id: "a", title: "dock", aliases: ["south", "bay"], content: "harbor" },
    { id: "z", title: "port", aliases: ["ＮＯＲＴＨ", "Harbor", "ＨＡＲＢＯＲ"], content: "dock" },
    { id: "other", title: "天文台", aliases: ["east", "sea"], content: "tide" },
  ];
  for (const includeZhSubgrams of [true, false]) {
    const index = buildHybridIndex(docs, { includeZhSubgrams });
    const res = searchHybridIndex(index, { queryText: "north harbor" });
    assert.equal(res.queryTermIdfs.has("p:north harbor"), false);
    const strict = searchHybridIndex(index, { queryText: "harbor", mustInclude: ["north"] });
    assert.equal(strict.mustIncludeStatus, "matched");
    assert.deepEqual(strict.hits.map((hit) => hit.id), ["z"]);
    assert.equal(searchHybridIndex(index, { queryText: "harbor" }).hits[0]?.id, "z");
    const han = searchHybridIndex(index, { queryText: "天文台" });
    assert.equal(han.hits[0]?.matchedSubgram, includeZhSubgrams);
    assert.equal(han.hits[0]?.matchedWord, true);
  }
});

test("uses whole Unicode code points for OOV bigrams and never crosses a Han run", () => {
  const docs = [
    { id: "name", aliases: ["𠀀𠀁𠀂"] },
    { id: "gap", aliases: ["𠀀", "𠀁𠀂"] },
    { id: "punctuation", title: "𠀀、𠀁𠀂" },
  ];
  const hits = searchDocuments(docs, { queryText: "𠀀𠀁" }).hits;
  assert.deepEqual(hits.map((hit) => hit.id), ["name"]);
  assert.equal(hits[0]?.matchedSubgram, true);
  assert.equal(hits[0]?.kwicSnippet, "");
});

test("keeps weight-only coverage for a small glossary with a shared name", () => {
  const docs = Array.from({ length: 8 }, (_, i) => ({
    id: String(i),
    title: "灯塔",
  }));
  const result = searchDocuments(docs, { queryText: "灯塔 孤星" });
  assert.equal(result.bm25HitCount, docs.length);
});

test("matches scalar cosine exactly across partial batches and mutable external vectors", () => {
  const vectors = [
    [0, 0, 0], [1, 2, 3], [3, 2, 1], [0, -2, 1], [NaN, 1, 0],
    [0, 0, 1e-9], [4, 1, 7], [1, 1, 1], [-1, -1, -1],
  ].map((v) => Float32Array.from(v));
  const index = buildHybridIndex(vectors.map((embedding, i) => ({
    id: String(i), title: "harbor", embedding, embeddingModel: "test",
  })));
  const vector = Float32Array.of(0.25, -0.75, 1);
  const override = Float32Array.of(0, 0, 1);
  const vectorMap = new Map([["1", override], ["2", Float32Array.of(1)]]);
  for (const model of ["test", "other", "test"]) {
    const result = searchHybridIndex(index, {
      queryText: "harbor",
      queryEmbedding: { model: "test", vector },
      vectorMap,
      vectorMapModel: model,
    });
    assert.equal(result.hits.length, vectors.length);
    for (const hit of result.hits) {
      const expected = model === "test" && hit.id === "1" ? override : vectors[+hit.id]!;
      assert.equal(hit.cosine, cosineSimilarity(vector, expected));
    }
    override.set([2, 0, 2]);
  }
});

test("skips missing, excluded and mismatched vectors without shifting document ids", () => {
  const index = buildHybridIndex([
    { id: "excluded", title: "east", embedding: [1, 0] },
    { id: "wrong-model", title: "west", embedding: [1, 0], embeddingModel: "old" },
    { id: "wrong-dim", title: "north", embedding: [1] },
    { id: "empty", title: "empty" },
    { id: "match", title: "south", embedding: [1, 1] },
  ]);
  const options = {
    queryText: "unknown", excludeIds: new Set(["excluded"]), lexicalMode: "rerank_only",
    queryEmbedding: { model: "new", vector: [1, 0] },
  } as const;
  const result = searchHybridIndex(index, options);
  assert.deepEqual(result.hits.map((hit) => hit.id), ["match"]);
  assert.equal(result.topCosine, 1 / Math.sqrt(2));
  assert.deepEqual(searchHybridIndex(index, {
    ...options, queryEmbedding: { vector: [0, 0] },
  }).hits, []);
});

test("reserves lexical slots for strong matches independently of vector admission", () => {
  const index = buildHybridIndex([
    { id: "semantic", title: "foreign", embedding: [1, 0] },
    { id: "weak", title: "的 的 的 的 的 的", embedding: [0.8, 0.6] },
    { id: "strong", title: "港口", embedding: [0, 1] },
  ]);
  const result = searchHybridIndex(index, {
    queryText: "港口的", queryEmbedding: { vector: [1, 0] },
    candidatePoolSize: 1, limit: 1, convexVectorAlpha: 0,
  });
  assert.equal(result.bm25HitCount, 1);
  assert.equal(result.hits[0]?.id, "strong");
});

test("adaptive fusion protects a complete normalized alias, while explicit alpha stays linear", () => {
  const index = buildHybridIndex([
    { id: "alias", title: "城楼", aliases: ["east", "Ｎｏｒｔｈ"], embedding: [0, 1] },
    { id: "body", title: "gate", content: "north ".repeat(16), embedding: [1, 0] },
  ]);
  const opts = { queryText: "North", queryEmbedding: { vector: [1, 0] } };
  const hits = searchHybridIndex(index, opts).hits;
  assert.equal(hits[0]?.id, "alias");
  assert.ok(hits[0]!.score > hits[1]!.score);
  assert.ok(hits.every((h) => h.score >= 0 && h.score <= 1));
  assert.equal(searchHybridIndex(index, { ...opts, convexVectorAlpha: 1 }).hits[0]?.id, "body");
  assert.equal(searchHybridIndex(index, { ...opts, excludeIds: new Set(["alias"]) }).hits[0]?.id, "body");
});

test("an isolated semantic leader beats a body mention without defeating explicit vector floors", () => {
  const index = buildHybridIndex([
    { id: "mention", content: "harbor harbor", embedding: [0, 1] },
    { id: "semantic", content: "dock", embedding: [1, 0] },
  ]);
  const opts = { queryText: "harbor", queryEmbedding: { vector: [1, 0] } };
  assert.equal(searchHybridIndex(index, opts).hits[0]?.id, "semantic");
  const fixed = searchHybridIndex(index, { ...opts, convexVectorAlpha: 0.2 });
  assert.deepEqual(fixed.hits.map((h) => h.score), [0.8, 0.2]);
  const lexical = searchHybridIndex(index, { ...opts, minVectorOnlyCosine: 1.1 });
  assert.deepEqual(lexical.hits.map((h) => h.id), ["mention"]);
  assert.equal(lexical.hits[0]?.score, 1);
});

test("a missing semantic signal leaves lexical order intact, including an exact name", () => {
  const idx = buildHybridIndex([
    { id: "a", content: "north ".repeat(20), embedding: [0, 0] },
    { id: "b", title: "north", embedding: [0, 0] },
  ]);
  const opts = { queryText: "north" };
  const ranking = (queryEmbedding?: { vector: number[] }) =>
    searchHybridIndex(idx, { ...opts, queryEmbedding }).hits.map((h) => [h.id, h.score]);
  assert.deepEqual(ranking({ vector: [1, 0] }), ranking());
});

test("exact names exclude fallback ids and fragments of multiline aliases", () => {
  const docs = [
    { id: "north", aliases: ["/ignored"], content: "elsewhere", embedding: [0, 1] },
    { id: "fragment", aliases: ["south", "north\nharbor"], embedding: [0, 1] },
    { id: "target", content: "destination", embedding: [1, 0] },
  ];
  assert.equal(searchDocuments(docs, {
    queryText: "north", queryEmbedding: { vector: [1, 0] },
  }).hits[0]?.id, "target");
});

test("vector cutoff retains boundary ties and mustInclude can recover a document outside the pool", () => {
  const docs = Array.from({ length: 25 }, (_, i) => ({
    id: String(25 - i).padStart(2, "0"),
    title: i === 0 ? "needle" : "other",
    embedding: i === 0 ? [1, 1] : [1, 0],
  }));
  const index = buildHybridIndex(docs);
  const opts = {
    queryText: "missing", queryEmbedding: { vector: [1, 0] },
    limit: 2, candidatePoolSize: 2, minVectorOnlyZScore: null,
  };
  const result = searchHybridIndex(index, opts);
  assert.equal(result.vectorHitCount, docs.length);
  assert.deepEqual(result.hits.map((h) => h.id), ["01", "02"]);
  const strict = searchHybridIndex(index, { ...opts, mustInclude: ["needle"] });
  assert.equal(strict.mustIncludeStatus, "matched");
  assert.deepEqual(strict.hits.map((h) => h.id), ["25"]);
});

test("the lower adaptive floor requires a measurable background and respects caller overrides", () => {
  const docs = Array.from({ length: 21 }, (_, i) => {
    const sim = i === 20 ? 0.32 : i / 200;
    return { id: String(i), title: "background", embedding: [sim, Math.sqrt(1 - sim * sim)] };
  });
  const index = buildHybridIndex(docs);
  const opts = { queryText: "unrelated", queryEmbedding: { vector: [1, 0] } };
  assert.deepEqual(searchHybridIndex(index, opts).hits.map((h) => h.id), ["20"]);
  for (const fixed of [
    { minVectorOnlyCosine: 0.38 },
    { minVectorOnlyZScore: null },
    { convexVectorAlpha: 0.2 },
    { lexicalMode: "rerank_only" as const },
    { strategy: "rrf" as const },
    { strategy: "dbsf" as const },
  ]) {
    assert.deepEqual(searchHybridIndex(index, { ...opts, ...fixed }).hits, []);
  }
  assert.deepEqual(searchDocuments(docs.slice(-4), opts).hits, []);
  const flat = docs.map((doc) => ({ ...doc, embedding: [1, 3] }));
  assert.deepEqual(searchDocuments(flat, opts).hits, []);
});

test("a narrow semantic spread lets a decisive lexical result outrank a weak vector leader", () => {
  const index = buildHybridIndex([
    { id: "lex", title: "dock", content: "harbor", embedding: [0, 1] },
    { id: "sem", title: "ship", embedding: [0.25, Math.sqrt(1 - 0.25 ** 2)] },
  ]);
  const opts = {
    queryText: "harbor", queryEmbedding: { vector: [1, 0] }, minVectorOnlyCosine: 0.2,
  };
  const result = searchHybridIndex(index, opts);
  assert.deepEqual(result.hits.map((hit) => hit.id), ["lex", "sem"]);
  assert.ok(Math.abs(result.hits[0]!.score - 0.38 ** 2 / (0.25 ** 2 + 0.38 ** 2)) < 1e-6);
});

test("a narrow cosine tail cannot displace nearly tied lexical leaders", () => {
  const vector = (cos: number) => [cos, Math.sqrt(1 - cos ** 2)];
  const docs = [
    { id: "first", content: "amber cedar harbor mist", embedding: vector(0.51) },
    { id: "second", content: "amber cedar harbor mist extra", embedding: vector(0.50) },
    ...Array.from({ length: 32 }, (_, i) => ({
      id: "generic-" + i, content: "harbor mist", embedding: vector(0.54 - i / 2000),
    })),
    ...Array.from({ length: 100 }, (_, i) => ({
      id: "background-" + i, content: "forest mountain river meadow", embedding: vector(0.47 + (i % 10) / 500),
    })),
  ];
  const index = buildHybridIndex(docs);
  for (const queryText of ["amber cedar harbor mist", "amber harbor"]) {
    const lexical = searchHybridIndex(index, { queryText }).hits;
    assert.ok(lexical[1]!.bm25Score / lexical[0]!.bm25Score > 0.9);
    const result = searchHybridIndex(index, { queryText, queryEmbedding: { vector: [1, 0] } });
    assert.deepEqual(result.hits.slice(0, 2).map((h) => h.id), ["first", "second"]);
    assert.ok(result.hits.every((h) => h.score >= 0 && h.score <= 1));
  }
});

test("the influence of a vanishing cosine span tends to zero even on a lexical tie", () => {
  const scoreGap = (delta: number) => {
    const docs = Array.from({ length: 21 }, (_, i) => {
      const cos = 0.5 + (i === 0 ? delta : 0);
      return { id: String(i), content: "same", embedding: [cos, Math.sqrt(1 - cos ** 2)] };
    });
    const { hits } = searchDocuments(docs, {
      queryText: "same", queryEmbedding: { vector: [1, 0] },
    });
    return hits[0]!.score - hits[1]!.score;
  };
  assert.ok(scoreGap(0.001) < 0.001);
  assert.ok(scoreGap(0.1) > scoreGap(0.001));
});

test("tied Chinese hits survive a narrow tail of generic matches for long and short queries", () => {
  const vector = (cos: number) => [cos, Math.sqrt(1 - cos * cos)];
  const index = buildHybridIndex([
    { id: "a", content: "松树 银杏 湖畔 山谷", embedding: vector(0.513) },
    { id: "b", content: "松树 银杏 湖畔 山谷", embedding: vector(0.505) },
    ...Array.from({ length: 32 }, (_, i) => ({
      id: `generic-${i}`,
      content: "湖畔 山谷",
      embedding: vector(0.5442 - i * 0.0002),
    })),
    ...Array.from({ length: 860 }, (_, i) => ({
      id: `background-${i}`,
      content: "茶馆 花园 街道 广场",
      embedding: vector(0.4815 + (i % 3 - 1) * 0.004),
    })),
  ]);
  for (const queryText of ["松树 银杏 湖畔 山谷", "松树 湖畔"]) {
    const { hits } = searchHybridIndex(index, {
      queryText, queryEmbedding: { vector: [1, 0] }, limit: 40,
    });
    assert.deepEqual(hits.slice(0, 2).map((h) => h.id), ["a", "b"]);
    assert.equal(hits[0]!.bm25Score, hits[1]!.bm25Score);
    const span = 0.5442 - 0.4815;
    const alpha = span ** 2 / (span ** 2 + 0.2 ** 2);
    assert.ok(Math.abs(hits[0]!.score - (1 - alpha + alpha * (0.513 - 0.4815) / span)) < 1e-6);
  }
});
