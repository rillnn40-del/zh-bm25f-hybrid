import assert from "node:assert/strict";
import test from "node:test";
import { buildKwicSnippet } from "../src/index.ts";

test("prefers late-body multi-term cluster over early single-term repetition", () => {
  const earlyNoise = "港口 ".repeat(60);
  const filler = "这一段只是无关的日常巡逻与天气记录，用来把文档拉长到足够远的位置。".repeat(25);
  const lateEvidence = "最后在地下档案室发现了港口旧钟楼的黄铜钥匙与失落星图。";
  const body = `${earlyNoise}\n${filler}\n${lateEvidence}`;

  const snippet = buildKwicSnippet(
    body,
    new Map([
      ["w:港口", 0.9],
      ["w:黄铜", 2.4],
      ["w:星图", 2.8],
    ]),
  );
  assert.ok(snippet.includes("黄铜钥匙"));
  assert.ok(snippet.includes("星图"));
});

test("returns empty string when body has no lexical match", () => {
  const snippet = buildKwicSnippet(
    "一段不包含任何查询词的普通说明文字。",
    new Map([["w:灯塔", 2.1]]),
  );
  assert.equal(snippet, "");
});

test("maps NFKC-expanded characters and emoji safely without splitting graphemes", () => {
  const body = "✨ 前置说明：编号①②③的 ＦＬＵＸ 反应堆核心位于地下三层，需要星纹密钥启动。";
  const snippet = buildKwicSnippet(body, new Map([["w:flux", 3.0]]));
  assert.ok(snippet.includes("ＦＬＵＸ"));
  assert.ok(!snippet.includes("\uFFFD"));
});
