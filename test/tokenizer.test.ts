import assert from "node:assert/strict";
import test from "node:test";
import { normalizeMustIncludeTerms, tokenizeQuery } from "../src/index.ts";

test("balances Chinese dictionary word and internal bigrams to sum to weight 1.0", () => {
  const tokens = tokenizeQuery("天文台");
  const whole = tokens.find((t) => t.key === "w:天文台");
  const bigrams = tokens.filter((t) => t.key.startsWith("b:"));
  assert.ok(whole, "expected segmented whole word token");
  assert.equal(whole.canTriggerStandalone, true);
  assert.equal(bigrams.length, 2);
  const totalWeight =
    whole.weight + bigrams.reduce((acc, item) => acc + item.weight, 0);
  assert.ok(Math.abs(totalWeight - 1.0) < 1e-9);
});

test("keeps standalone single-char Han clause strong while downgrading inline single chars", () => {
  const standalone = tokenizeQuery("岚 钟楼");
  const single = standalone.find((t) => t.key === "w:岚");
  assert.ok(single);
  assert.equal(single.weight, 1);
  assert.equal(single.canTriggerStandalone, true);

  const inline = tokenizeQuery("铁锚的秘密");
  const particle = inline.find((t) => t.key === "w:的");
  assert.ok(particle);
  assert.equal(particle.canTriggerStandalone, false);
});

test("treats bridges between two known Chinese words as refinement only", () => {
  const tokens = tokenizeQuery("港口学院");
  const bridge = tokens.find((t) => t.key === "b:口学");
  assert.ok(bridge);
  assert.equal(bridge.canTriggerStandalone, false);
  assert.equal(bridge.weight, 0.35);
});

test("admits orphan single Han seam without double-counting denominator", () => {
  const tokens = tokenizeQuery("银尾巴");
  const seam = tokens.find((t) => t.key === "b:银尾");
  assert.ok(seam, "expected seam bigram b:银尾");
  assert.equal(seam.canTriggerStandalone, true);
  assert.equal(seam.countsInCoverageDenom, false);
  assert.equal(seam.weight, 0.85);
});

test("emits non-Han adjacent phrase pairs across spaces and hyphens only", () => {
  const spaced = tokenizeQuery("North Harbor-Gate, Beacon");
  assert.ok(spaced.some((t) => t.key === "p:north harbor" && !t.canTriggerStandalone));
  assert.ok(spaced.some((t) => t.key === "p:harbor gate" && !t.canTriggerStandalone));
  assert.ok(!spaced.some((t) => t.key === "p:gate beacon"));
});

test("normalizes, deduplicates, and caps mustInclude terms", () => {
  const terms = normalizeMustIncludeTerms([
    "  北港 ",
    "北港",
    "ＡＢＣ",
    "abc",
    "钟楼",
    "灯塔",
    "潮汐",
    "多余项",
  ]);
  assert.deepEqual(terms, ["北港", "ＡＢＣ", "钟楼", "灯塔"]);
});
