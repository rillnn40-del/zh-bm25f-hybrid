import { performance } from "node:perf_hooks";
import {
  buildHybridIndex,
  formatRerankDocument,
  searchHybridIndex,
  type SearchDocument,
} from "../src/index.ts";

const corpus: SearchDocument[] = [
  {
    id: "loc-observatory",
    title: "星穹观象台",
    aliases: ["北丘天文站", "观象台"],
    summary: "建于北丘崖顶的黄铜圆顶观测站，用于校准潮汐历与南方航线。",
    content:
      "星穹观象台每隔七夜开启穹顶。地下档案库里封存着三百年来的潮汐手稿与一套用于折射星光的黄铜棱镜。",
  },
  {
    id: "loc-lighthouse",
    title: "青铜灯塔",
    aliases: ["潮汐塔", "雾港旧塔"],
    summary: "守望雾港入口的古老灯塔。",
    content:
      "青铜灯塔在浓雾夜里点燃琥珀油灯，为远航商船指引北港航道。塔顶保留着一台老式信号钟。",
  },
  {
    id: "char-linqi",
    title: "林栖",
    aliases: ["林馆长"],
    summary: "掌管北丘地下书库的档案员。",
    content:
      "林栖常年戴着圆框眼镜，熟悉各种古旧航海志，尤其擅长校对泛黄的星图与潮汐周期表。",
  },
  {
    id: "loc-citadel",
    title: "Ironspire Citadel",
    aliases: ["North Bastion"],
    summary: "Basalt fortress guarding the frozen strait.",
    content:
      "Ironspire Citadel overlooks the northern sea passage. Its watchtowers coordinate beacon signals with southern harbors.",
  },
];

const t0 = performance.now();
const index = buildHybridIndex(corpus);
const buildMs = performance.now() - t0;

const queries = ["黄铜棱镜 潮汐", "林馆长 星图", "North Bastion beacon"];

console.log(`Built index for ${index.docCount} docs in ${buildMs.toFixed(2)} ms\n`);

for (const queryText of queries) {
  const q0 = performance.now();
  const result = searchHybridIndex(index, { queryText, limit: 3 });
  const queryMs = performance.now() - q0;

  console.log(`Query: "${queryText}" (${queryMs.toFixed(2)} ms)`);
  for (const hit of result.hits) {
    console.log(
      `  - ${hit.id} | score=${hit.score.toFixed(3)} bm25=${hit.bm25Score.toFixed(3)} strong=${String(hit.lexicalStrong)}`,
    );
    if (hit.kwicSnippet) {
      console.log(`    KWIC: ${hit.kwicSnippet}`);
    }
    const rerankInput = formatRerankDocument({
      title: hit.document.title ?? hit.id,
      aliases: hit.document.aliases,
      summary: hit.document.summary,
      kwicSnippet: hit.kwicSnippet,
      fallbackContent: hit.document.content,
    });
    console.log(`    Rerank doc (${Array.from(rerankInput).length} chars)`);
  }
  console.log();
}
