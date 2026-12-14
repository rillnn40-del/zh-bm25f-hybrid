# zh-bm25f-hybrid

零运行时依赖的 TypeScript 混合检索引擎，面向几十到数千条**中文及中英混合**知识库、设定集、术语表与笔记条目。

> **语言与运行时范围说明**：分词与二元组策略基于运行环境内置的 `Intl.Segmenter("zh-CN")` 与汉字（`\p{Script=Han}`）规则，针对中文与中英混合语料设计，**未对日语或韩语做专项适配与测试**。分词边界随运行环境（Node / 浏览器）的 ICU 版本略有差异；当前索引为纯内存现建，如未来自行序列化倒排结构需同步记录 ICU 版本。

- **零词典中文分词**：基于 Node 22+ / 现代引擎内置 `Intl.Segmenter("zh-CN")`，结合权重平衡的汉字二元组与 OOV 接缝规则，无需 `jieba` / WASM 词典即可召回虚构专名；支持仅有标题/别名、空正文的术语表词条（仅四字段全空时跳过）。
- **正统多字段 Okapi BM25F**：`title / aliases / summary / content`（权重 `2:2:2:1`，`b = 0.5`，`k1 = 1.2`）先按字段长度归一再合并饱和，配合无参拉普拉斯 `1 / (U + 1)` 覆盖率门控。
- **精确余弦 + 鲁棒尾部统计门控**：`Float32Array` 零拷贝精确余弦，语料 $N \ge 15$ 时使用 `median + z * 1.4826 * MAD` 自适应抬高纯向量门槛，支持 `rsf`（默认，下限锚定）、`rrf`、`dbsf` 三种融合策略。
- **全文 $O(N)$ 差分数组 KWIC**：字素安全，优先挑选包含最多不重复高 IDF 查询词的正文片段，避免被开头高频单字误导。
- **Fail-Open Cross-Encoder 重排**：标准 `POST /rerank` 接入（支持注入自定义 `fetchImpl`），支持 `[0, 1]` 绝对/相对阈值拒答与可选一阶段名次加成（`stage1RankBonus`，默认关闭），异常自动回退一阶段排序。

## 环境要求

- Node.js `>= 22.18.0`（支持原生 TypeScript 运行与 `node:test`）
- 零第三方运行时依赖（`dependencies` 为空）

## 快速开始

```ts
import {
  buildHybridIndex,
  formatRerankDocument,
  rerankCandidates,
  searchHybridIndex,
} from "zh-bm25f-hybrid";

// 1. 建索引（语料变更时构建一次，查询毫秒级复用）
const index = buildHybridIndex([
  {
    id: "loc-observatory",
    title: "星穹观象台",
    aliases: ["北丘天文站", "观象台"],
    summary: "建于北丘崖顶的黄铜圆顶观测站。",
    content: "星穹观象台地下档案库封存着三百年来的潮汐手稿与黄铜棱镜。",
  },
  {
    id: "loc-lighthouse",
    title: "青铜灯塔",
    aliases: ["潮汐塔"],
    summary: "守望雾港入口的古老灯塔。",
    content: "青铜灯塔在浓雾夜里点燃琥珀油灯，为远航商船指引北港航道。",
  },
]);

// 2. 执行检索（可附加 queryEmbedding 与 mustInclude）
const result = searchHybridIndex(index, {
  queryText: "黄铜棱镜 潮汐",
  limit: 10,
});

for (const hit of result.hits) {
  console.log(hit.id, hit.score, hit.kwicSnippet);
}

// 3. 可选：构造重排输入并调用任意兼容 POST /rerank 的服务
const reranked = await rerankCandidates({
  query: "黄铜棱镜 潮汐",
  candidates: result.hits.map((hit) => ({
    id: hit.id,
    text: formatRerankDocument({
      title: hit.document.title ?? hit.id,
      aliases: hit.document.aliases,
      summary: hit.document.summary,
      kwicSnippet: hit.kwicSnippet,
      fallbackContent: hit.document.content,
    }),
  })),
  topN: 5,
  endpoint: {
    baseUrl: "https://api.example.com/v1",
    model: "bge-reranker-v2-m3",
    apiKey: process.env.RERANK_API_KEY,
  },
});
```

## 本地运行与验证

```bash
npm install
npm run demo       # 运行内置微型语料演示
npm run typecheck  # 严格 TypeScript 检查 (strict + noUncheckedIndexedAccess)
npm run build      # 生成 dist/*.js 与类型声明
npm test           # 运行 node:test 单元测试套件
```

## 导出 API 一览

| 导出 | 用途 |
|---|---|
| `buildHybridIndex(docs, options?)` | 编译可复用的多字段 BM25F 内存倒排索引 |
| `searchHybridIndex(index, options)` | 执行混合检索（BM25F + 可选余弦 + 融合 + `mustInclude` + KWIC） |
| `searchDocuments(docs, options)` | 一次性建索引并检索的便捷封装 |
| `scorePlainDocumentsBm25(args)` | 单字段纯文本 BM25（支持主查询 + 0.25x 上下文辅助查询） |
| `tokenizeQuery(text, includeZhSubgrams?)` | 独立调用 ICU + 平衡汉字二元组分词器 |
| `buildKwicSnippet(body, termIdfs, mustInclude?, windowChars?)` | 全文 $O(N)$ 差分数组 KWIC 片段提取 |
| `formatRerankDocument(args)` | 组装 650 码点上限的重排文档（标题/别名/摘要 + KWIC + 正文开头） |
| `rerankCandidates(args)` | 标准 `POST /rerank` 客户端（Fail-Open + 概率门控 + 可选 `stage1RankBonus`） |
| `rerankWithLocalOverlap(query, candidates, topN)` | 无网络依赖的确定性词面重叠重排器（适合离线测试） |

详细数学公式、门控条件与边界行为见 [docs/ALGORITHM.md](./docs/ALGORITHM.md)。

## License

[MIT](./LICENSE)
