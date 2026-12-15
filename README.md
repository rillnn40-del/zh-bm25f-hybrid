# zh-bm25f-hybrid

一个**零外部依赖**的 TypeScript 中文 / 中英混合检索引擎，适合几十到几千条笔记、设定集、术语表和本地 RAG 条目。

## 为什么做它

很多场景下，你只想在内存里搜几百到几千条中文或中英混排内容，不希望引入原生二进制依赖、动辄几 MB 的外部分词词典，也不需要单独部署一套向量数据库；同时又希望能精准命中标题、别名和生僻/虚构专名（比如人名、地名、内部代号），并在需要时平滑接上向量与重排模型。

## 核心原理

`zh-bm25f-hybrid` 把词面精确匹配、向量语义召回、片段提取和二阶段重排收在同一套纯 TypeScript 流程里：

1. **零词典分词 + 双字兜底**：直接调用 JS 运行时内置的 `Intl.Segmenter("zh-CN")` 切分中文词与英文词，同时对汉字连续片段切出二元组（bigram）。已知多字词与其内部二元组**共享 1.0 单位权重**，既能召回词典里没有的生僻词和虚构专名，又不会让长词靠内部重叠反复刷高分。
2. **多字段 BM25F + 覆盖率门控**：分别统计 `title`、`aliases`、`summary`、`content` 四个字段（元数据与正文权重 `2:1`），先按各自字段长度归一、再相加做饱和处理；查询包含多个信息单元时，要求命中足够的查询权重才能独立触发词面召回，减少单个常见字擦边误中。支持只有标题和别名、正文为空的术语表条目。
3. **可选精确余弦与自适应融合**。词面和向量各自选取候选。默认 RSF 根据最高余弦与背景的差距分配权重。差距越小，向量对排序的影响越弱，即使多个词面强匹配几乎并列也一样。完整标题和独立别名命中享有排序优先级。也可指定固定权重或选择 `rrf`、`dbsf`。
4. **片段提取与 Fail-Open 重排**：全文线性扫描出包含最多不重复高权重查询词的原文窗口（KWIC）；调用兼容 OpenAI / Cohere / SiliconFlow 格式的 `POST /rerank` 接口时，自动打包标题、别名、摘要与正文片段（上限 650 码点），并在超时或异常时平滑回退到一阶段排序。

## 0.3.3 自测效果

0.3.3 调整了中文分词边界的召回规则。在至少 15 篇的语料里，“龙｜尾巴”中的罕见接缝“龙尾”可以帮助匹配带多个未见词的查询。出现在至少半数文档中的接缝只参与排序。整词、词内二元组和 BM25F 排序公式保持不变。

2026-12-15 在同一台 Windows 主机上运行库内四种模式。验证集 `val` 包含 4,008 篇文档、150 条百科问答、200 条多相关网页问答和 80 条无答案查询。前四项指标只统计 350 条正例。误召回率是无答案查询中仍返回至少一条结果的比例。

| 本库模式 | R@5 | R@10 | MRR@10 | nDCG@10 | 误召回 | 本地 P50 / P95（ms） |
|---|---:|---:|---:|---:|---:|---:|
| 纯词法 BM25F | 0.8497 | 0.9122 | 0.9522 | 0.9125 | 78/80（97.5%） | 0.82 / 2.05 |
| 默认混合 RSF | 0.9267 | 0.9801 | 0.9896 | 0.9863 | 80/80（100%） | 13.54 / 14.89 |
| 混合＋原始重排（默认 `raw`） | 0.9028 | 0.9472 | 0.9857 | 0.9642 | 24/79（另 1 条未知） | — |
| 混合＋联合重排（显式 `joint`） | 0.9083 | 0.9518 | 0.9857 | 0.9683 | 24/79（另 1 条未知） | — |

测试使用 Node 22.23.5、ICU 78.3 和本地缓存的 Qwen3-Embedding-4B（2,560 维）及 Qwen3-Reranker-4B 分数。一阶段预热 3 轮、计时 5 轮。**延迟不含建索引、生成向量、网络或模型推理**。重排最多接收前 40 篇，最终返回最多 10 篇。因一条负例缺少一个候选分数，两种重排仅离线回放全部正例和其余 79 条负例，未计时。

与 0.3.2 相比，纯词法在 `val`、`dev` 和 `oov` 共 760 条正例上的四项指标逐条相同。`val` 和 `dev` 的误召回题数不变，`oov` 从 26/40 增至 27/40。

本次测试中，直接混合检索的召回最高，但 80 条负例都有返回。需要限制无答案查询时，可加入重排并检查拒答与降级状态。结果会随语料和模型变化。

## 安装与环境要求

```bash
npm install zh-bm25f-hybrid
```

- Node.js `>= 22.18.0`（或现代浏览器 / Edge 运行时）
- `dependencies` 为空，零第三方运行时依赖

## 快速开始

### 1. 基础词面检索

建一次索引（语料不变可长期复用），之后每次查询毫秒级返回：

```ts
import { buildHybridIndex, searchHybridIndex } from "zh-bm25f-hybrid";

const index = buildHybridIndex([
  {
    id: "loc-observatory",
    title: "星穹观象台",
    aliases: ["北丘天文站", "观象台"],
    summary: "建于北丘崖顶的黄铜圆顶观测站。",
    content: "星穹观象台地下档案库封存着三百年来的潮汐手稿与黄铜棱镜。",
  },
  {
    id: "term-prism",
    title: "星光棱镜",
    aliases: ["黄铜棱镜"], // 只有标题和别名的纯术语条目也能建入索引
  },
]);

const result = searchHybridIndex(index, {
  queryText: "黄铜棱镜",
  limit: 10,
});

for (const hit of result.hits) {
  console.log(hit.id, hit.score, hit.kwicSnippet);
}
```

### 2. 可选：叠加向量与 Cross-Encoder 重排

有 Embedding 或兼容 `POST /rerank` 的接口时，可以直接组合使用：

```ts
import {
  formatRerankDocument,
  rerankCandidates,
  searchHybridIndex,
} from "zh-bm25f-hybrid";

// queryVec 和 docVectors 由调用方用同一模型生成，docVectors 按文档 id 索引。
const stage1 = searchHybridIndex(index, {
  queryText: "潮汐观测设备",
  queryEmbedding: { model: "bge-m3", vector: queryVec },
  vectorMap: docVectors,
  vectorMapModel: "bge-m3",
  mustInclude: ["黄铜"],
  limit: 20,
});

// 二阶段重排：默认走原始分数模式；需联合重排时再显式传入 fusion: "joint" 与 stage1Score
const stage2 = await rerankCandidates({
  query: "潮汐观测设备",
  candidates: stage1.hits.map((hit) => ({
    id: hit.id,
    stage1Score: hit.score, // 仅在显式开启 fusion: "joint" 时生效
    text: formatRerankDocument({
      title: hit.document.title ?? hit.id,
      aliases: hit.document.aliases,
      summary: hit.document.summary,
      kwicSnippet: hit.kwicSnippet,
      fallbackContent: hit.document.content,
    }),
  })),
  topN: 5,
  // fusion: "joint", // 可选：显式启用一阶段 RSF + 重排器联合排序
  endpoint: {
    baseUrl: "https://api.example.com/v1",
    model: "bge-reranker-v2-m3",
    apiKey: process.env.RERANK_API_KEY,
  },
  // 可按服务实测延迟与调用方等待预算覆盖默认值，例如 timeoutMs: 6000
});

if (stage2.degradedReason !== null) {
  console.warn("重排未应用", stage2.degradedReason);
  // items 为一阶段回退结果。自动注入场景可选择跳过。
} else if (stage2.abstained) {
  console.info("重排已执行，未找到过线候选");
} else {
  console.log(stage2.items, stage2.lowConfidence);
}
```

### 超时与降级

默认 `timeoutMs` 为 **3,500 ms**，不重试。云端 8B 模型一次重排 40 篇时，若常态已在 2.6–3.5 秒或更久，网络和排队都可能触发超时。可按端到端 P95 和业务等待预算调整 `timeoutMs`，或减少送入重排的候选数。自定义 `fetchImpl` 需响应传入的 `AbortSignal`。

优先检查 `degradedReason`。超时为 `timeout`，请求失败为 `upstream_error`，还可能是 `unconfigured`、`too_few_candidates`、`aborted` 或 `invalid_response`。降级时 `applied` 为 `false`，回退项的 `score: 0` 只是占位值。仅有一条候选时默认跳过重排，如需核验请传 `verifySingleCandidate: true`。

## 适用范围与注意事项

- **固定权重**。显式传入 `convexVectorAlpha: 0.2` 可固定向量占比为 20%，同时关闭自适应权重和完整名称优先。
- **重排过滤**。模型分数全在 `[0,1]` 内时，两种模式都逐条应用 `minRelevanceScore`（默认 0.15），再按各自的排序分应用相对门槛。联合模式需显式传 `fusion: "joint"` 和完整的 RSF `stage1Score`。返回的 `score` 始终保留模型原值，请保留 `items` 顺序。包含区间外分数时直接按原始分排序。
- **规模定位**：专为**几十到几千条**文本在内存里做精确计算而设计；数十万篇以上文档建议改用磁盘索引或专用搜索引擎。
- **语言范围**：针对**中文与中英混合语料**设计与评测，未对日语和韩语做专项适配。
- **ICU 版本**：分词边界依赖运行环境内置的 `Intl.Segmenter("zh-CN")`，不同 Node / 浏览器大版本的切词细节可能略有差异；目前索引纯内存构建，不序列化到磁盘。

## 主要导出

| API | 说明 |
|---|---|
| `buildHybridIndex(docs, options?)` | 构建多字段内存倒排索引（返回不透明句柄） |
| `searchHybridIndex(index, options)` | 执行词面或混合检索（支持 `rsf` / `rrf` / `dbsf`、`mustInclude`、`excludeIds`、KWIC） |
| `searchDocuments(docs, options)` | 建索引并立即检索一次的便捷函数 |
| `scorePlainDocumentsBm25(args)` | 单字段纯文本 BM25（支持主查询 + `0.25x` 上下文辅查） |
| `buildKwicSnippet(body, termIdfs, mustInclude?, windowChars?)` | 提取正文中包含最多高权重查询词的片段 |
| `formatRerankDocument(args)` | 组装 650 码点以内的重排文档输入 |
| `rerankCandidates(args)` | 调用标准 `POST /rerank`，支持置信过滤、拒答与 Fail-Open |
| `rerankWithLocalOverlap(query, candidates, topN)` | 无网络依赖的本地词面重叠重排（适合测试与离线回退） |
| `tokenizeQuery(text, includeZhSubgrams?)` | 暴露内置中文分词 + 汉字二元组切分结果 |

完整公式与边界说明见 [docs/ALGORITHM.md](./docs/ALGORITHM.md)。源码仓库的 `bench/README.md` 和 `bench/runs.log` 提供评测流程与配对检验记录。

## 本地开发与验证

```bash
npm install
npm run check      # 类型检查、构建、单元测试和评测脚本类型检查
npm run demo       # 运行内置微型语料演示
# 准备好验证集及向量缓存后复跑一阶段
npm run bench -- --split val --engines zhbm25f,zhbm25f:hybrid
# 重排要求全部候选已有缓存分数，缺分时会中止
npm run bench -- --split val --engines zhbm25f:hybrid+raw,zhbm25f:hybrid+rerank
```

## License

[MIT](./LICENSE)
