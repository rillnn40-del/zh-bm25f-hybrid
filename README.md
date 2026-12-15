# zh-bm25f-hybrid

一个**零外部依赖**的 TypeScript 中文 / 中英混合检索引擎，适合几十到几千条笔记、设定集、术语表和本地 RAG 条目。

## 为什么做它

很多场景下，你只想在内存里搜几百到几千条中文或中英混排内容，不希望引入原生二进制依赖、动辄几 MB 的外部分词词典，也不需要单独部署一套向量数据库；同时又希望能精准命中标题、别名和生僻/虚构专名（比如人名、地名、内部代号），并在需要时平滑接上向量与重排模型。

## 核心原理

`zh-bm25f-hybrid` 把词面精确匹配、向量语义召回、片段提取和二阶段重排收在同一套纯 TypeScript 流程里：

1. **零词典分词 + 双字兜底**：直接调用 JS 运行时内置的 `Intl.Segmenter("zh-CN")` 切分中文词与英文词，同时对汉字连续片段切出二元组（bigram）。已知多字词与其内部二元组**共享 1.0 单位权重**，既能召回词典里没有的生僻词和虚构专名，又不会让长词靠内部重叠反复刷高分。
2. **多字段 BM25F + 覆盖率门控**：分别统计 `title`、`aliases`、`summary`、`content` 四个字段（元数据与正文权重 `2:1`），先按各自字段长度归一、再相加做饱和处理；查询包含多个信息单元时，要求命中足够的查询权重才能独立触发词面召回，减少单个常见字擦边误中。支持只有标题和别名、正文为空的术语表条目。
3. **可选精确余弦与自适应融合**。提供向量后，词面与向量各自选取候选。默认 RSF 根据向量和背景的分差、词面前两名的分差调整权重，优先保留完整标题或别名命中。也可指定固定权重，或选择 `rrf` 与 `dbsf`。
4. **片段提取与 Fail-Open 重排**：全文线性扫描出包含最多不重复高权重查询词的原文窗口（KWIC）；调用兼容 OpenAI / Cohere / SiliconFlow 格式的 `POST /rerank` 接口时，自动打包标题、别名、摘要与正文片段（上限 650 码点），并在超时或异常时平滑回退到一阶段排序。

## 实测表现

在纯词法模式（`queryEmbedding: null`，默认参数，Node `v22.23.5` / ICU `78.3`）下：

| 测试集 | 规模 | Recall@5 | Recall@10 | MRR@10 | nDCG@10 | 建索引 | 查询延迟 (P50 / P95) |
|---|---|---:|---:|---:|---:|---:|---:|
| `CMRC 2018 dev` + `C-MTEB/DuRetrieval`（混合验证集） | `4,008` 篇 / `350` 题 | `0.8497` | `0.9122` | `0.9522` | `0.9125` | `2213 ms` | `0.87 ms` / `2.10 ms` |
| `C-MTEB/T2Retrieval`（抽样网页检索集） | `3,000` 篇 / `200` 题 | `0.6908` | `0.7835` | `0.9131` | `0.8128` | `3253 ms` | `1.21 ms` / `3.49 ms` |

- 查询均为纯内存倒排扫描，实测单次查询约 **1 ms** 左右。
- 纯词法通道主要保证“搜得到、排得准”；如果业务需要识别“语料里根本没有答案”的问句并拒答，请叠加向量相似度或使用 `rerankCandidates` 的置信下限过滤。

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

// 混合检索：同时传入向量（也支持 vectorMap 零拷贝传 Float32Array）与必含词过滤
const stage1 = searchHybridIndex(index, {
  queryText: "潮汐观测设备",
  queryEmbedding: { model: "bge-m3", vector: queryVec },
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
  // 超时/报错/未配置时会自动退回一阶段排序；需要自定义网络防线时可传 fetchImpl
});
```

## 适用范围与注意事项

- **兼容性**。显式指定 `convexVectorAlpha: 0.2` 可使用旧的固定线性权重。重排默认走原始分数模式（`fusion: "raw"`），需要联合重排时请显式传 `fusion: "joint"` 并为每条候选传入归一化 RSF `stage1Score`。联合模式仅在所有候选均低于 `minRelevanceScore` 时拒答，返回的 `score` 仍为模型原始值。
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

完整公式与边界说明见 [docs/ALGORITHM.md](./docs/ALGORITHM.md)；评测基准与复现脚本见 [bench/README.md](./bench/README.md)。

## 本地开发与验证

```bash
npm install
npm run check      # 类型检查 + 编译 + 29 项单元测试 + bench 类型检查
npm run demo       # 运行内置微型语料演示
npm run bench:prepare
npm run bench -- --split val --engines all
```

## License

[MIT](./LICENSE)
