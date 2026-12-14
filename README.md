# zh-bm25f-hybrid

一个**零依赖**的 TypeScript 中文 / 中英混合检索引擎，适合几十到几千条笔记、知识库、设定集和本地 RAG 条目。

## 为什么做这个库

做本地或轻量级中文检索时，常见方案通常卡在两头：

- 用 `MiniSearch` 这类通用 JS 搜索库，默认按空格和标点切词，**中文基本搜不到**；
- 接 `jieba`（原生绑定或 WASM），又要多带几 MB 词典文件和原生二进制，打包、跨平台和冷启动都麻烦；遇到小说、游戏、设定集里的**虚构专名或冷门术语**（词典里没有的词），照样会被切碎；
- 上向量库对几百几千条本地数据又太重。

`zh-bm25f-hybrid` 直接使用 Node 22+ 和现代 JS 引擎内置的 `Intl.Segmenter("zh-CN")`，**不需要任何外部词典和运行时依赖**，开箱就能搜中文、英文、中英混排以及未登录专名；同时自带字段权重（标题/别名高于正文）、命中摘要提取（KWIC），并可选接入向量检索与 `/rerank` 重排。

## 实测表现

以下是在 **C-MTEB `T2Retrieval` 抽样测试集**（`3,000` 篇真实网页文档、`200` 条正查询，Node `v22.23.5` / ICU `78.3`）上的**纯词法检索**对比（`queryEmbedding: null`，各引擎均使用默认参数）：

| 引擎 | Recall@5 | Recall@10 | MRR@10 | nDCG@10 | 建索引 | 查询 P50 | 运行时依赖 |
|---|---:|---:|---:|---:|---:|---:|---|
| **`zh-bm25f-hybrid` 0.2.0** | `0.6908` | `0.7835` | `0.9131` | `0.8128` | `3253 ms` | **`1.21 ms`** | **0 依赖（纯 TS/JS）** |
| `jieba + Okapi BM25`（`@node-rs/jieba`） | `0.6963` | `0.8035` | `0.9253` | `0.8262` | `847 ms` | `2.57 ms` | 原生 Rust 绑定 + 词典 |
| `MiniSearch`（接 `Intl.Segmenter`） | `0.6380` | `0.7548` | `0.8707` | `0.7553` | `7774 ms` | `1.98 ms` | `minisearch` |
| `Orama`（`@orama/tokenizers` mandarin） | `0.3851` | `0.5013` | `0.6073` | `0.4652` | `4324 ms` | `3.08 ms` | `@orama/orama` + 分词器 |
| `MiniSearch`（默认分词） | `0.0122` | `0.0122` | `0.0450` | `0.0180` | `1664 ms` | `0.01 ms` | `minisearch` |

> 在维基百科段落与百度搜索混合验证集（`4,008` 篇、`350` 条查询）上：`zh-bm25f-hybrid` 取得 `MRR@10 = 0.9522`、`nDCG@10 = 0.9125`、`P50 = 0.87 ms`，各项排序指标均略高于 `jieba + BM25`（`0.9407` / `0.9012`）和 `MiniSearch + Segmenter`（`0.9352` / `0.8930`）。

几个实话实说的特点：

- **不用装 jieba，纯词法精度就已经接近带原生词典的方案**，查询延迟还快一倍；比 `MiniSearch + Segmenter` 和 `Orama` 明显更准、更快。
- **有标题和别名也能直接搜**：支持只有 `title` / `aliases`、正文 `content` 为空的术语表词条（只有四个字段全空才会跳过），并且标题、别名、摘要命中权重大于正文。
- **纯词法不管“无答案拒答”**：在无答案负样本测试中，只要同主题段落擦边命中关键词，纯词面通道仍会返回结果；真正需要拒答时，请配合向量相似度门槛或重排器（`rerankCandidates` 内置 `[0, 1]` 置信下限过滤）。

## 安装与环境要求

```bash
npm install zh-bm25f-hybrid
```

- Node.js `>= 22.18.0`（或现代浏览器 / Edge 运行时）
- `dependencies` 为空，零第三方运行时依赖

## 快速开始

### 1. 基础词面检索

建一次索引（语料不变可一直复用），之后每次查询毫秒级返回：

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
    aliases: ["黄铜棱镜"], // 没有 content 的纯术语表词条也能建入索引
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

如果你手头有 Embedding 或兼容 OpenAI / Cohere / SiliconFlow 格式的 `POST /rerank` 接口，可以直接叠加上去，不必引入额外的向量数据库：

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

// 二阶段重排：把标题、别名、最相关的 KWIC 片段和正文开头打包到 650 字符以内
const stage2 = await rerankCandidates({
  query: "潮汐观测设备",
  candidates: stage1.hits.map((hit) => ({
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
  // 超时/报错/未配置时会自动平滑退回一阶段排序；若要加 SSRF 防护或代理，可传入自定义 fetchImpl
});
```

## 适用范围与注意事项

- **规模定位**：专为**几十到几千条**文本在内存里做精确计算而设计；如果是几十万篇以上文档，请使用磁盘倒排或 ANN 引擎。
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

完整数学公式与策略细节见 [docs/ALGORITHM.md](./docs/ALGORITHM.md)；评测基准与复现脚本见 [bench/README.md](./bench/README.md)。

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
