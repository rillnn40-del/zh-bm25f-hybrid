# 盲评基准（bench）

给 `zh-bm25f-hybrid` 建一套**不看算法实现**的检索度量。改任何算法常数之前，先看这里的数字。

数据与代码是分开的：`bench/data/` 与 `bench/results/` 被 `.gitignore` 排除，仓库里只提交**能重放出逐字节相同数据集**的准备脚本。

## 环境

需要 Node `>= 22.18`（直接跑 TS）。本机 PATH 默认是 Node 20，先把它切过去：

```powershell
$env:Path = "D:\Progran Files\nvm\v22.23.5;" + $env:Path
```

## 重建数据

```powershell
npm run bench:prepare
```

- `dev`：CMRC 2018 train（`ymcui/cmrc2018` GitHub 上的 SQuAD 格式原始 JSON，带 `title`），文档 = 段落，`title` = 维基条目名；另带 Wikidata 别名 bucket（30 条“别名 → 该条目全部段落”）。
- `val`：CMRC 2018 dev（808 篇，150 条 `qa` + 40 条 `negative`）**合并** C-MTEB `DuRetrieval` 高混淆度子集（约 3,200 篇，200 条多相关文档 `web_qa` + 40 条 `negative`），让 `val` 既有结构化百科又有真实网页长尾查询，不会因 CMRC 单集饱和而失去区分度。
- `oov`（方向 C）：`C-MTEB/VideoRetrieval`（音译/虚构专名）+ `C-MTEB/EcomRetrieval`（无空格中英混排型号与复合词）+ Wikidata 空正文双语术语表（`content: ""`，仅 `title` / `aliases` / `summary`）+ 40 条负例，专门测零词典 OOV、双语混排和空正文术语召回。
- `sealed`：C-MTEB `T2Retrieval` + `T2Retrieval-qrels`，写到仓库**之外**的 `ZH_BENCH_SEALED_DIR`（默认 `D:\Progran Files\Dev\Projects\zh-bm25f-bench-sealed`）。已存在时默认不覆盖，`--force-sealed` 才重建。
- 无答案查询的统一构造：抽出查询 → 把它们的全部相关文档从语料删掉 → `relevant: []`、`bucket: "negative"`。manifest 里注明了“近重复段落可能让少量负例仍可答”的噪声。
- 种子固定；每个 manifest 记录上游 revision、种子、行数和每个文件的 SHA-256。上游数据一改，哈希就会变，不会悄悄换数据。

## 数据集的用途与纪律

| split | 能看什么 | 用途 |
|---|---|---|
| `dev` | 汇总表 + `--show-failures` 的逐条明细（查询、期望 ID、实际前 10 名） | 日常开发、定位错例 |
| `val` | **只看汇总与配对检验** | 判断改动是否真的更好。`--show-failures` 直接报错退出，结果 JSON 保留逐查询数值，不写查询文本与排名 |
| `oov` | 汇总与分桶指标 | 核对专名、混排型号和空正文别名的召回 |
| `sealed` | 只看汇总表 | 只在发版前跑一次。**一旦看过错例就视为污染**，该封存集降级为 val，用新种子重抽 `sealed-v2` |

纪律由代码强制执行（`bench/run.ts` 的 `parseArgs`），不是靠自觉：

- `--split val --show-failures` → 退出码 2。
- `--split sealed` 打分必须同时带 `--i-am-releasing`，并且只有设置环境变量 `ZH_BENCH_SEALED_ALLOW_SCORING=1` 才放行；每次打分都会向 `<sealed>/runs.log` 追加上时间、commit、引擎，用来统计封存集被用过几次。
- `--split sealed --verify-only` 只校验文件存在、行数和 SHA-256，不打分。

## 跑评测

```powershell
npm run bench -- --split dev --engines all
npm run bench -- --split val --engines all
npm run bench -- --split val --compare zhbm25f jieba-bm25
npm run bench -- --split sealed --verify-only
```

- 引擎：`zhbm25f`、`minisearch:default`、`minisearch:segmenter`、`orama`、`jieba-bm25`。`all` 表示全部纯词法引擎。
- 方向 A（离线缓存全链路评测）：先运行一次 `bench:embed` 与 `bench:rerank-cache`（只针对 `dev` 和 `val`，绝不提前碰 `sealed`），之后可纯离线零费用跑 `--engines all-hybrid`（即 `zhbm25f`、`dense`、`zhbm25f:hybrid`、`zhbm25f:hybrid+rerank`）：

```powershell
$env:SILICONFLOW_API_KEY = "sk-..."
npm run bench:embed -- --split dev,val --model Qwen/Qwen3-Embedding-4B
npm run bench:rerank-cache -- --split dev,val --embed-model Qwen/Qwen3-Embedding-4B --rerank-model Qwen/Qwen3-Reranker-4B
npm run bench -- --split val --engines all-hybrid
```

### 复现库内模式对照

已有向量与重排缓存时可直接运行以下命令。两个重排入口共用相同的一阶段检索和缓存。库默认使用原始模式，对应 `zhbm25f:hybrid+raw`。评测入口 `zhbm25f:hybrid+rerank` 沿用原约定，在默认 RSF 下显式传入 `fusion: "joint"` 和 `stage1Score`。未改变 `all-hybrid` 的成员。

```powershell
npm run bench -- --split val --engines "zhbm25f,zhbm25f:hybrid,zhbm25f:hybrid+raw,zhbm25f:hybrid+rerank" --compare zhbm25f:hybrid+rerank zhbm25f:hybrid+raw
```

`--compare A B` 以查询 ID 配对，报告正例的 ΔR@10 与 ΔMRR@10（A 减 B）、双侧符号检验与 95% 配对 bootstrap 区间。复现 [runs.log](./runs.log) 时保持默认返回上限 10。跨版本可将引擎名写成 `zhbm25f:hybrid@<另一份 src/index.ts 的绝对路径>`。同一条命令的调参选项对所有引擎生效，比较不同参数时需分开跑并保存各自的结果。

重排适配器只重放本地分数，缺分时在进入线上容错逻辑前直接报错。阶段一返回的前 40 条应在缓存的两路前 40 名并集内。重排延迟不包含远程请求及模型推理。

- 开发迭代可追加 `--fast`，只跑一轮且不预热，结果写入 `bench/results/fast/<split>/`。正式对照请去掉此参数，保留三轮预热和五轮计时。
- `--alpha 0.2` 使用固定线性权重。`--stage1-bonus` 选择原有名次加权规则，跳过联合重排。
- `--rerank-min-score 0` 用于只关心排序的对照，会关闭绝对拒答门槛。比较误召回率时应同时报告使用默认门槛的结果。

- 对照实现一律默认参数，不做调参。
- `--candidate <另一份 src/index.ts>`（或 `zhbm25f@<path>`）可对另一个 worktree 做 A/B，不需要在库里加实验开关。
- 指标：正查询 R@5 / R@10 / MRR@10 / nDCG@10；负查询误召回率（返回 ≥ 1 条的比例）。没有拒答机制的引擎照实显示“无拒答机制”，不拿 100% 假装是数据问题。
- 性能：建索引耗时 + 单查询 P50 / P95（先预热再取多轮）。
- 结果 JSON 记录 git commit、引擎名与版本、`process.version`、`process.versions.icu` 与数据集 SHA-256，保证结果可比。

## 以后接受一个算法改动的门槛

1. 必须能用一句通用原理说清楚，不能针对单条查询特判。
2. 在 `val` 上 ΔMRR@10 的 95% 置信区间（配对 bootstrap，10,000 次重采样）不跨 0。
3. 无答案误召回率不恶化。
4. 新增常数或分支，但提升不到 0.5 个百分点，或者胜负接近五五开的，一律拒收。

对着失败样例逐条改常数就是过拟合，上面四条就是为了挡住它。
