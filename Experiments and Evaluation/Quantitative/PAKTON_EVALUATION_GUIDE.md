# PAKTON 评测说明

本文档说明当前重构版 PAKTON 的定量评测入口、数据口径、样本结构、评测变体、统计指标、结果格式和运行方法。

当前统一评测脚本直接调用重构后的 PAKTON HTTP API。它不是旧版 Hugging Face dataset script、多智能体接口或旧版内存检索实现的离线替代品。旧评测代码仍保留为 legacy 参考，不作为当前统一评测入口。

## 评测范围

当前统一入口支持两个定量评测项目：

| 评测项目 | 主要目标 | 评测类型 | 当前支持变体 |
|---|---|---|---|
| ContractNLI | 判断合同与假设之间的逻辑关系 | 文档级 NLI 分类 | `vector`、`bm25`、`hybrid`、`direct` |
| LegalBench-RAG | 判断检索结果是否覆盖标注证据区间 | 字符级检索 | `vector`、`bm25`、`hybrid` |

两个项目的关系如下：

- ContractNLI 分类评测关注最终回答标签是否正确，指标是 Accuracy 和 F1。
- LegalBench-RAG 关注检索器找回的文本区间是否覆盖人工标注 span，指标是字符级 Recall、Precision 和 F1。
- LegalBench-RAG 的四个子任务中也包含一个名为 `contractnli` 的检索子集，但它不是 ContractNLI 完整分类评测的同一统计任务。
- 因此，不能把 ContractNLI 分类结果与 LegalBench-RAG 的 `contractnli` 子集结果直接当成同一个指标比较。

仓库中还保留 PAKTON 原有的定性评测目录，包括 G-EVAL、人工评测和统计一致性分析。这些目录不由当前 `run_eval.py` 统一入口调度，使用方式仍以各自目录中的说明为准。

## 统一评测原则

所有检索变体均通过同一个 `PaktonClient` 访问真实 API，因此会经过正式的：

- Session 创建和文档隔离；
- 文档上传、Celery 异步解析和入库；
- PostgreSQL、pgvector、pg_search 和 RRF 检索；
- Research 任务创建和轮询；
- 服务端引用校验和结果保存。

三种对外检索模式固定为：

```text
vector
bm25
hybrid
```

`direct` 只存在于评测脚本中，表示不执行检索、直接使用当前 Session 中的完整解析文档。它不是 `/evidence/` 的公开检索模式，也不能作为 `search_config.mode` 传给普通 Research API。

底层 API 的请求形态如下。评测脚本会自动完成 Session 创建、上传、任务轮询和结果解析，通常不需要手工调用这些接口。

普通检索任务：

```json
{
  "query": "Classify the following contract hypothesis ...",
  "session_id": "session-id",
  "instructions": "",
  "search_config": {
    "mode": "hybrid",
    "top_k": 10,
    "return_chunks": true
  }
}
```

Direct 全文任务：

```json
{
  "query": "Classify the following contract hypothesis ...",
  "session_id": "session-id",
  "instructions": "",
  "return_chunks": false,
  "max_chars": 100000
}
```

两类任务都返回异步 `task_id` 和 `job_id`，使用 `/task_status/{task_id}` 轮询。普通 `/evidence/` 的 `mode` 只能是 `vector`、`bm25`、`hybrid`；Direct 使用独立的 `/evidence/direct/`。

评测公平性要求：

- 同一评测项目的所有变体使用相同数据版本；
- 使用相同样本顺序、合同文件和标签；
- 使用相同 Session 组织方式；
- 使用相同回答模型、系统提示词和上下文格式；
- 使用相同 `top_k`、轮询超时和任务重试配置；
- 变体之间只改变上下文来源，以及是否执行查询改写。

### Tool Calling 状态

检索变体的查询改写会向模型暴露当前模式对应的唯一工具，并使用
`tool_choice="auto"`。一次模型响应最多返回 3 个工具调用，服务端最多并发执行 3 个
检索查询，并使用多查询 RRF 合并去重。`auto` 允许模型不调用工具，因此它不保证每次请求都产生
Tool Calling。服务端会严格校验工具名和参数；没有返回合法工具调用时使用原始查询
继续检索，并将状态写入任务结果：

```json
{
  "tool_calling": {
    "enabled": true,
    "used": false,
    "fallback_reason": "between 1 and 3 retrieval tool calls are required",
    "call_count": 0
  }
}
```

Tool Calling 未启用或 `direct` 变体固定返回 `enabled=false`、`used=false`、
`fallback_reason=null`。普通 fallback 是查询策略的警告，不写入
`ResearchJob.error_message`，不会单独把任务标记为失败。

## ContractNLI 分类评测

## 评测目标

ContractNLI 是合同自然语言推理任务。每条样本包含一份合同和一个假设，模型需要判断假设相对于合同是：

| 标签 | 含义 |
|---|---|
| `entailment` | 合同明确支持或可以直接推出该假设 |
| `contradiction` | 合同内容与该假设直接冲突 |
| `neutral` | 合同没有足够信息支持或反驳该假设 |

当前评测测量的是“检索上下文对合同分类回答的影响”，不是单独测量一个离线分类模型。

## 数据配置和规模

当前严格对齐原始 PAKTON `contractnli_b` 完整合同任务：

| 配置项 | 当前值 |
|---|---|
| 数据文件 | `contract_nli_long.zip` |
| JSONL 文件 | `contract_nli_long.jsonl` |
| 数据配置 | `contractnli_b` |
| 评测 split | `test` |
| 合同数 | 123 |
| 分类请求数 | 2,091 |

读取过程与原始 dataset builder 的语义一致：

```text
一条完整合同记录
→ 读取 hypothesises/labels
→ 展开每个 hypothesis/label 对
→ 每个 hypothesis 形成一条分类请求
```

## 任务说明和标签分布

ContractNLI 的一条任务不是“对整份合同只回答一次”，而是：

```text
一份完整合同 + 一个 hypothesis + 一个标准标签
```

当前 `test` 数据严格展开为：

| 项目 | 数量 |
|---|---:|
| 测试合同 | 123 |
| 每份合同的 hypothesis | 17 |
| 分类请求 | 2,091（123 × 17） |
| 每条请求的标签 | 1 个，三选一 |

三类任务的实际标签分布为：

| 任务类别 | 任务含义 | 请求数 | 占全部请求 |
|---|---|---:|---:|
| `entailment` | 合同支持该假设 | 968 | 46.29% |
| `contradiction` | 合同反驳该假设 | 220 | 10.52% |
| `neutral` | 合同信息不足，无法支持或反驳 | 903 | 43.19% |
| 合计 | 三类任务总数 | 2,091 | 100% |

因此，ContractNLI 当前不是三个独立数据集，而是同一批 2,091 条请求中的三类分类标签。评测时所有变体使用完全相同的合同、hypothesis 和标签分布，不会重新抽样或改变类别比例。

完整评测的任务量为：

| 变体 | 文档索引任务 | 分类回答任务 | 查询改写任务 |
|---|---:|---:|---:|
| `vector` | 123 | 2,091 | 2,091 |
| `bm25` | 123 | 2,091 | 2,091 |
| `hybrid` | 123 | 2,091 | 2,091 |
| `direct` | 123 | 2,091 | 0 |
| 合计 | 492 | 8,364 | 6,273 |

`--limit` 只限制 ContractNLI 的总请求数，适合 smoke test。有限样本采用固定的
三类分层抽样，并按原始 `index` 恢复顺序；例如 `--limit 15` 固定为三类各 5 条。
正式评测不传 `--limit`，因此严格使用完整的 2,091 条请求。

## 分类样本结构

解析后的单条样本大致如下，合同正文可能很长，下面只展示结构：

```json
{
  "index": 1,
  "contract_id": 1,
  "premise": "NON-DISCLOSURE AGREEMENT ...",
  "hypothesis": "Receiving Party shall return Confidential Information ...",
  "label": "entailment",
  "subset": "test"
}
```

字段说明：

- `premise`：完整合同原文；
- `hypothesis`：需要判断的假设；
- `label`：标准答案，只有 `entailment`、`contradiction`、`neutral`；
- `contract_id`：源合同记录编号，用于区分正文相同但源记录不同的合同；
- `index`：展开后的全局请求编号。

## 四种评测变体

| 变体 | 查询改写 | 回答模型 | 回答上下文 | 说明 |
|---|---|---|---|---|
| `vector` | DeepSeek Flash | DeepSeek Pro | pgvector 返回的 chunks | 只使用向量检索 |
| `bm25` | DeepSeek Flash | DeepSeek Pro | pg_search BM25 返回的 chunks | 只使用关键词检索 |
| `hybrid` | DeepSeek Flash | DeepSeek Pro | vector + BM25 + RRF chunks | 正式默认融合检索 |
| `direct` | 跳过 | DeepSeek Pro | 当前 Session 的完整解析原文 | 不执行检索的基线 |

检索变体的实际流程是：

```text
创建 Session
→ 上传一份完整合同
→ 等待文档解析和索引完成
→ DeepSeek Flash 查询改写
→ 指定检索模式返回 chunks
→ 使用标准 RAG prompt 生成分类回答
→ 服务端按 return_chunks 决定是否返回 chunks
→ 从 response 解析三类 NLI 标签
```

`return_chunks=true` 不会再改变模型的回答任务。它只控制结果中是否附加检索内容；模型仍然使用标准回答流程。

回答正文仍是字符串，服务端负责校验并物化正文中的编号引用；`chunks` 是独立的检索结果字段，不会被替换成 span 选择回答。

Direct 流程为：

```text
创建 Session
→ 上传一份完整合同
→ 等待文档解析完成
→ 跳过查询改写和检索
→ 读取完整解析原文
→ 按 direct_max_chars 截断
→ 使用同一套回答模型和 RAG prompt
→ 解析 NLI 标签
```

默认 `direct_max_chars=100000`。超过限制时使用确定性的前缀截断，并记录：

- 原文字符数；
- 实际上下文字符数；
- 是否截断；
- `context_overflow`；
- `direct_full_document` 或 `direct_truncated_document`。

## ContractNLI 指标

原始口径保留：

- Accuracy：有效预测中预测正确的比例；
- Weighted F1：按真实类别支持数加权的 F1；
- 每类 F1：分别统计三类标签的 F1。

当前额外输出：

- Macro F1：三类 F1 的宏平均；
- 每类 Recall；
- Confusion Matrix；
- Valid Prediction Rate：能解析成三类标签的回答比例；
- Task Success Rate：Celery/Research 任务成功比例。

无效回答不会被强行归入某个类别。它们会被排除在 Accuracy/F1 的有效预测计算之外，但会保留在总任务数、有效预测率和任务成功率中。

## LegalBench-RAG 检索评测

## 评测目标

LegalBench-RAG 是检索评测，不以回答文本的语言质量作为主要指标。每条请求带有一个或多个规范原文字符区间，评测器把 PAKTON 返回的 chunks 映射回原文，再计算字符重叠比例。

它回答的问题是：

- 检索结果找回了多少标注证据？
- 返回的文本中有多少是标注相关证据？
- 检索结果是否包含过多无关内容？

## 四个子任务和数据规模

原始数据规模和当前默认抽样如下：

| 子任务 | 完整请求数 | 完整文档数 | 默认请求数 | 权重 |
|---|---:|---:|---:|---:|
| `contractnli` | 977 | 95 | 194 | 0.25 |
| `cuad` | 4,042 | 462 | 194 | 0.25 |
| `maud` | 1,676 | 150 | 194 | 0.25 |
| `privacy_qa` | 194 | 7 | 194 | 0.25 |
| 合计 | 6,889 | 714 | 776 | 1.00 |

默认不是运行完整的 6,889 条，而是复现原始 PAKTON 的每子任务最多 194 条规则。四个子任务分别使用稳定随机种子和 shuffle 顺序，不能把 776 条请求先合并后截断。

评测 Session 中只上传抽样请求实际引用的文档。由于抽样后的文档集合可能少于完整 714 份，结果文件会同时记录完整文档规模和本次实际上传文档数。

## 检索样本结构

单条 LegalBench-RAG 样本结构如下：

```json
{
  "query": "What obligations apply after termination?",
  "snippets": [
    {
      "file_path": "contracts/example.txt",
      "span": [12540, 12980]
    }
  ],
  "tags": ["cuad"]
}
```

字段说明：

- `query`：检索问题；
- `file_path`：标注证据所在的规范原文文件；
- `span`：原文字符区间 `[start, end)`；
- `tags`：子任务名称。

PAKTON 返回 chunk 后，评测适配器按以下顺序确定原文位置：

```text
优先使用服务端 locator.character_start / character_end
→ 校验该区间内容与 chunk 完全一致
→ 若不一致，尝试确定性的原文子串定位
→ 无法定位的 chunk 不计入有效检索结果
```

## LegalBench-RAG 变体

LegalBench-RAG 只支持：

```text
vector
bm25
hybrid
```

`direct` 不参与检索评测，因为它没有“检索 chunks”，所以不能把 direct 的 Recall、Precision、F1 记成 0。若以后要比较完整文档回答质量，应另建回答质量评测，不应混入当前 LegalBench-RAG 检索分数。

## Cutoff 和请求数

默认 `top_k=64` 时，每个查询使用 `context_top_k=64`。Vector 和 BM25
分别取 100 个源候选；Hybrid 对两路候选做等权 RRF，并保留 64 个结果供
Reranker 排序，最终上下文最多 64 个 chunk。

LegalBench-RAG 会按第一个分号把原始请求拆为文档说明和实际问题，并只在
该评测适配器中追加官方强制文档搜索指令、启用
`legalbenchragr_official` 查询提示词。普通生产请求和 ContractNLI 不使用
该提示词。

最终生成：

```text
    top_1、top_4、top_16、top_32、top_64
```

这些是同一次检索结果在不同 cutoff 下的统计，不是 7 次 API 请求。一次查询只调用一次 Research API。

因此单个变体默认最多执行：

- 776 个检索请求；
- 3 种变体合计 2,328 个检索请求。

## LegalBench-RAG 指标

对每条请求，设：

- `G` 为标注证据字符集合；
- `R` 为检索结果字符集合；
- `G ∩ R` 为二者重叠字符集合。

指标为：

```text
Recall    = |G ∩ R| / |G|
Precision = |G ∩ R| / |R|
F1        = 2 × Recall × Precision / (Recall + Precision)
```

每个子任务内部按请求数归一化，每个子任务最终权重为 0.25：

```text
单条请求权重 = 0.25 / 该子任务选中请求数
```

结果会为每个 cutoff 输出：

- 总体 Recall、Precision、F1；
- `contractnli` 子集 Recall、Precision、F1；
- `cuad` 子集 Recall、Precision、F1；
- `maud` 子集 Recall、Precision、F1；
- `privacy_qa` 子集 Recall、Precision、F1。

结果同时提供明确的汇总字段：

```text
precision_at_k: 1、4、16、32、64
recall_at_k:    1、4、16、32、64
f1_at_k:        1、4、16、32、64
```

## ContractNLI G-EVAL Judge

ContractNLI 支持可选的官方 PAKTON 兼容 G-EVAL。Judge 不重新检索，而是读取已有结果中的 hypothesis、上下文和回答。

安装评测依赖：

```bash
python3 -m pip install -r "Experiments and Evaluation/Quantitative/requirements-judge.txt"
```

在线完成分类评测后执行 Judge：

```bash
python3 "Experiments and Evaluation/Quantitative/run_eval.py" \
  --benchmark contractnli \
  --variants hybrid \
  --limit 150 \
  --llm-judge
```

也可以对已有结果离线执行：

```bash
python3 "Experiments and Evaluation/Quantitative/run_judge.py" \
  --input results/pakton_eval/contractnli/hybrid.json
```

Judge 使用官方 PAKTON G-EVAL 的 9 个 criteria 原文和 DeepEval `GEval`，评分按每个样本、每个维度保存，再对每个维度求算术平均。当前 Judge 模型为 DeepSeek V4 Pro，因此属于官方设计兼容实现，不能与官方 GPT-4o 的分数直接做严格数值比较。

## 模型和服务配置

当前评测约定：

| 角色 | 模型 |
|---|---|
| 查询改写 | `deepseek-v4-flash` |
| EvidenceAgent 回答生成 | `deepseek-v4-pro` |
| ResearchAgent 问题/报告生成 | `deepseek-v4-flash` |
| ResearchAgent 结论生成 | `deepseek-v4-pro` |

对应配置位于 EvidenceAgent 配置文件的：

```yaml
models.query_extractor
models.response_generator
```

配置示例：

```yaml
models:
  query_extractor:
    API: openai
    model_id: deepseek-v4-flash
    endpoint_url: https://opencode.ai/zen/go/v1
    api_key_env: DEEPSEEK_API_KEY
  response_generator:
    API: openai
    model_id: deepseek-v4-pro
    endpoint_url: https://opencode.ai/zen/go/v1
    api_key_env: DEEPSEEK_API_KEY
```

API Key 只放在被 `.gitignore` 忽略的环境文件中，例如部署环境的 `evidence_agent.env`。不要把真实密钥写入本文档、YAML、评测结果或 Git 提交。

运行真实评测前，需要保证以下服务可用：

- PAKTON API，默认 `http://localhost:5001`；
- Celery Research worker；
- Celery Document worker；
- RabbitMQ；
- Redis；
- PostgreSQL/pgvector/pg_search。

评测脚本只通过 API 交互，不直接绕过 API 访问数据库，也不在 Celery 消息中传输文档二进制。

## 数据准备

## ContractNLI

默认情况下，脚本会从代码中配置的 URL 下载并缓存：

```text
https://huggingface.co/datasets/kiddothe2b/contract-nli/resolve/main/contract_nli_long.zip?download=true
```

默认缓存位置：

```text
Experiments and Evaluation/Quantitative/data/cache/contract_nli_long.zip
```

也可以显式指定本地压缩包：

```bash
python3 "Experiments and Evaluation/Quantitative/run_eval.py" \
  --benchmark contractnli \
  --dataset-zip /path/to/contract_nli_long.zip \
  --variants hybrid
```

压缩包必须包含：

```text
contract_nli_long.jsonl
```

脚本会校验 split、假设、标签和完整合同记录。如果压缩包是短版 `contract_nli.zip`，不会被当作严格的 `contractnli_b` 完整合同评测。

## LegalBench-RAG

LegalBench-RAG 根目录必须包含：

```text
<legalbench-root>/
└── data/
    ├── benchmarks/
    │   ├── contractnli.json
    │   ├── cuad.json
    │   ├── maud.json
    │   └── privacy_qa.json
    └── corpus/
        └── ...规范原文文件...
```

如果数据不在默认目录，可以指定：

```bash
python3 "Experiments and Evaluation/Quantitative/run_eval.py" \
  --benchmark legalbenchrag \
  --legalbench-root "/path/to/legalbenchrag" \
  --variants hybrid
```

脚本不会把四个子任务先合并后统一截断，也不会把未被抽样请求引用的文档加入 Session。

## 使用说明

以下命令均从仓库根目录执行。

## 查看帮助

```bash
python3 "Experiments and Evaluation/Quantitative/run_eval.py" --help
```

## ContractNLI smoke test

下面命令对每个变体运行 15 条请求，三类标签各 5 条：

```bash
python3 "Experiments and Evaluation/Quantitative/run_eval.py" \
  --benchmark contractnli \
  --variants vector,bm25,hybrid,direct \
  --limit 15 \
  --top-k 64 \
  --poll-timeout 600
```

输出文件：

```text
results/pakton_eval/contractnli/vector.json
results/pakton_eval/contractnli/bm25.json
results/pakton_eval/contractnli/hybrid.json
results/pakton_eval/contractnli/direct.json
```

## ContractNLI 完整消融

```bash
python3 "Experiments and Evaluation/Quantitative/run_eval.py" \
  --benchmark contractnli \
  --variants vector,bm25,hybrid,direct \
  --top-k 64 \
  --direct-max-chars 100000 \
  --poll-timeout 600
```

不要在正式运行中使用 `--limit`，否则不会得到完整的 2,091 条请求。

## 只运行一个 ContractNLI 变体

```bash
python3 "Experiments and Evaluation/Quantitative/run_eval.py" \
  --benchmark contractnli \
  --variants hybrid \
  --top-k 64
```

也保留了旧调用风格的兼容参数：

```bash
python3 "Experiments and Evaluation/Quantitative/run_eval.py" \
  --benchmark contractnli \
  --mode bm25 \
  --top-k 64
```

`--mode` 和 `--variants` 不要同时指定。

## LegalBench-RAG smoke test

下面命令每个子任务运行 5 条请求，总计最多 20 条请求：

```bash
python3 "Experiments and Evaluation/Quantitative/run_eval.py" \
  --benchmark legalbenchrag \
  --variants vector,bm25,hybrid \
  --limit-per-benchmark 5 \
  --top-k 64
```

## LegalBench-RAG 完整默认评测

```bash
python3 "Experiments and Evaluation/Quantitative/run_eval.py" \
  --benchmark legalbenchrag \
  --variants vector,bm25,hybrid \
  --top-k 64 \
  --poll-timeout 600
```

该命令默认每个子任务最多 194 条，共最多 776 条请求。`--limit` 不适用于 LegalBench-RAG；需要 smoke test 时使用 `--limit-per-benchmark`。

## 结果输出目录

可以使用 `--output` 修改结果根目录：

```bash
python3 "Experiments and Evaluation/Quantitative/run_eval.py" \
  --benchmark contractnli \
  --variants hybrid \
  --output /data/eval-results
```

脚本会按当前 benchmark 自动创建对应文件，例如：

```text
<output>/contractnli/hybrid.json
```

运行 LegalBench-RAG 时对应为：

```text
<output>/legalbenchrag/hybrid.json
```

不同变体必须使用独立文件，避免覆盖或混淆结果。

## 结果文件说明

## ContractNLI 结果

顶层结构示例：

```json
{
  "benchmark": "contractnli",
  "dataset": {
    "config": "contractnli_b",
    "split": "test",
    "contracts": 123,
    "rows": 2091
  },
  "retrieval": {
    "variant": "hybrid",
    "mode": "hybrid",
    "top_k": 10
  },
  "summary": {
    "tasks": 2091,
    "valid_predictions": 2088,
    "accuracy": 0.0,
    "weighted_f1": 0.0,
    "macro_f1": 0.0,
    "valid_prediction_rate": 0.0,
    "task_success_rate": 0.0
  },
  "records": []
}
```

上例中的数值只是格式示例，不代表实际模型结果。单条 `records` 记录包含：

- `index`、`expected`、`prediction`；
- `hypothesis`、`request_query`；
- `variant`、`retrieval_mode`、`query_rewrite`；
- `session_id`、`document_id`、`task_id`、`job_id`；
- `response`、`chunks`、`elapsed_ms`；
- `error`、`task_status`；
- Direct 的 `context_chars`、`source_document_chars`、`context_truncated`、`context_overflow` 等字段。

## LegalBench-RAG 结果

`summary` 按 cutoff 保存：

```json
{
  "summary": {
    "top_64": {
      "recall": 0.0,
      "precision": 0.0,
      "f1": 0.0,
      "queries": 776,
      "benchmarks": {
        "contractnli": {"recall": 0.0, "precision": 0.0, "f1": 0.0, "queries": 194},
        "cuad": {"recall": 0.0, "precision": 0.0, "f1": 0.0, "queries": 194},
        "maud": {"recall": 0.0, "precision": 0.0, "f1": 0.0, "queries": 194},
        "privacy_qa": {"recall": 0.0, "precision": 0.0, "f1": 0.0, "queries": 194}
      }
    }
  }
}
```

上例数值同样只是格式示例。

`dataset` 中还会记录：

- 四个子任务名称；
- 各子任务完整请求数；
- 各子任务选中请求数；
- 完整文档数和本次实际文档数；
- `limit_per_benchmark`；
- 四个子任务权重。

`records` 一条对应一个“请求 + cutoff”，所以同一个 query 会出现多个 cutoff 记录，但不会产生多次 API 请求。

## 结果解读

## ContractNLI

- 首先看 `task_success_rate`，确认服务链路是否稳定；
- 再看 `valid_prediction_rate`，确认模型输出是否能被解析为三类标签；
- 在有效预测率足够高后比较 Accuracy、Weighted F1 和 Macro F1；
- 使用 `f1_per_class`、`per_class_recall` 和 confusion matrix 判断某一类是否明显偏弱；
- `direct` 与三种检索变体的差异用于衡量“检索上下文是否帮助分类”。

如果某变体任务成功率很低，不能只根据 Accuracy/F1 判断检索质量，应先检查 API、Celery、数据库和文档索引状态。

## LegalBench-RAG

- 重点比较同一 cutoff 下三种模式的 Recall、Precision、F1；
- Recall 高说明标注证据找回较充分；
- Precision 高说明返回内容更集中；
- F1 同时反映覆盖率和噪声；
- 先看 `top_1`、`top_4`、`top_16`、`top_32`、`top_64` 的趋势，再看四个子任务是否存在明显差异；
- 不要把不同 cutoff 的记录相加，也不要把五个 cutoff 当成五倍请求量。

## 常用检查

## 检查 ContractNLI 数据规模

```bash
PYTHONPATH="Experiments and Evaluation/Quantitative" python3 - <<'PY'
from pakton_eval.benchmarks.contractnli import load_rows

rows = load_rows(cache_dir="/tmp/contractnli_cache")
contracts = {row["contract_id"] for row in rows}
assert len(rows) == 2091
assert len(contracts) == 123
print("ContractNLI:", len(contracts), "contracts /", len(rows), "requests")
PY
```

## 检查评测入口

```bash
PYTHONPATH="Experiments and Evaluation/Quantitative" \
python3 "Experiments and Evaluation/Quantitative/run_eval.py" --help
```

## 检查 EvidenceAgent 纯 Python 回归

```bash
PYTHONPATH="PAKTON Framework/EvidenceAgent/src" pytest -q --capture=no \
  "PAKTON Framework/EvidenceAgent/tests/test_pure_python.py" \
  "PAKTON Framework/EvidenceAgent/tests/test_retrieval_contract.py"
```

## 检查 API 健康状态

```bash
curl http://localhost:5001/health
```

如果返回连接拒绝，先启动 PAKTON API、两个 Celery worker、RabbitMQ、Redis 和 PostgreSQL，再运行正式评测。

## 常见错误

## 把短版 ContractNLI 当成完整任务

现象：结果合同数和请求数不是 123 和 2,091。

处理：确认使用 `contract_nli_long.zip`，并且压缩包内存在 `contract_nli_long.jsonl`。不要使用旧的 `contract_nli.zip` 作为论文口径对照。

## LegalBench-RAG 把 `--limit` 当成总请求限制

当前入口明确规定：

- ContractNLI 使用 `--limit`；
- LegalBench-RAG 使用 `--limit-per-benchmark`；
- LegalBench-RAG 默认每个子任务 194 条。

## 将 `direct` 传给 Research API

`direct` 只用于评测脚本。普通 `/evidence/` 只接受 `vector`、`bm25`、`hybrid`。Direct 评测通过独立的 `/evidence/direct/` 接口执行。

## 任务成功但预测为空

检查 `records[].response`、`records[].task_status` 和 `records[].error`。如果任务成功但 `prediction` 为 `null`，通常是回答没有出现可解析的三类标签，或者模型输出格式与当前解析规则不一致。

## LegalBench-RAG 找不到数据

确认 `--legalbench-root` 指向包含 `data/benchmarks` 和 `data/corpus` 的目录，而不是只指向仓库的 `legalbenchrag` Python 包目录。

## 文档索引失败

检查文档任务状态、解析产物、PostgreSQL 连接和 Celery Document worker。评测脚本不会把索引失败静默计为正确或错误预测，而是记录任务错误。

## 与 legacy 评测脚本的区别

原始脚本仍保留在原目录中，主要用于历史结果和实现对照：

```text
Experiments and Evaluation/Quantitative/
├── Classification Performance - ContractNLI/experimentsLibrary/experimentsScript.py
└── RAG Performance - LegalBenchRAG/legalbenchrag/legalbenchrag/benchmark.py
```

当前统一入口是：

```text
Experiments and Evaluation/Quantitative/run_eval.py
```

主要差异：

| 项目 | legacy 脚本 | 当前统一入口 |
|---|---|---|
| 编排 | 旧多智能体/旧接口 | 直接调用重构后的 PAKTON API |
| ContractNLI 数据 | 可能使用旧 dataset script 或短版数据 | 固定 `contract_nli_long.zip`、`contractnli_b`、`test` |
| 检索 | 旧实验实现 | `vector`、`bm25`、`hybrid` 正式链路 |
| 关键词检索 | 旧实现可能为内存索引 | PostgreSQL pg_search BM25 |
| 混合检索 | 旧框架组合器 | pgvector + pg_search + RRF |
| Session | 不一定有当前隔离语义 | 每个变体独立 Session |
| ContractNLI 消融 | 没有统一 direct 基线 | `vector`、`bm25`、`hybrid`、`direct` |
| LegalBench 抽样 | legacy 逻辑和当前入口分开 | 四子任务独立最多 194 条 |
| 结果目录 | 旧脚本自己的结果结构 | 每个 benchmark/variant 独立 JSON |

因此，论文历史结果和当前重构结果可以并列参考，但必须同时记录脚本版本、数据文件、模型配置和变体，不能只比较一个总分数字。

## 可选 ResearchAgent Loop 评测（独立工作流）

当前统一入口的 ContractNLI 和 LegalBench-RAG **保持 canonical one-shot 语义不变**。它们继续分别调用一次 `/evidence/`（或 ContractNLI 的 `direct` 调用 `/evidence/direct/`）并保留现有 `response`、`chunks`、请求数和指标口径：

- ContractNLI 每个 hypothesis 仍是一个 one-shot 分类请求；Loop turn 不会增加 ContractNLI 分母，也不会产生额外标签 cutoff。
- LegalBench-RAG 每个 query 仍只有一次检索请求；`top_1` 到 `top_64` 仍是同一份 ranked chunks 的统计 cutoff，不是 Loop turn，也不会因 Loop 追加新的 cutoff 记录。
- 现有评测 runner 默认不会调用 ResearchAgent；不需要任何新 API 字段即可运行已有评测。

如果服务端提供了独立的 ResearchAgent Loop 合同，可以通过评测 client 的 `PaktonClient.research_agent(...)` 显式运行一次独立工作流。该方法走 `/research/`，返回 `TaskResult`，并将 Loop 专用数据放在独立字段：

```python
from pakton_eval import PaktonClient

client = PaktonClient("http://localhost:5001")
try:
    result = client.research_agent(
        "Analyze the termination obligations.",
        user_context="A contract corpus has already been indexed.",
        user_instructions="Keep the analysis evidence-grounded.",
        session_id="session-id",       # required by a retrieval-aware Loop API
        max_num_turns=3,
        search_config={"mode": "hybrid", "top_k": 10},
    )
finally:
    client.close()
```

`result.response` 和 `result.chunks` 表示服务端最终结果，保持与 API 最终响应的语义；它们不会把每轮 chunks 自动拼接进去。Loop 诊断信息分别位于：

- `result.workflow`：通常为 `research_loop`；无 Loop trace 时为 `research_agent`；
- `result.report`、`result.conclusion`：服务端提供时的报告和结论；
- `result.loop`：最大轮数、实际轮数、停止原因等 Loop metadata；
- `result.turns`：每轮 query/response/evidence/tool metadata 的原始 trace；
- `result.loop_supported`：服务端是否实际返回了 Loop trace；
- `result.thread_id`：服务端返回的线程标识（若有）。

`PaktonClient.research(...)` 不会改变：它始终产生 `workflow="one_shot"` 的 `TaskResult`，并且不会填充 Loop 字段。Loop 的每轮检索结果只能作为独立 trajectory/turn 指标分析；不能直接合并为 LegalBench canonical top-k，也不能把每轮当作额外 LegalBench query 或 cutoff。当前仓库不提供把 Loop 结果混入 `run_eval.py` 的开关。

### API 合同和结果语义

ResearchAgent Loop 使用 `/research/`，请求字段为 `userQuery`、`userContext`、`userInstructions`，并可附带 `session_id`、`max_num_turns`、`search_config` 和 `agent_config`。只有服务端实际返回 `loop` 或 `turns` 时，结果才标记为 Loop trace；不会把单次调用伪装成多轮结果。

## 当前限制

- 当前统一入口只覆盖 ContractNLI 分类和 LegalBench-RAG 检索；
- LegalBench-RAG 的 `direct` 不适用于当前检索指标；
- Direct 使用固定前缀截断，超长文档不等同于无限上下文完整基线；
- 当前评测依赖真实 PAKTON API、Celery、RabbitMQ、Redis、PostgreSQL 和文档解析服务；
- 当前样本和文档为英文法律文本；
- 结果文件中的数值必须以实际运行结果为准，文档中的 JSON 数值仅为格式示例。
