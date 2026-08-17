# PAKTON Framework 测试指南

三个 Agent 包（`EvidenceAgent` / `ResearchAgent` / `Orchestrator`）互相依赖
（ResearchAgent 与 Orchestrator 在导入期引用 `EvidenceAgent`），`API.core` 的
分词器也被 `EvidenceAgent` 的 BM25 检索复用。因此**测试必须在一个能同时导入
全部包的环境中运行**。

## 一键命令

```bash
cd "PAKTON Framework"
./run-tests.sh            # 直接跑（包已在环境里/已可导入）
./run-tests.sh --install  # 先 editable 安装三个包（--no-deps），再跑
```

脚本做的事情：

1. `--install` 时 `pip install --no-deps -e` 三个包（运行期依赖已由
   `API/requirements.txt` 覆盖，`--no-deps` 避免重复解析重依赖）；
2. 导出 `PYTHONPATH`：Framework 根目录（使 `API.core` 等可导入）+
   三个包的 `src` 目录；
3. 跑三套件：`EvidenceAgent/tests`、`ResearchAgent/tests`、`Orchestrator/tests`；
4. 跑 API 单元模块（`test_direct_context` / `test_chunker_boundaries` /
   `test_research_helpers`），排除两个需要在线服务的 live 集成脚本
   （`test_api_calls.py`、`test_query_sse.py`）。

## 独立套件命令

```bash
cd "PAKTON Framework"
export PYTHONPATH="$PWD:$PWD/EvidenceAgent/src:$PWD/ResearchAgent/src:$PWD/Orchestrator/src"
python -m pytest EvidenceAgent/tests
python -m pytest ResearchAgent/tests
python -m pytest Orchestrator/tests
```

## 说明

- `pytest.ini` 定义了默认 `testpaths` 与排除规则；直接 `pytest` 即可按同一套
  范围收集。
- 运行依赖（`jieba`、lextrace 等）需要已安装；缺失时 BM25 分词等路径会按
  严格模式报错（设计如此，失败要大声而不是静默返回空结果）。
