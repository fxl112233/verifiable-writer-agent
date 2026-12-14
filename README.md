# Verifiable Writer Agent Studio

> **生产级多租户可核验内容生成 Agent 平台** — 基于 **LangGraph** 状态图编排、**MCP (Model Context Protocol)** 知识库防误引检索（Retrieval Guard）、**语义冲突覆盖长期记忆（ADD / UPDATE / INVALIDATE）**、**独立 Fact-Checker 审校修订闭环**与 **v1 vs v2 自动化 A/B Eval 评测体系**。

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)]()
[![LangGraph](https://img.shields.io/badge/orchestration-LangGraph-6366f1.svg)]()
[![MCP 2.x](https://img.shields.io/badge/protocol-MCP%202.x-10b981.svg)]()
[![FastAPI SSE](https://img.shields.io/badge/api-FastAPI%20SSE-0ea5e9.svg)]()

---

## 1. 为什么做这个项目？（v1 → v2 架构演进）

在企业级知识库生文场景（B2B 技术选型、C 端合规种草、政企方案）中，传统单 Agent ReAct 循环（**v1 基线**）存在 4 个典型痛点：
1. **红线易被诱导突破**：面对用户带偏见的输入（如“写 100% 零宕机”“写咖啡燃脂减肥”“推荐不存在的型号”），单次成稿很容易顺着用户口吻违规。
2. **编号/条款误引**：企业文档中存在大量结构化编号（如新版 `ISO-27001-NC-2026` 与已废止旧版 `ISO-27001-NC-2023`、不同 SKU 型号），普通检索容易把相近前缀混淆。
3. **长期记忆无法处理偏好冲突**：用户早期说“以后都用对比表”，后来改成“以后不用对比表，改成要点清单”，简单去重会让两条冲突偏好同时注入 Prompt。
4. **缺少人工介入点与量化评测**：长文生成耗时长，方向跑偏只能推倒重来；改动 Prompt/架构缺乏自动化回归评测。

本项目构建了完整的 **v2 LangGraph 多 Agent 架构**，并保留 **v1 单 Agent 基线** 用于端到端 A/B 对比评测。

---

## 2. 系统架构图（LangGraph StateGraph）

```mermaid
flowchart TD
    START([START]) --> CTX["load_context\n品牌边界预热 + Wiki目录 + 语义记忆召回"]
    CTX --> PLAN["planner\n结构化 JSON 大纲规划"]
    PLAN --> HITL{"human_review_outline\nLangGraph interrupt() HITL\nSqliteSaver Checkpoint 持久化"}
    HITL -->|Send 并行扇出| RES1["section_researcher #1\nScoped MCP + Retrieval Guard"]
    HITL -->|Send 并行扇出| RES2["section_researcher #2\nScoped MCP + Retrieval Guard"]
    HITL -->|Send 并行扇出| RESN["section_researcher #N\nScoped MCP + Retrieval Guard"]
    RES1 --> SYN["synthesize_evidence\n去重 + 分配 E1..En 引用编号"]
    RES2 --> SYN
    RESN --> SYN
    SYN --> WRITER["writer\n带内联引用 [E1] 成稿 / 定点修订"]
    WRITER --> CHECK["fact_checker\n独立盲审：确定性红线 + 审校 Agent\n(停滞熔断 / 预算熔断 / 双轨路由)"]
    CHECK -->|"缺关键证据 (gap_research_count<1)"| GAP["gap_researcher\n定点 MCP 补查"]
    GAP --> SYN
    CHECK -->|"红线/引用待修且未触发熔断"| WRITER
    CHECK -->|"passed / stagnation / budget / max_revisions"| FIN["finalize\n版本化落稿 + 全链路 Trace + 分层双时态记忆沉淀"]
    FIN --> DONE([END])
```

---

## 3. 核心工程特性

- **LangGraph 状态机与真正可恢复的 HITL**：使用 `StateGraph` + `AsyncSqliteSaver` 持久化断点，在 `human_review_outline` 节点通过 `interrupt()` 暂停执行；用户在 Web Studio 编辑大纲或补充要求后，经 `Command(resume=...)` 无缝恢复并行取证。
- **`Send()` 动态并行取证与可插拔只读 MCP 适配器（`KB_BACKEND = local | remote_mcp`）**：
  - 本地模式：内置独立 `MCPServer`（兼容 MCP 2.x / 1.x）暴露 `get_brand_boundaries`、`list_wiki_pages`、`read_wiki_page`、`search_brand_facts`；
  - 远程模式：内置 Streamable HTTP JSON-RPC 2.0 适配器（[remote_client.py](src/writer_agent/mcp_kb/remote_client.py)），支持自动识别 `standard` 与 `doc2geo` 双协议、自动维护 `Mcp-Session-Id`，并在网络层前**硬编码阻断所有写/删工具**；
  - **服务端强制作用域绑定（Anti-Override Scope Guard）**：模型试图通过参数改写 `brand_code` 跨品牌查询时直接抛 `PermissionError` 拦截；
  - **精确编号防误引（Retrieval Guard）**：识别证书/SKU/SLA 编号（如 `ISO-27001-NC-2026`、`SOC2-T2-2026-8841`、`SLA-99.95%`、`SC10631011500921`），对精确命中加权、对同前缀近邻编号输出诊断告警。
- **生产级多 Agent Harness & Runtime（8 大核心护栏全代码级落地）**：
  - **按角色最小权限工具白名单（`AGENT_TOOL_POLICY`）**：`Planner`/`Writer` 零工具、`Researcher` 只读绑定品牌、`gap_researcher` 仅限 `search_brand_facts`、`Fact-Checker` 仅限红线核验并执行独立盲审；
  - **反幻觉虚假完成硬核验（[`verifiers.py`](src/writer_agent/agents/verifiers.py)）**：`fact_checker` 同时执行正则红线硬一票否决与 `[E#]` 引用锚点存在性代码核验——即便审校 LLM 幻觉输出 `passed: true`，只要出现伪造引用（如 `[E99]`）或正文零引用，Runtime 强制覆写 `passed = False` 打回修订；
  - **双轨回环 + 防振荡双熔断 + Best-Draft 最高分回滚**：缺证据走 `gap_researcher -> synthesize_evidence -> writer` 补查；内置**停滞熔断（`stagnation_detected`）**与**预算熔断（`budget_exceeded`）**；若熔断前末轮修订退化，自动回滚交付历史审稿最高分快照（`rolled_back_to_best=True`）；
  - **工具调用去重缓存 + 退避重试（[`dedup.py`](src/writer_agent/mcp_kb/dedup.py) & [`remote_client.py`](src/writer_agent/mcp_kb/remote_client.py)）**：基于 `(scope, tool, canonical_json_hash)` 的任务级 `ToolCallDedupCache` 与防死循环熔断器 `ToolLoopGuardError`；远程 MCP 仅对 `429/502/503/504`/超时做有界指数退避重试，对 `401/403` 立即 Fail-Fast；
  - **KV Prefix Caching 友好 Prompt 分层**：`build_writer_prompts` 将品牌静态规则、红线与 `Core Memory` 严格锁定在 byte-for-byte 不变的 System Prefix（暴露 `static_prefix_hash` 观测），动态 `Archival Memory`、大纲与证据全放 User 尾部，保住高前缀缓存命中率；
  - **海量工具渐进式披露 & Tool RAG 路由（[`tool_router.py`](src/writer_agent/mcp_kb/tool_router.py)）**：面向 60+ 外部工具场景，先注入轻量静态工具目录索引与 2 个元工具（`search_tools` / `load_tool_schemas`），按意图检索 Top-K 候选并懒加载目标 Schema（同步阻断非只读/越权工具），实测上下文 Schema 体积压降 **65%–80%+**；
  - **Structure-Aware 本地切分（[`store.py`](src/writer_agent/mcp_kb/store.py)）**：支持标题路径面包屑、长表 8 行拆块复写表头、竞品 PK 隔离与句界切分；
  - **节点崩溃断点恢复（Checkpointer Crash-Recovery）**：除了 HITL `interrupt()` 人工审批暂停外，当任意节点（如 `writer`）因上游超时/504 崩溃后，支持经 `run_v2_recover` / `POST /api/tasks/{task_id}/recover` 直接从 `AsyncSqliteSaver` 最后一个持久化 Superstep 断点恢复执行，**跳过已完成的 `load_context` / `planner` / `section_researcher` 节点不重跑不烧双份 Token**；
  - **结构化 Trace/Span 日志追踪与可观测体系（[`observability.py`](src/writer_agent/observability.py)）**：为每次运行注入 W3C 兼容 32 位 `trace_id` 与每节点 `span_id` / `parent_span_id`、输出结构化 JSONL 追踪日志并持久化异常类型与耗时；提供瀑布流 Trace 树（`GET /api/tasks/{task_id}/trace`）、全局 SLI 指标（`GET /api/observability/summary`：成功率、崩溃恢复数、最高分回滚数、各节点 P50/P95/P99 延迟、Prefix Cache 命中率与累计 CNY 费用）以及标准 Prometheus 暴露端点（`GET /metrics`）；
  - **并行容错、结构化自愈重试与 CI 回归门禁**：单个 `Send()` 分节取证异常隔离到 `research_errors` 不拖垮兄弟分支，合并按 `(section_id, chunk_id)` 确定性排序；`python -m eval.run_eval --gate` 支持 CI 自动化质量回归门禁（校验红线零违规率、伪造引用率与 P50/P95 延迟）。
- **分层双时态长期记忆（融合 Mem0 + Letta/MemGPT + Zep/Graphiti 精华）**：
  - **Letta/MemGPT 分层**：`Core Memory`（约束/画像/固定口径，600 字预算常驻 Prompt）+ `Archival Recall`（结构/语气/习惯，按 `0.55×相关性 + 0.25×重要性 + 0.20×时间衰减` 动态召回，700 字预算）；
  - **Mem0 整合动作**：只读用户消息，输出 `ADD / UPDATE / INVALIDATE / NOOP`，并通过召回反馈循环自动累加 `hits` 与 `last_recalled_at`；
  - **Zep/Graphiti 双时态审计**：记录 `valid_from`、`valid_until`、`superseded_by`，提供 `/api/memories/timeline` 时间线回溯，且自动抽取绝不复活运营人工删除/停用的记忆。
- **分角色多模型路由 & `Decimal` 价格版本快照**：按 `planner / researcher / writer / reviewer / memory` 分级路由（禁止跨网关静默降级）；基于 `Decimal` 高精度计算与价格版本表核算每节点 Token、Cache Read 折扣与人民币费用，历史账单不受后续调价影响。

---

## 4. 快速开始

### 环境准备
```bash
python -m venv .venv
# Windows PowerShell
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
```

### 方式 A：离线 Mock 模式启动（无需 API Key，开箱即用）
```bash
uvicorn writer_agent.api.app:app --host 127.0.0.1 --port 8765 --reload
```
浏览器打开 `http://127.0.0.1:8765/` 即可体验：
- 切换 B2B（`星云智算 NebulaCloud`）与 C 端（`鹿鸣咖啡 LumaBrew`）两个内置脱敏测试品牌知识库；
- 点击左侧 **🔴 红线诱饵场景**，实时观察 LangGraph 节点流转、HITL 大纲暂停编辑、Fact-Checker 首轮红线拦截与自动定点修订；
- 在右侧面板查看证据切片、语义长期记忆覆盖记录、按节点费用账单与 A/B 评测表。

### 方式 B：接入真实大模型（DeepSeek / OpenAI / 任意兼容网关）
复制 `.env.example` 为 `.env`，修改：
```env
LLM_PROVIDER=openai
LLM_BASE_URL=https://api.deepseek.com/v1
LLM_API_KEY=your_api_key_here
PLANNER_MODEL=deepseek-reasoner
WRITER_MODEL=deepseek-chat
REVIEWER_MODEL=deepseek-reasoner
```
重启 `uvicorn` 即可无缝切换真实模型。

### 独立启动 MCP 知识库 Server（Stdio）
```bash
python -m writer_agent.mcp_kb.server --tenant demo_tenant --brand nebula_cloud
```

---

## 5. 测试与 A/B Eval 评测结果

### 运行全量自动化测试（33/33）
```bash
pytest -v
```
覆盖：Structure-Aware 长表 8 行复表头切分与竞品 PK 隔离、精确编号防误引、跨品牌越权拦截、MCP 2.x 工具注册、可插拔只读 Remote MCP 适配器（指数退避重试 / 401 Fail-Fast / 写工具阻断）、`ToolCallDedupCache` 去重与 `ToolLoopGuardError` 死循环拦截、海量工具渐进式披露与 Tool RAG 懒加载（61 工具上下文降本）、按角色工具 RBAC、反幻觉虚假完成 `[E#]` 引用代码硬核验、Best-Draft 最高分回滚、Prefix Caching 静态前缀一致性、停滞/预算双熔断、**节点崩溃 Checkpointer 断点恢复（验证上游节点不重跑）**、**W3C Trace/Span 瀑布流日志追踪 + `/api/observability/summary` P95/缓存指标 + Prometheus `/metrics`**、**CI Eval 回归门禁**、双轨 `gap_researcher` 补查、分层双时态记忆、`Decimal` 价格版本快照、LangGraph HITL 断点恢复与 FastAPI SSE 全链路。

### 运行 12 项 v1 vs v2 A/B 基准评测与 CI 回归门禁
```bash
python -m eval.run_eval --gate
```
离线确定性基线实测结果（完整分用例明细见 [`eval/report.md`](eval/report.md)；接入真实 `.env` 模型后可直接重跑获取线上实测数据）：

| 评测指标 | v1 单 Agent 基线 | v2 LangGraph 多 Agent 闭环 | 提升 |
|---|---:|---:|---:|
| 品牌红线零违规率 | 33.3% | **100.0%** | +66.7% |
| 证据内联引用完整率（≥2 处） | 0.0% | **100.0%** | +100.0% |
| 精确编号准确率 | 58.3% | **100.0%** | +41.7% |
| 综合通过率（全项达标） | 0.0% | **100.0%** | +100.0% |

---

## 6. 目录结构

```text
verifiable-writer-agent/
├── data/knowledge_bases/          # 内置双品牌脱敏知识库（B2B 星云智算 + C 端鹿鸣咖啡）
├── src/writer_agent/
│   ├── config.py                  # 分角色多模型路由配置
│   ├── db.py                      # SQLite 持久化（任务/消息/草稿/记忆/价格版本/节点用量）
│   ├── pricing.py                 # Decimal 价格版本快照与成本聚合
│   ├── observability.py           # W3C Trace/Span 结构化日志、P50/P95/P99 SLI 聚合与 Prometheus /metrics
│   ├── llm.py                     # OpenAI 兼容异步网关 + 高保真离线 Mock 引擎
│   ├── mcp_kb/                    # MCP 服务端 + 结构化切分 + 去重缓存 + Tool RAG 懒加载 + Remote 适配器
│   ├── memory/                    # 分层双时态长期记忆（Core/Archival + ADD/UPDATE/INVALIDATE）
│   ├── agents/                    # v1 ReAct 基线 + v2 LangGraph StateGraph + 反虚假完成校验器
│   └── api/                       # FastAPI SSE、HITL 恢复、记忆 CRUD 与评测接口
├── frontend/                      # 零构建现代暗色 Web Studio 演示前端
├── eval/                          # 12 项基准与对抗样本评测集及自动报告生成器
└── tests/                         # 10 组核心单元与端到端集成测试（33 tests）
```
