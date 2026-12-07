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
- **生产级多 Agent 护栏（6 大经典坑全拦截）**：
  - **按角色最小权限工具白名单（`AGENT_TOOL_POLICY`）**：`Planner`/`Writer` 零工具、`Researcher` 只读绑定品牌、`gap_researcher` 仅限 `search_brand_facts`、`Fact-Checker` 仅限红线核验并执行独立盲审；
  - **双轨回环路由 + 防振荡双熔断**：缺证据走 `gap_researcher -> synthesize_evidence -> writer` 补查，红线/风格走 `writer` 定点修订；同时内置**停滞熔断（`stagnation_detected`）**与**预算熔断（`budget_exceeded`）**杜绝无限死循环烧钱；
  - **并行容错与确定性引用合并**：单个 `Send()` 分节取证异常隔离到 `research_errors` 不拖垮兄弟分支，合并前按 `(section_id, chunk_id)` 确定性排序，杜绝引用号 `[E1]` 乱序漂移；
  - **结构化输出校验重试（`complete_structured`）**与 **全链路节点 Trace 账本（`agent_traces`）**。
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

### 运行全量自动化测试（24/24）
```bash
pytest -v
```
覆盖：精确编号防误引、跨品牌越权拦截、MCP 2.x 工具注册、可插拔只读 Remote MCP 适配器（离线 `MockTransport` 双协议与写工具阻断）、按角色工具 RBAC、停滞熔断、预算熔断、双轨 `gap_researcher` 补查、并行局部故障隔离与确定性合并、结构化输出重试与富对象归一化、全链路 `agent_traces`、分层双时态记忆（Core/Archival 相关性召回 + `valid_from/valid_until` + `NOOP` + 软删墓碑键释放）、`Decimal` 价格版本快照、LangGraph HITL 断点恢复与 FastAPI SSE 全链路。

### 运行 12 项 v1 vs v2 A/B 基准评测
```bash
python -m eval.run_eval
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
│   ├── llm.py                     # OpenAI 兼容异步网关 + 高保真离线 Mock 引擎
│   ├── mcp_kb/                    # MCP 知识库服务端 + 精确编号 Retrieval Guard + Scope Guard
│   ├── memory/                    # 语义冲突覆盖长期记忆（ADD / UPDATE / INVALIDATE）
│   ├── agents/                    # v1 ReAct 基线 + v2 LangGraph StateGraph
│   └── api/                       # FastAPI SSE、HITL 恢复、记忆 CRUD 与评测接口
├── frontend/                      # 零构建现代暗色 Web Studio 演示前端
├── eval/                          # 12 项基准与对抗样本评测集及自动报告生成器
└── tests/                         # 6 组核心单元与端到端集成测试
```
