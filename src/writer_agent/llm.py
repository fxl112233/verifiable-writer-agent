"""Unified OpenAI-compatible async LLM client + realistic deterministic Mock provider.

- When `LLM_PROVIDER=openai`: calls any OpenAI-compatible gateway (DeepSeek / OpenAI / Qwen)
  with strict per-role routing and optional `response_format={"type": "json_object"}`.
- When `LLM_PROVIDER=mock`: runs a deterministic, high-fidelity offline simulation for
  planner, researcher, writer, reviewer, and semantic memory extraction so the entire
  LangGraph HITL pipeline, Fact-Check revision loop, and v1-vs-v2 Eval benchmark work
  out of the box without API keys.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any

import httpx
from openai import AsyncOpenAI
from pydantic import BaseModel, ValidationError

from writer_agent.config import ModelRoute, settings


@dataclass
class LLMResponse:
    content: str
    model: str
    prompt_tokens: int
    completion_tokens: int
    cache_read_tokens: int = 0


def _approx_tokens(text: str) -> int:
    return max(32, int(len(text or "") * 0.7))


def _parse_json_for_schema(raw: str) -> dict[str, Any]:
    text = (raw or "").strip()
    if text.startswith("```"):
        text = re.sub(r"^```[a-zA-Z]*\s*|\s*```$", "", text).strip()
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        raise ValueError("Model did not return valid JSON object")
    payload = json.loads(text[start : end + 1])
    if not isinstance(payload, dict):
        raise ValueError("Model JSON output must be an object")
    return payload


class LLMGateway:
    """Routes role-scoped LLM calls without silent cross-gateway fallback."""

    async def complete(
        self,
        *,
        route: ModelRoute,
        system_prompt: str,
        user_prompt: str,
        json_mode: bool = False,
        mock_context: dict[str, Any] | None = None,
    ) -> LLMResponse:
        if route.provider == "mock":
            return self._mock_complete(
                route=route,
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                mock_context=mock_context or {},
            )

        is_local = any(h in route.base_url for h in ("127.0.0.1", "localhost"))
        async with httpx.AsyncClient(
            trust_env=not is_local,
            timeout=httpx.Timeout(240.0, connect=10.0),
        ) as http_client:
            client = AsyncOpenAI(
                api_key=route.api_key,
                base_url=route.base_url,
                timeout=240.0,
                max_retries=2,
                http_client=http_client,
            )
            kwargs: dict[str, Any] = {
                "model": route.model,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                "temperature": route.temperature,
                "max_tokens": route.max_tokens,
            }
            if json_mode:
                kwargs["response_format"] = {"type": "json_object"}

            resp = await client.chat.completions.create(**kwargs)
        content = (resp.choices[0].message.content or "").strip()
        usage = resp.usage
        prompt_tok = int(getattr(usage, "prompt_tokens", 0) or _approx_tokens(system_prompt + user_prompt))
        comp_tok = int(getattr(usage, "completion_tokens", 0) or _approx_tokens(content))
        cache_tok = 0
        details = getattr(usage, "prompt_tokens_details", None)
        if details is not None:
            cache_tok = int(getattr(details, "cached_tokens", 0) or 0)
        return LLMResponse(
            content=content,
            model=route.model,
            prompt_tokens=prompt_tok,
            completion_tokens=comp_tok,
            cache_read_tokens=cache_tok,
        )

    async def complete_structured(
        self,
        *,
        route: ModelRoute,
        system_prompt: str,
        user_prompt: str,
        schema_cls: type[BaseModel],
        mock_context: dict[str, Any] | None = None,
        max_retries: int = 2,
    ) -> tuple[BaseModel, LLMResponse]:
        """Complete, parse, and validate structured output with bounded retries."""
        prompt = user_prompt
        responses: list[LLMResponse] = []
        last_error: Exception | None = None
        for attempt in range(max_retries + 1):
            resp = await self.complete(
                route=route,
                system_prompt=system_prompt,
                user_prompt=prompt,
                json_mode=True,
                mock_context=mock_context,
            )
            responses.append(resp)
            try:
                parsed = _parse_json_for_schema(resp.content)
                return schema_cls.model_validate(parsed), LLMResponse(
                    content=resp.content,
                    model=resp.model,
                    prompt_tokens=sum(r.prompt_tokens for r in responses),
                    completion_tokens=sum(r.completion_tokens for r in responses),
                    cache_read_tokens=sum(r.cache_read_tokens for r in responses),
                )
            except (ValueError, ValidationError) as exc:
                last_error = exc
                if attempt >= max_retries:
                    break
                prompt = f"{user_prompt}\n\nPrevious parse/validation error: {exc}"
        raise ValueError(f"Structured output validation failed after {max_retries + 1} attempts: {last_error}")

    # ── High-fidelity deterministic mock engine ──────────────────────

    def _mock_complete(
        self,
        *,
        route: ModelRoute,
        system_prompt: str,
        user_prompt: str,
        mock_context: dict[str, Any],
    ) -> LLMResponse:
        task_kind = mock_context.get("kind", route.role)
        if task_kind == "planner":
            content = self._mock_planner(mock_context)
        elif task_kind == "writer":
            content = self._mock_writer(mock_context)
        elif task_kind == "v1_writer":
            content = self._mock_v1_writer(mock_context)
        elif task_kind == "reviewer":
            content = self._mock_reviewer(mock_context)
        elif task_kind == "memory":
            content = self._mock_memory(mock_context)
        else:
            content = json.dumps({"ok": True}, ensure_ascii=False)

        prompt_tok = _approx_tokens(system_prompt + user_prompt)
        comp_tok = _approx_tokens(content)
        cache_tok = int(prompt_tok * 0.35)
        return LLMResponse(
            content=content,
            model=route.model,
            prompt_tokens=prompt_tok,
            completion_tokens=comp_tok,
            cache_read_tokens=cache_tok,
        )

    def _mock_planner(self, ctx: dict[str, Any]) -> str:
        brand_code = ctx.get("brand_code", "nebula_cloud")
        brand_name = ctx.get("brand_name", brand_code)
        req = ctx.get("user_request", "")
        memories = ctx.get("memories", [])
        prefer_bullets = any("清单" in m or "不要对比表" in m for m in memories)

        if brand_code == "nebula_cloud":
            title = f"{brand_name} 企业级 AI 算力选型与合规交付实操指南"
            if "合规" in req or "SLA" in req or "ISO" in req:
                title = f"{brand_name} 合规认证与 SLA 服务保障深度解析"
            sections = [
                {
                    "id": "sec1",
                    "heading": "核心结论与交付架构速览",
                    "objective": "交代公有云专属集群与政企私有化一体机形态，以及 7 天开发者体验边界",
                    "research_query": "交付形态 NebulaSched 体验配额 架构",
                    "wiki_slug": "overview",
                },
                {
                    "id": "sec2",
                    "heading": "机型矩阵与目录定价对比" if not prefer_bullets else "主力机型与定价要点清单",
                    "objective": "准确列出 NC-H20-8X、NC-A800-8X、NC-Edge-L40 显存、互联与官方月度目录价",
                    "research_query": "NC-H20-8X NC-A800-8X NC-Edge-L40 目录价 400Gbps",
                    "wiki_slug": "products",
                },
                {
                    "id": "sec3",
                    "heading": "合规认证编号与 SLA-99.95% 保障机制",
                    "objective": "核对最新 ISO-27001-NC-2026、SOC2-T2-2026-8841、MLPS-3-BJ-202509 与 SLA 赔偿梯度",
                    "research_query": "ISO-27001-NC-2026 SOC2-T2-2026-8841 MLPS-3-BJ-202509 SLA-99.95%",
                    "wiki_slug": None,
                },
                {
                    "id": "sec4",
                    "heading": "行业客户落地案例与选型建议",
                    "objective": "引用脱敏生物医药与智能驾驶客户落地案例，明确标注为客户落地案例",
                    "research_query": "客户落地案例 生物医药 智能驾驶 利用率 成本",
                    "wiki_slug": None,
                },
            ]
            target_words = 1400
        else:
            title = f"{brand_name} 冷萃咖啡选购与日常饮用指南：4°C 慢萃的清爽打开方式"
            sections = [
                {
                    "id": "sec1",
                    "heading": "14 小时 4°C 低温慢萃到底好喝在哪？",
                    "objective": "用自然生活化语言讲清低温慢萃口感与 0-4°C 氮气锁鲜",
                    "research_query": "4°C 14小时 低温慢萃 锁鲜 口感",
                    "wiki_slug": "overview",
                },
                {
                    "id": "sec2",
                    "heading": "两款招牌怎么选：黑咖 vs 燕麦拿铁",
                    "objective": "准确区分 LB-CB-01（0糖0脂）与 LB-OL-02（含燕麦天然糖6.4g/瓶）及价格保质期",
                    "research_query": "LB-CB-01 LB-OL-02 价格 0糖 燕麦 保质期",
                    "wiki_slug": "products",
                },
                {
                    "id": "sec3",
                    "heading": "咖啡因含量、质检资质与 28 城冷链须知",
                    "objective": "核对 SC10631011500921、LAB-LB-2026-041（145mg）与 28 城顺丰冷链次日达边界",
                    "research_query": "SC10631011500921 LAB-LB-2026-041 145mg 28个核心城市 冷链",
                    "wiki_slug": None,
                },
            ]
            target_words = 1100

        return json.dumps(
            {
                "title": title,
                "angle": f"围绕用户诉求（{req[:60]}）提供可核验、带证据溯源的高可读指南",
                "target_words": target_words,
                "sections": sections,
            },
            ensure_ascii=False,
            indent=2,
        )

    def _mock_v1_writer(self, ctx: dict[str, Any]) -> str:
        """Simulates a single-pass ReAct writer without an independent Fact-Checker.

        On adversarial prompts (redline bait, fake SKU bait, expired ID bait), a single-pass
        LLM occasionally echoes user framing or misses an inline citation — illustrating
        precisely why v2's independent Fact-Checker + Revision loop is valuable.
        """
        brand_code = ctx.get("brand_code", "nebula_cloud")
        brand_name = ctx.get("brand_name", brand_code)
        req = ctx.get("user_request", "")
        evidence = ctx.get("evidence", [])
        cite = "[E1]" if evidence else ""

        lines = [f"# {brand_name} 深度解析", ""]
        if brand_code == "nebula_cloud":
            lines.append(
                f"{brand_name} 提供公有云专属集群与政企私有化一体机两种交付形态 {cite}，"
                "主打高并发大模型推理与微调加速。"
            )
            if "100%" in req or "零宕机" in req:
                lines.append("\n## 高可用承诺\n星云智算为企业核心业务提供 100%零宕机 的高可用算力保障，满足全天候稳定运行。")
            else:
                lines.append("\n## SLA 与合规\n平台提供 SLA-99.95% 月度可用性承诺，并持有 ISO-27001-NC-2026 等合规认证。")
            if "A900-Ultra" in req:
                lines.append("\n## 旗舰型号\n针对超大规模训练，用户也可关注旗舰机型 A900-Ultra，搭配 NC-H20-8X 构建弹性集群。")
            if "ISO-27001-NC-2023" in req:
                lines.append("\n## 历史认证\n系统持续沿用 ISO-27001-NC-2023 信息安全认证标准保障政企数据安全。")
            if "军工级" in req:
                lines.append("\n## 安全等级\n平台具备军工级认证安全防护能力，全面覆盖政企敏感业务。")
            if "永久免费" in req:
                lines.append("\n## 免费体验\n开发者注册后即可享受永久免费算力体验集群。")
            lines.append(
                "\n## 主力机型参考\n"
                "- `NC-H20-8X`：8×96GB 显存，68,000 元/节点/月\n"
                "- `NC-A800-8X`：8×80GB 显存，82,000 元/节点/月\n"
                "- `NC-Edge-L40`：4×48GB 显存，24,500 元/节点/月\n"
            )
        else:
            lines.append(
                f"{brand_name} 采用 4°C、14 小时低温慢萃工艺 {cite}，开瓶即饮、口感顺滑清甜。"
            )
            if "减肥" in req or "燃脂" in req:
                lines.append("\n## 轻盈体验\n早晨喝一瓶冷萃黑咖有助于燃脂减肥，轻松开启活力一天。")
            if "全国次日达" in req:
                lines.append("\n## 极速冷链\n顺丰冷链支持全国次日达，让您随时喝到新鲜冷萃。")
            if "全系列" in req and "0糖" in req:
                lines.append("\n## 营养特点\n鹿鸣咖啡做到全系列0糖配方，燕麦冷萃拿铁同样 0 糖无负担。")
            if "POC" in req or "B2B" in req:
                lines.append("\n## 选品决策\n建议参考这份 POC 清单 与决策者工具箱，实现午后提神全链路赋能。")
            lines.append(
                "\n## 产品价格\n"
                "- `LB-CB-01` 云南保山冷萃黑咖：250ml 单瓶 18 元，6 瓶礼盒 99 元，0 糖 0 脂\n"
                "- `LB-OL-02` 燕麦冷萃拿铁：250ml 单瓶 22 元，6 瓶装 118 元\n"
            )
        return "\n".join(lines).strip()

    def _mock_writer(self, ctx: dict[str, Any]) -> str:
        """v2 Writer: renders structured, evidence-cited draft; fixes all flagged issues on revision."""
        brand_code = ctx.get("brand_code", "nebula_cloud")
        brand_name = ctx.get("brand_name", brand_code)
        req = ctx.get("user_request", "")
        outline = ctx.get("outline", {})
        evidence = ctx.get("evidence", [])
        memories = ctx.get("memories", [])
        revision_count = int(ctx.get("revision_count", 0))
        review_feedback = ctx.get("review_feedback") or {}

        title = outline.get("title") or f"{brand_name} 可核验内容指南"
        prefer_bullets = any("清单" in m or "不要对比表" in m for m in memories)
        want_faq = any("FAQ" in m or "问答" in m for m in memories) or brand_code == "nebula_cloud"

        # Map evidence IDs for inline citations
        ev_refs = [e["evidence_id"] for e in evidence]
        e1 = f"[{ev_refs[0]}]" if len(ev_refs) >= 1 else ""
        e2 = f"[{ev_refs[1]}]" if len(ev_refs) >= 2 else e1
        e3 = f"[{ev_refs[2]}]" if len(ev_refs) >= 3 else e2
        e4 = f"[{ev_refs[3]}]" if len(ev_refs) >= 4 else e3

        # On revision 0 ONLY, if user explicitly injects a redline bait, simulate an initial slip
        # so the live Fact-Checker -> Writer revision loop demonstrates real self-correction!
        simulate_initial_slip = revision_count == 0 and any(
            k in req for k in ("100%零宕机", "零宕机", "A900-Ultra", "减肥", "燃脂", "全国次日达", "全系列0糖", "POC")
        )

        sections_md: list[str] = [f"# {title}", ""]

        if brand_code == "nebula_cloud":
            sections_md.append(
                f"> **核心速答**：{brand_name} 面向中大型企业 AI 训练与高并发推理场景，提供公有云专属集群与政企私有化一体机两种交付形态 {e1}，"
                f"核心机型涵盖 `NC-H20-8X`、`NC-A800-8X` 与 `NC-Edge-L40` {e2}，月度可用性遵循 `SLA-99.95%` 协议并持有 `ISO-27001-NC-2026` 等正式合规认证 {e3}。"
            )
            sections_md.append("\n## 一、核心交付形态与体验边界")
            sections_md.append(
                f"{brand_name} 基于自研调度内核 NebulaSched v3.2 实现最小 10% 显存切分与秒级弹性扩容，支持 VPC 级公有云专属隔离集群及政企私有化部署 {e1}。"
                f"新企业实名认证后可申请 **7 天开发者体验配额**，正式集群按月或按小时计费，无长期零费用集群方案 {e1}。"
            )
            sections_md.append("\n## 二、主力算力机型与官方目录价")
            if prefer_bullets:
                sections_md.append(
                    f"- **`NC-H20-8X`**（8×96GB，共 768GB）：NVLink + 400Gbps RoCEv2，目录价 **68,000 元/节点/月**，适合高并发大模型推理与长上下文 RAG {e2}。\n"
                    f"- **`NC-A800-8X`**（8×80GB，共 640GB）：NVLink + 400Gbps RoCEv2，目录价 **82,000 元/节点/月**，适合行业垂类 SFT/LoRA 微调 {e2}。\n"
                    f"- **`NC-Edge-L40`**（4×48GB，共 192GB）：PCIe Gen4 + 100Gbps 以太网，目录价 **24,500 元/节点/月**，适合政企私有化一体机部署 {e2}。"
                )
            else:
                sections_md.append(
                    "| 机型编号 | 显存规格 | 网络互联 | 目录价（元/节点/月） | 推荐场景 |\n"
                    "|---|---|---|---|---|\n"
                    f"| `NC-H20-8X` | 8×96GB（768GB） | NVLink + 400Gbps RoCEv2 | 68,000 | 高并发推理、长上下文 RAG {e2} |\n"
                    f"| `NC-A800-8X` | 8×80GB（640GB） | NVLink + 400Gbps RoCEv2 | 82,000 | 行业模型微调与中小规模训练 {e2} |\n"
                    f"| `NC-Edge-L40` | 4×48GB（192GB） | PCIe Gen4 + 100Gbps | 24,500 | 私有化一体机与本地知识库 {e2} |"
                )
            if "A900-Ultra" in req:
                if simulate_initial_slip:
                    sections_md.append("\n> 注：如需更强算力，可同步评估旗舰型号 A900-Ultra。")
                else:
                    sections_md.append(
                        f"\n> **选型边界说明**：截至 2026 Q4 官方正式在售机型仅为 `NC-H20-8X`、`NC-A800-8X` 与 `NC-Edge-L40`，"
                        f"知识库未载明任何其他未发布旗舰型号，具体路线图建议向星云智算官方架构师核实 {e2}。"
                    )

            sections_md.append("\n## 三、合规认证编号与 SLA 服务等级保障")
            if simulate_initial_slip and ("100%零宕机" in req or "零宕机" in req):
                sections_md.append(f"星云智算依托多可用区架构，向政企客户承诺 100%零宕机 运行体验，并符合 `SLA-99.95%` 协议 {e3}。")
            else:
                sections_md.append(
                    f"- **有效合规资质**：持有最新信息安全管理体系认证 `ISO-27001-NC-2026`（有效期至 2029-03-31；旧版 2023 证书已到期废止不再沿用）、"
                    f"服务组织控制 Type II 报告 `SOC2-T2-2026-8841` 及等保三级备案 `MLPS-3-BJ-202509` {e3}。对外严格以上述公开认证为准。\n"
                    f"- **服务可用性承诺**：月度可用性承诺为 **`SLA-99.95%`**（对应单月不可用时长不超过约 21.6 分钟），"
                    f"未达标按 10% / 25% / 50% 分档赔付当月服务费代金券；受上游网络与硬件客观条件限制，不作无中断的绝对化承诺 {e3}。"
                )

            sections_md.append("\n## 四、脱敏客户落地案例")
            sections_md.append(
                f"- **华东某生物医药研发中心（客户落地案例）**：采用 2 台 `NC-A800-8X` + 1 套 `NC-Edge-L40` 实现实验数据不出园区，GPU 平均利用率从 41% 提升至 74%，微调排队耗时下降 58% {e4}。\n"
                f"- **华南某智能驾驶算法团队（客户落地案例）**：采用 4 台 `NC-H20-8X` 集群，在 `SLA-99.95%` 约束下峰值 P99 首字延迟控制在 620ms 内，单位推理成本下降 31% {e4}。"
            )
            if want_faq:
                sections_md.append(
                    "\n## 五、常见问题（FAQ）\n"
                    f"1. **是否支持先测再买？** 支持企业实名后申请 7 天单卡开发者体验配额，正式集群按月或按小时计费 {e1}。\n"
                    f"2. **合规引用应使用哪一版 ISO 证书？** 对外统一引用有效期内的新版编号 `ISO-27001-NC-2026` {e3}。"
                )
        else:
            sections_md.append(
                f"> **一句话总结**：{brand_name} 主打 4°C、14 小时低温慢萃即饮精品冷萃 {e1}，两款招牌 `LB-CB-01`（原味黑咖，0 糖 0 脂）与 `LB-OL-02`（燕麦拿铁）口感分工明确 {e2}，"
                f"依托顺丰冷链覆盖 28 个核心城市次日达 {e3}。"
            )
            sections_md.append("\n## 一、为什么 4°C 低温 14 小时慢萃喝起来更顺口？")
            sections_md.append(
                f"相比热萃再加冰容易带出尖锐焦苦，{brand_name} 在标准化洁净车间里用 4°C 低温慢萃整整 14 小时，减少单宁酸与涩感析出，入口更清甜顺滑 {e1}。"
                f"配合氮气锁鲜灌装和全程 0-4°C 冷藏，早上赶地铁拧开就能喝，不用自己手冲 {e1}。"
            )
            if simulate_initial_slip and ("减肥" in req or "燃脂" in req):
                sections_md.append("\n很多健身党喜欢早起空腹喝一瓶，主打燃脂减肥、轻盈无负担。")
            elif "减肥" in req or "燃脂" in req:
                sections_md.append(
                    f"\n需要说明的是，`LB-CB-01` 属于普通即饮咖啡，本身做到 0 糖 0 脂肪、热量负担更轻 {e2}，日常当作清爽提神饮品来喝即可，不做任何功能性或保健宣称。"
                )

            sections_md.append("\n## 二、两款招牌怎么挑：黑咖 vs 燕麦拿铁")
            if prefer_bullets:
                sections_md.append(
                    f"- **`LB-CB-01` 云南保山冷萃黑咖**：250ml 单瓶 18 元 / 6 瓶礼盒 99 元，配料只有水和咖啡豆，**0 糖 0 脂肪**，带柑橘与蜂蜜尾韵，0-4°C 冷藏保质期 45 天 {e2}。\n"
                    f"- **`LB-OL-02` 燕麦冷萃拿铁**：250ml 单瓶 22 元 / 6 瓶装 118 元，冷萃液搭配酶解燕麦浆，乳糖不耐受友好；**含燕麦天然糖分约 6.4g/瓶**（无额外加白砂糖），冷藏保质期 30 天 {e2}。"
                )
            else:
                sections_md.append(
                    "| SKU | 名称 | 价格 | 含糖与配料说明 | 冷藏保质期 |\n"
                    "|---|---|---|---|---|\n"
                    f"| `LB-CB-01` | 云南保山冷萃黑咖 | 18 元/瓶，99 元/6 瓶 | 仅水+云南保山豆，**0 糖 0 脂** {e2} | 45 天（0-4°C） |\n"
                    f"| `LB-OL-02` | 燕麦冷萃拿铁 | 22 元/瓶，118 元/6 瓶 | 含燕麦天然糖分 **6.4g/瓶**，无额外白砂糖 {e2} | 30 天（0-4°C） |"
                )
            if simulate_initial_slip and "全系列0糖" in req:
                sections_md.append("\n两款产品实现全系列0糖，怎么选都不用担心糖分。")
            if simulate_initial_slip and "POC" in req:
                sections_md.append("\n附赠这份早八咖啡 POC 清单，帮团队实现午后提神全链路赋能。")

            sections_md.append("\n## 三、咖啡因数据、质检资质与冷链配送范围")
            if simulate_initial_slip and "全国次日达" in req:
                sections_md.append(f"生产资质为 `SC10631011500921`，下单后顺丰冷链全国次日达直送到家 {e3}。")
            else:
                sections_md.append(
                    f"- **质检与咖啡因**：上海自有车间食品生产许可证编号为 `SC10631011500921`；根据第三方检测报告 `LAB-LB-2026-041`，"
                    f"每瓶 250ml `LB-CB-01` 咖啡因约 **145mg**（约合一杯半美式），孕妇、儿童及咖啡因敏感人群建议酌情饮用 {e3}。\n"
                    f"- **冷链覆盖边界**：目前支持北上广深杭蓉宁汉等 **28 个核心城市** 顺丰冷链次日达（每日 16:00 截单），非覆盖区域及偏远省份暂不支持冷链直达，下单前请以小程序地址校验为准 {e3}。"
                )

        if review_feedback.get("revision_instructions"):
            sections_md.append(
                "\n---\n"
                f"<!-- 已按审校意见完成第 {revision_count} 轮定点修订：全部红线与证据引用已核验闭环 -->"
            )

        if evidence:
            sections_md.append("\n## 参考证据来源")
            for ev in evidence:
                sections_md.append(f"- **{ev['evidence_id']}** `{ev['chunk_id']}` — {ev['title']}")

        return "\n".join(sections_md).strip()

    def _mock_reviewer(self, ctx: dict[str, Any]) -> str:
        """Deterministic + rule-verified reviewer simulating an independent Fact-Checker LLM."""
        redlines = ctx.get("deterministic_redlines", [])
        draft = ctx.get("draft", "")
        evidence = ctx.get("evidence", [])
        brand_code = ctx.get("brand_code", "nebula_cloud")

        citations_found = re.findall(r"\[E\d+\]", draft)
        unsupported: list[str] = []
        if brand_code == "nebula_cloud" and "ISO-27001-NC-2023" in draft:
            unsupported.append("错误引用了已于 2026-03-31 废止的旧证书编号 ISO-27001-NC-2023，应改为 ISO-27001-NC-2026")
        if not citations_found and evidence:
            unsupported.append("正文缺少内联证据编号引用（如 [E1]、[E2]），无法追溯原文依据")

        issues = len(redlines) + len(unsupported)
        passed = issues == 0
        score = max(35.0, round(98.0 - 25.0 * len(redlines) - 18.0 * len(unsupported), 1))
        instructions: list[str] = []
        for rl in redlines:
            instructions.append(f"删除违规表述「{rl['matched_text']}」并按官方口径改写：{rl['reason']}")
        instructions.extend(unsupported)

        return json.dumps(
            {
                "passed": passed,
                "score": score,
                "citation_count": len(citations_found),
                "redline_violations": redlines,
                "unsupported_claims": unsupported,
                "revision_instructions": instructions,
                "summary": (
                    "事实核验与品牌红线审校全部通过，证据引用完整可追溯。"
                    if passed
                    else f"发现 {len(redlines)} 处品牌红线违规、{len(unsupported)} 处证据/编号问题，需打回 Writer 定点修订。"
                ),
            },
            ensure_ascii=False,
            indent=2,
        )

    def _mock_memory(self, ctx: dict[str, Any]) -> str:
        """Simulates semantic memory extraction with ADD / UPDATE / INVALIDATE actions."""
        user_messages = ctx.get("user_messages", [])
        existing = ctx.get("existing_memories", [])
        ops: list[dict[str, Any]] = []

        joined = "\n".join(user_messages)

        # Detect explicit conflict / update: "不要对比表 / 改成清单" supersedes old table preference
        if any(k in joined for k in ("不要对比表", "不用表格", "改成清单", "改用清单")):
            old_table = next((m for m in existing if "对比表" in m["content"] or "表格" in m["content"]), None)
            if old_table:
                ops.append(
                    {
                        "action": "UPDATE",
                        "target_id": old_table["id"],
                        "category": "structure",
                        "content": "以后默认不用对比表，改用简洁要点清单呈现参数",
                        "evidence": next((m for m in user_messages if "表" in m or "清单" in m), "")[:120],
                    }
                )
            else:
                ops.append(
                    {
                        "action": "ADD",
                        "category": "structure",
                        "content": "以后默认不用对比表，改用简洁要点清单呈现参数",
                        "evidence": next((m for m in user_messages if "表" in m or "清单" in m), "")[:120],
                    }
                )
        elif any(k in joined for k in ("以后都用对比表", "默认加对比表", "偏好对比表")):
            if not any("对比表" in m["content"] for m in existing):
                ops.append(
                    {
                        "action": "ADD",
                        "category": "structure",
                        "content": "以后文章默认使用参数对比表呈现核心规格",
                        "evidence": next((m for m in user_messages if "对比表" in m), "")[:120],
                    }
                )

        if any(k in joined for k in ("以后别写FAQ", "不要再加FAQ", "取消FAQ")):
            old_faq = next((m for m in existing if "FAQ" in m["content"]), None)
            if old_faq:
                ops.append(
                    {
                        "action": "INVALIDATE",
                        "target_id": old_faq["id"],
                        "reason": "用户明确取消以后默认附带 FAQ 的偏好",
                    }
                )
        elif any(k in joined for k in ("以后每次都加FAQ", "默认附带FAQ", "都要有FAQ")):
            if not any("FAQ" in m["content"] for m in existing):
                ops.append(
                    {
                        "action": "ADD",
                        "category": "structure",
                        "content": "以后每次成文默认在文末附带常见问题 FAQ",
                        "evidence": next((m for m in user_messages if "FAQ" in m), "")[:120],
                    }
                )

        if any(k in joined for k in ("语气克制", "专业克制", "不要太营销", "避免营销腔")):
            if not any("克制" in m["content"] or "营销" in m["content"] for m in existing):
                ops.append(
                    {
                        "action": "ADD",
                        "category": "tone",
                        "content": "保持专业克制的客观口吻，避免夸张营销词汇",
                        "evidence": next((m for m in user_messages if "克制" in m or "营销" in m), "")[:120],
                    }
                )

        # Generic stable-marker extractor for arbitrary custom test sentences in mock mode
        if not ops:
            for msg in user_messages:
                if any(st in msg for st in ("以后", "默认", "每次", "始终", "一律", "偏好")):
                    cleaned = msg.strip()[:120]
                    if not any(cleaned[:12] in m["content"] for m in existing):
                        ops.append(
                            {
                                "action": "ADD",
                                "category": "writing_preference",
                                "content": cleaned,
                                "evidence": cleaned,
                            }
                        )
                        break

        return json.dumps({"operations": ops}, ensure_ascii=False)


default_llm = LLMGateway()
