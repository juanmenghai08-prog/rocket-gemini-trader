"""Module 3: DeepSeek 增量新闻分析 + ETF 投资决策引擎 + 硬风控校验器 (v3.0)。

核心能力：
1. 默认直连 DeepSeek (https://api.deepseek.com, deepseek-chat)，兼容 DEEPSEEK_API_KEY / LLM_API_KEY；
2. 推送前把【实时大盘 + 用户真实持仓 + 候选 ETF 技术面 + 本轮新发生增量新闻】打包分析，
   生成每只标的的新闻利好/利空解读与可执行建议；
3. 硬风控代码层铁闸：严格强制 T+0 / T+1 隔离（T+1 当日冻结持仓绝不建议卖出）、100 份整数倍、
   50% 单笔上限、10 元缓冲、跨境 ETF 溢价率 <= 3%（缺失禁止建议买）；
4. 飞书自然语言报单解析兜底：用户在飞书用口语汇报“刚在1.015买了200份科创芯片”时自动解析入账；
5. API 降级容灾：即便 DeepSeek 临时异常或未填 Key，仍自动生成确定性规则摘要，确保紧急持仓止损警报不漏发。
"""

from __future__ import annotations

import json
import logging
import os
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from core.quant_engine import get_risk_cluster

logger = logging.getLogger(__name__)


def _resolve_api_key(raw_value: str) -> str:
    val = (raw_value or "").strip()
    match = re.fullmatch(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}", val)
    if match:
        env_key = os.environ.get(match.group(1), "").strip()
        if env_key:
            return env_key
        # 兼容旧环境变量名
        return os.environ.get("LLM_API_KEY", "").strip() or os.environ.get("DEEPSEEK_API_KEY", "").strip()
    if val:
        return val
    return os.environ.get("DEEPSEEK_API_KEY", "").strip() or os.environ.get("LLM_API_KEY", "").strip()


def _extract_json_object(raw_text: str) -> Dict[str, Any]:
    """容错提取大模型返回的 JSON 对象（自动剥离 <think> 思考块、围栏、尾逗号与裸换行，大幅减少无效重试）。"""
    text = (raw_text or "").strip()
    # 1. 剥离推理模型可能输出的 <think>...</think>
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE).strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
        text = re.sub(r"\s*```$", "", text)

    def _try_loads(s: str) -> Optional[Dict[str, Any]]:
        for candidate in (
            s,
            re.sub(r",\s*([}\]])", r"\1", s),  # 清理尾逗号
        ):
            try:
                obj = json.loads(candidate, strict=False)
                if isinstance(obj, dict):
                    return obj
            except json.JSONDecodeError:
                pass
        return None

    parsed = _try_loads(text)
    if parsed is None:
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end != -1 and end > start:
            body = text[start : end + 1]
            parsed = _try_loads(body)
            if parsed is None:
                # 清理单行 JS 注释并重试一次
                no_comments = re.sub(r"(?m)^\s*//.*$", "", body)
                parsed = _try_loads(no_comments)
    if parsed is None:
        # 触发标准 JSONDecodeError 便于上层日志定位
        parsed = json.loads(text)
    if not isinstance(parsed, dict):
        raise ValueError("LLM 返回 JSON 根元素不是对象")
    return parsed


def _opt_float(val: Any) -> Optional[float]:
    if val is None or val == "":
        return None
    try:
        f = float(val)
        return round(f, 3) if f > 0 else None
    except (TypeError, ValueError):
        return None


class LLMBrain:
    """DeepSeek 增量新闻分析、硬风控决策与飞书自然语言指令解析引擎。"""

    def __init__(self, config: Dict[str, Any], base_dir: Path) -> None:
        self.config = config
        self.base_dir = base_dir
        self.llm_cfg: Dict[str, Any] = config.get("llm", {})
        self.risk_cfg: Dict[str, Any] = config.get("risk_control", {})
        self.quant_cfg: Dict[str, Any] = config.get("quant", {})
        self.etf_pool: List[Dict[str, Any]] = config.get("etf_pool", [])
        self.etf_meta: Dict[str, Dict[str, Any]] = {
            str(item["symbol"]).zfill(6): item for item in self.etf_pool
        }

        paths_cfg = config.get("system", {}).get("paths", {})
        self.prompt_template_path: Path = base_dir / paths_cfg.get("prompt_template_file", "config/prompt_template.md")
        self.premarket_prompt_path: Path = base_dir / paths_cfg.get(
            "premarket_prompt_file", "config/premarket_prompt_template.md"
        )
        self.deliberation_prompt_path: Path = base_dir / paths_cfg.get(
            "deliberation_prompt_file", "config/deliberation_prompt_template.md"
        )
        self.eod_prompt_path: Path = base_dir / paths_cfg.get("eod_prompt_file", "config/eod_prompt_template.md")
        self.memory_evolve_prompt_path: Path = base_dir / paths_cfg.get(
            "memory_evolve_prompt_file", "config/memory_evolve_prompt.md"
        )
        self.risk_checklist_path: Path = base_dir / paths_cfg.get("risk_checklist_file", "config/cn_risk_checklist.md")

        self.api_key: str = _resolve_api_key(str(self.llm_cfg.get("api_key", "")))
        self.base_url: str = self._resolve_env_or_default(
            str(self.llm_cfg.get("base_url", "")), "LLM_BASE_URL", "https://api.deepseek.com"
        )
        self.model: str = self._resolve_env_or_default(
            str(self.llm_cfg.get("model", "")), "LLM_MODEL", "deepseek-chat"
        )
        fast_m = self._resolve_env_or_default(str(self.llm_cfg.get("fast_model", "")), "LLM_FAST_MODEL", "")
        self.fast_model: str = fast_m or self.model
        # 自动容灾备用模型链（支持 settings.yaml fallback_models 或环境变量 LLM_FALLBACK_MODELS 逗号分隔）
        env_fallbacks = [
            x.strip() for x in os.environ.get("LLM_FALLBACK_MODELS", "").split(",") if x.strip()
        ]
        cfg_fallbacks = [
            str(x).strip() for x in (self.llm_cfg.get("fallback_models") or []) if str(x).strip()
        ]
        self.fallback_models: List[str] = env_fallbacks or cfg_fallbacks
        self.model_cooldown_seconds: float = float(self.llm_cfg.get("model_cooldown_seconds", 300))
        self.disable_thinking: bool = bool(self.llm_cfg.get("disable_thinking", True))
        self.temperature: float = float(self.llm_cfg.get("temperature", 0.2))
        self.max_tokens: int = int(self.llm_cfg.get("max_tokens", 2048))
        self.cro_max_tokens: int = int(self.llm_cfg.get("cro_max_tokens", 900))
        self.chat_max_tokens: int = int(self.llm_cfg.get("chat_max_tokens", 750))
        self.router_max_tokens: int = int(self.llm_cfg.get("router_max_tokens", 512))
        self.timeout_seconds: float = float(self.llm_cfg.get("timeout_seconds", 22))
        self.connect_timeout_seconds: float = float(self.llm_cfg.get("connect_timeout_seconds", 6.0))
        self.fallback_timeout_seconds: float = float(self.llm_cfg.get("fallback_timeout_seconds", 25))
        self.total_failover_budget_seconds: float = float(self.llm_cfg.get("total_failover_budget_seconds", 65))
        self.min_fallback_reserve_seconds: float = float(self.llm_cfg.get("min_fallback_reserve_seconds", 20))
        self.cro_total_budget_seconds: float = float(self.llm_cfg.get("cro_total_budget_seconds", 40))
        self.chat_total_budget_seconds: float = float(self.llm_cfg.get("chat_total_budget_seconds", 42))
        self.router_total_budget_seconds: float = float(self.llm_cfg.get("router_total_budget_seconds", 28))
        self.switch_pause_seconds: float = float(self.llm_cfg.get("switch_pause_seconds", 0.3))
        self.max_retries: int = int(self.llm_cfg.get("max_retries", 2))
        self.retry_backoff: float = float(self.llm_cfg.get("retry_backoff_seconds", 1.0))

        # 复用持久化 OpenAI/httpx 连接池（避免每次请求重新 TLS 握手，并关闭 SDK 内置重试防 3x3 叠乘）
        self._client: Any = None
        self._thinking_unsupported_models: set[str] = set()
        self._model_cooldown_until: Dict[str, float] = {}
        self.last_used_model: str = self.model

    def _make_timeout(self, read_seconds: float) -> Any:
        """构造带短建连超时的 httpx.Timeout：TCP/TLS 卡死 6s 快速失败，读超时按预留预算动态分配。"""
        read_s = max(4.0, float(read_seconds))
        conn_s = min(self.connect_timeout_seconds, read_s)
        try:
            import httpx

            return httpx.Timeout(connect=conn_s, read=read_s, write=min(10.0, read_s), pool=5.0)
        except Exception:
            return read_s

    def _calc_attempt_timeout(
        self,
        deadline: float,
        is_fallback: bool,
        has_next_fallback: bool,
        primary_cap: float,
    ) -> Optional[float]:
        """根据总时间预算与预留切换时间计算本次模型调用上限，确保主模型绝不耗光备用模型的切换窗口。"""
        remaining = deadline - time.time()
        if remaining <= 3.0:
            return None
        if not is_fallback:
            if has_next_fallback:
                reserve = min(self.min_fallback_reserve_seconds, remaining * 0.45)
                allowed = max(6.0, remaining - reserve)
                return round(min(primary_cap, allowed), 2)
            return round(min(primary_cap, remaining), 2)
        # 备用模型：优先给足 fallback_timeout_seconds；若后面还有次级备用且余额充裕，为其再留 8s 兜底
        fb_cap = self.fallback_timeout_seconds
        if has_next_fallback and remaining > 22.0:
            return round(min(fb_cap, remaining - 8.0), 2)
        return round(min(fb_cap, remaining), 2)

    def _get_client(self) -> Any:
        if self._client is None:
            from openai import OpenAI

            self._client = OpenAI(
                api_key=self.api_key,
                base_url=self.base_url,
                timeout=self._make_timeout(self.timeout_seconds),
                max_retries=0,
            )
        return self._client

    def _build_model_chain(self, preferred_model: Optional[str] = None) -> List[str]:
        """构建去重后的模型容灾链：健康模型排前，处于熔断冷却期的故障模型暂放末尾兜底。"""
        raw_chain: List[str] = []
        for m in [preferred_model, self.model, *self.fallback_models]:
            ms = (m or "").strip()
            if ms and ms not in raw_chain:
                raw_chain.append(ms)
        now = time.time()
        healthy = [m for m in raw_chain if self._model_cooldown_until.get(m, 0.0) <= now]
        cooling = [m for m in raw_chain if self._model_cooldown_until.get(m, 0.0) > now]
        return healthy + cooling

    def _mark_model_cooldown(self, model_name: str, exc: Exception) -> None:
        """将故障模型置入熔断冷却，避免后续请求继续重复卡在同一个不可用模型上。"""
        err_l = str(exc).lower()
        # 未开通/不存在的模型延长冷却至 1 小时；超时/5xx/429 冷却 model_cooldown_seconds（默认 5 分钟）
        if any(k in err_l for k in ("not activated", "model_not_found", "404", "403", "access denied")):
            cd = max(self.model_cooldown_seconds, 3600.0)
        else:
            cd = self.model_cooldown_seconds
        self._model_cooldown_until[model_name] = time.time() + cd

    @staticmethod
    def _is_model_unavailable_error(exc: Exception) -> bool:
        """判断异常是否属于模型/服务端不可用（超时、限流、5xx、未开通、配额不足），应立即切备用模型。"""
        if isinstance(exc, (TimeoutError, ConnectionError)):
            return True
        name_l = type(exc).__name__.lower()
        if any(k in name_l for k in ("timeout", "connection", "ratelimit", "internalserver", "serviceunavailable", "apistatus", "permission", "notfound")):
            return True
        err_l = str(exc).lower()
        return any(
            k in err_l
            for k in (
                "timeout", "timed out", "429", "500", "502", "503", "504", "403", "404",
                "rate limit", "quota", "overloaded", "unavailable", "not activated",
                "model_not_found", "connection", "connection aborted", "10054", "强迫关闭",
                "reset by peer", "ssl", "eof", "remoteprotocol",
            )
        )

    def _invoke_completion(self, client: Any, model_name: str, req_kwargs: Dict[str, Any]) -> Any:
        """带 enable_thinking 参数自适应降级的单次补全请求。"""
        kwargs = dict(req_kwargs)
        kwargs["model"] = model_name
        if self.disable_thinking and model_name not in self._thinking_unsupported_models:
            kwargs["extra_body"] = {"enable_thinking": False}
        try:
            return client.chat.completions.create(**kwargs)
        except Exception as param_exc:
            err_s = str(param_exc).lower()
            if (
                "extra_body" in kwargs
                and ("enable_thinking" in err_s or "unrecognized" in err_s or "unknown" in err_s)
                and "not activated" not in err_s
            ):
                self._thinking_unsupported_models.add(model_name)
                kwargs.pop("extra_body", None)
                return client.chat.completions.create(**kwargs)
            raise

    @staticmethod
    def _resolve_env_or_default(raw_value: str, env_name: str, default: str) -> str:
        val = (raw_value or "").strip()
        match = re.fullmatch(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}", val)
        if match:
            return os.environ.get(match.group(1), "").strip() or os.environ.get(env_name, "").strip() or default
        return val or os.environ.get(env_name, "").strip() or default

    def _load_checklist(self) -> str:
        if self.risk_checklist_path.exists():
            return self.risk_checklist_path.read_text(encoding="utf-8").strip()
        return "- 严格区分 T+0 与 T+1、100 份整数倍、单笔 <= 50% 总资产、跨境溢价率 <= 3.0%。"

    def _call_deepseek_json(
        self,
        system_role: str,
        prompt: str,
        max_tokens: Optional[int] = None,
        model_override: Optional[str] = None,
        timeout_override: Optional[float] = None,
        total_budget_override: Optional[float] = None,
        tag: str = "json",
    ) -> Dict[str, Any]:
        if not self.api_key:
            raise ValueError("未配置 DEEPSEEK_API_KEY（或 LLM_API_KEY）环境变量")

        client = self._get_client()
        model_chain = self._build_model_chain(preferred_model=model_override)
        primary_cap = float(timeout_override or self.timeout_seconds)
        total_budget = float(total_budget_override or max(self.total_failover_budget_seconds, primary_cap + self.min_fallback_reserve_seconds))
        deadline = time.time() + total_budget
        base_kwargs: Dict[str, Any] = {
            "temperature": self.temperature,
            "max_tokens": max_tokens or self.max_tokens,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": system_role},
                {"role": "user", "content": prompt},
            ],
        }

        last_exc: Optional[Exception] = None
        for idx, use_model in enumerate(model_chain):
            has_next = idx + 1 < len(model_chain)
            # 同一模型：若发生服务不可用/超时则立刻切下一个备用模型；仅偶发 JSON 格式异常时原模型最多轻重试 1 次
            per_model_tries = 1 if len(model_chain) > 1 else self.max_retries
            for attempt in range(1, max(2, per_model_tries) + 1):
                attempt_timeout = self._calc_attempt_timeout(
                    deadline=deadline,
                    is_fallback=(idx > 0),
                    has_next_fallback=has_next,
                    primary_cap=primary_cap,
                )
                if attempt_timeout is None:
                    logger.warning("[LLM:%s] 容灾总时间预算(%.0fs)已耗尽，停止继续切模", tag, total_budget)
                    break
                call_kwargs = dict(base_kwargs)
                call_kwargs["timeout"] = self._make_timeout(attempt_timeout)
                t0 = time.time()
                try:
                    resp = self._invoke_completion(client, use_model, call_kwargs)
                    content = resp.choices[0].message.content if resp.choices else ""
                    if not content:
                        raise ValueError(f"{use_model} 返回空内容")
                    parsed = _extract_json_object(content)
                    self._model_cooldown_until.pop(use_model, None)
                    self.last_used_model = use_model
                    logger.info(
                        "[LLM:%s] 成功 耗时=%.2fs | model=%s%s | prompt=%d字 | resp=%d字",
                        tag,
                        time.time() - t0,
                        use_model,
                        " (备用容灾)" if idx > 0 else "",
                        len(prompt),
                        len(content),
                    )
                    return parsed
                except Exception as exc:
                    last_exc = exc
                    is_unavail = self._is_model_unavailable_error(exc)
                    if is_unavail:
                        self._mark_model_cooldown(use_model, exc)
                        next_m = model_chain[idx + 1] if has_next else None
                        if next_m:
                            rem_left = max(0.0, deadline - time.time())
                            logger.warning(
                                "[LLM:%s] 模型 %s 不可用(%.1fs: %s)，预留剩余 %.1fs 立即切换备用模型 -> %s",
                                tag,
                                use_model,
                                time.time() - t0,
                                str(exc)[:90],
                                rem_left,
                                next_m,
                            )
                            if self.switch_pause_seconds > 0:
                                time.sleep(self.switch_pause_seconds)
                            break  # 立刻切下一个备用模型，不在故障模型上空等重试
                    if attempt < max(2, per_model_tries) and not is_unavail:
                        sleep_sec = min(self.retry_backoff, 1.0)
                        logger.warning(
                            "[LLM:%s] %s 第 %d 次输出解析失败(%.1fs): %s，%.1fs 后重试...",
                            tag,
                            use_model,
                            attempt,
                            time.time() - t0,
                            str(exc)[:90],
                            sleep_sec,
                        )
                        time.sleep(sleep_sec)
                    else:
                        if has_next:
                            logger.warning(
                                "[LLM:%s] 模型 %s 连续失败(%s)，切换备用模型 -> %s",
                                tag,
                                use_model,
                                str(exc)[:90],
                                model_chain[idx + 1],
                            )
                            if self.switch_pause_seconds > 0:
                                time.sleep(self.switch_pause_seconds)
                        break
        assert last_exc is not None
        raise last_exc

    # ------------------------------------------------------------------
    # 主决策引擎：推送前结合大盘 + 持仓 + 增量新闻生成建议 + 硬风控兜底
    # ------------------------------------------------------------------
    def _build_analysis_prompt(
        self,
        current_time: str,
        push_reason: str,
        indices_markdown: str,
        global_markets: str,
        watchlist_breadth: str,
        intraday_plan: str,
        portfolio_summary: str,
        candidate_table: str,
        kline_and_tape: str,
        fresh_news_markdown: str,
        missing_sources_summary: str,
        recent_journal: str,
        trade_pace_info: str,
        model_memory: str = "",
        quant_board: str = "",
    ) -> str:
        template = self.prompt_template_path.read_text(encoding="utf-8")
        replacements = {
            "{{risk_checklist}}": self._load_checklist(),
            "{{current_time}}": current_time,
            "{{push_reason}}": push_reason,
            "{{market_indices}}": indices_markdown,
            "{{quant_board}}": quant_board or "- 暂无量化状态机与动量排位数据",
            "{{global_markets}}": global_markets or "- 暂无实时外盘数据",
            "{{watchlist_breadth}}": watchlist_breadth or "- 暂无自选广度数据",
            "{{intraday_plan}}": intraday_plan or "- 今日暂无盘前/盘中作战计划记录",
            "{{portfolio_summary}}": portfolio_summary,
            "{{candidate_table}}": candidate_table,
            "{{kline_and_tape}}": kline_and_tape,
            "{{fresh_news}}": fresh_news_markdown,
            "{{missing_sources}}": missing_sources_summary,
            "{{recent_journal}}": recent_journal,
            "{{trade_pace_info}}": trade_pace_info,
            "{{daily_quota_info}}": trade_pace_info,
            "{{model_memory}}": model_memory or "- 暂无长期备忘录",
        }
        rendered = template
        for k, v in replacements.items():
            rendered = rendered.replace(k, v)
        return rendered

    @staticmethod
    def _truncate_lines(text: str, max_chars: int) -> str:
        """按完整换行截断文本，杜绝把 Markdown 表格或 K 线记录切在半截。"""
        s = (text or "").strip()
        if len(s) <= max_chars:
            return s
        out: List[str] = []
        total = 0
        for line in s.splitlines():
            add_len = len(line) + (1 if out else 0)
            if total + add_len > max_chars:
                break
            out.append(line)
            total += add_len
        if not out:
            return s[:max_chars]
        return "\n".join(out) + "\n…（部分较长明细已省略）"

    @staticmethod
    def _clamp_tier_by_regime(tier: str, max_allowed_tier: str) -> tuple[str, bool]:
        order = {"C_PROBE": 1, "B_STANDARD": 2, "A_SNIPER": 3}
        t = (tier or "B_STANDARD").strip().upper()
        m = (max_allowed_tier or "A_SNIPER").strip().upper()
        if order.get(t, 2) > order.get(m, 3):
            return m, True
        return t, False

    def _tier_ratio(self, tier: str) -> float:
        t = (tier or "").strip().upper()
        if t == "A_SNIPER":
            return float(self.risk_cfg.get("tier_a_sniper_ratio", 0.50))
        if t == "C_PROBE":
            return float(self.risk_cfg.get("tier_c_probe_ratio", 0.25))
        return float(self.risk_cfg.get("tier_b_standard_ratio", 0.40))

    def _atr_default_sl_tp(self, live_price: float, atr14_pct: Optional[float]) -> tuple[float, float]:
        """按品种 ATR(14) 自适应计算宽幅止损与参考目标（2.0×ATR，范围 4%~11%，留足呼吸空间防震荡洗盘）。"""
        mult = float(self.risk_cfg.get("atr_stop_loss_multiplier", 2.0))
        min_sl = float(self.risk_cfg.get("min_stop_loss_pct", 4.0)) / 100.0
        max_sl = float(self.risk_cfg.get("max_stop_loss_pct", 11.0)) / 100.0
        if atr14_pct is not None and float(atr14_pct) > 0:
            sl_frac = min(max_sl, max(min_sl, float(atr14_pct) / 100.0 * mult))
            tp_frac = min(0.20, max(0.08, sl_frac * 1.8))
        else:
            sl_frac, tp_frac = 0.08, 0.14
        return round(live_price * (1.0 - sl_frac), 3), round(live_price * (1.0 + tp_frac), 3)

    def _validate_and_normalize_recommendations(
        self,
        raw_recs: List[Dict[str, Any]],
        candidates: List[Dict[str, Any]],
        portfolio_state: Dict[str, Any],
        valuation: Dict[str, Any],
        estimate_commission_fn: Any,
        daily_trades_used: int = 0,
        market_regime: Optional[Dict[str, Any]] = None,
        quotes: Optional[Dict[str, Dict[str, Any]]] = None,
    ) -> List[Dict[str, Any]]:
        """对每只标的的 AI 建议执行硬风控铁闸校验（含大盘三态总仓位帽、风险簇暴露帽、T+0/T+1 隔离与只加赢家铁律）。"""
        lot_size = int(self.risk_cfg.get("min_lot_size", 100))
        max_ratio = float(self.risk_cfg.get("max_single_position_ratio", 0.50))
        max_total_sym_ratio = float(self.risk_cfg.get("max_total_single_symbol_ratio", 0.60))
        forbid_avg_down = bool(self.risk_cfg.get("forbid_averaging_down", False))
        allow_dip_add = bool(self.risk_cfg.get("allow_structured_dip_add", True))
        max_dip_adds = int(self.risk_cfg.get("max_dip_add_count", 1))
        dip_min_dd = float(self.risk_cfg.get("dip_add_min_drawdown_pct", -3.5))
        dip_max_dd = float(self.risk_cfg.get("dip_add_max_drawdown_pct", -9.0))
        anti_chase_ma5 = float(self.risk_cfg.get("anti_chase_max_ma5_dev_pct", 3.0))
        anti_chase_ma20 = float(self.risk_cfg.get("anti_chase_max_ma20_dev_pct", 7.5))
        anti_chase_ret5_mult = float(self.risk_cfg.get("anti_chase_max_ret5d_atr_mult", 2.0))
        min_buffer = float(self.risk_cfg.get("min_cash_buffer", 10.00))
        max_prem = float(self.risk_cfg.get("cross_border_max_premium_pct", 3.0))
        fail_closed_missing_prem = bool(self.risk_cfg.get("fail_closed_on_missing_premium", True))
        require_sl_tp = bool(self.risk_cfg.get("require_sl_tp_on_buy", True))
        enforce_hard_cap = bool(self.risk_cfg.get("enforce_hard_trade_cap", False))
        max_daily_trades = int(self.risk_cfg.get("max_daily_trades", 5))
        quota_left = max(0, max_daily_trades - int(daily_trades_used))

        # v5.0 大盘状态机总仓位硬帽 & 单一风险簇暴露硬帽
        regime = market_regime or {}
        regime_state = str(regime.get("state", "RANGE")).upper()
        regime_max_exp = float(regime.get("max_portfolio_ratio", 0.90 if not market_regime else 0.60))
        regime_max_tier = str(regime.get("max_allowed_tier", "A_SNIPER" if not market_regime else "B_STANDARD")).upper()
        max_cluster_ratio = float(self.quant_cfg.get("max_risk_cluster_ratio", 0.60))
        custom_clusters = dict(self.quant_cfg.get("risk_clusters") or {})

        total_assets = float(valuation.get("total_assets", 0.0))
        cash_available = float(portfolio_state.get("cash_available", 0.0))
        remaining_cash = cash_available  # 单张卡片多笔买入时累计扣减，防止总金额超支
        positions = portfolio_state.get("positions", {})
        quotes_map = quotes or {}

        # 计算当前已有总持仓市值与各宏观风险簇暴露
        projected_mv = float(valuation.get("market_value", 0.0))
        cluster_mv: Dict[str, float] = {}
        for psym, pinfo in positions.items():
            pqty = int(pinfo.get("total_qty", 0))
            if pqty <= 0:
                continue
            p_meta = self.etf_meta.get(psym, {})
            p_cluster = get_risk_cluster(p_meta.get("category", ""), custom_clusters)
            p_live = float(quotes_map.get(psym, {}).get("price") or pinfo.get("avg_cost") or 0.0)
            cluster_mv[p_cluster] = cluster_mv.get(p_cluster, 0.0) + pqty * p_live

        by_sym: Dict[str, Dict[str, Any]] = {}
        for r in raw_recs or []:
            if isinstance(r, dict):
                s = str(r.get("symbol", "") or "").strip()
                if s.isdigit():
                    by_sym[s.zfill(6)] = r

        validated_list: List[Dict[str, Any]] = []
        for c in candidates:
            sym = c["symbol"]
            q = c["quote"]
            meta = self.etf_meta.get(sym, {})
            pos = positions.get(sym)
            is_held = bool(pos and int(pos.get("total_qty", 0)) > 0)
            is_t0 = bool(meta.get("is_t0", q.get("is_t0", False)))
            is_cb = bool(meta.get("is_cross_border", q.get("is_cross_border", False)))
            is_urgent = bool(c.get("urgent", False))
            hard_stop_hit = bool(c.get("hard_stop_hit", False))
            live_price = float(q["price"])

            raw = by_sym.get(sym, {})
            action = str(raw.get("action", "HOLD" if is_held else "WATCH")).strip().upper()
            raw_tier = str(raw.get("position_tier") or "").strip().upper()
            if raw_tier not in {"A_SNIPER", "B_STANDARD", "C_PROBE"}:
                raw_tier = "B_STANDARD" if action in {"BUY", "ADD"} else ""
            try:
                qty = int(float(raw.get("suggested_qty", 0) or 0))
            except (TypeError, ValueError):
                qty = 0
            sl = _opt_float(raw.get("stop_loss"))
            tp = _opt_float(raw.get("take_profit"))
            risk_notes: List[str] = []

            # 1. 强制对齐真实持仓状态与 T 规则
            if is_held and action == "BUY":
                action = "ADD"
            elif is_held and action == "WATCH":
                action = "HOLD"
            elif not is_held and action in {"ADD", "SELL", "REDUCE", "HOLD"}:
                action = "WATCH"
                qty = 0

            # 1.2 硬止损护盾：若已持仓明确触及止损/移动保本线且可卖，主脑未给卖出时自动纠正为 SELL
            if is_held and hard_stop_hit and pos is not None and int(pos.get("available_qty", 0)) > 0:
                if action not in {"SELL", "REDUCE"}:
                    action = "SELL"
                    qty = int(pos.get("available_qty", 0))
                    risk_notes.append("触及硬止损/移动保本线，铁律强制执行止损清仓")

            # 1.4 计划内结构补仓 vs 破位禁摊平（低买高卖：允许未破位且回撤到位时最多补 1 次，绝不无脑摊平）
            is_dip_add = False
            if action == "ADD" and is_held and pos is not None:
                avg_c = float(pos.get("avg_cost", live_price))
                pnl_pct = ((live_price - avg_c) / avg_c * 100.0) if avg_c > 0 else 0.0
                if pnl_pct < -0.5:
                    dip_adds = int(pos.get("dip_add_count", 0))
                    if forbid_avg_down or (not allow_dip_add):
                        action = "HOLD"
                        qty = 0
                        raw_tier = ""
                        risk_notes.append(f"当前浮亏{pnl_pct:+.1f}%，已按风控拦截亏损加仓")
                    elif hard_stop_hit or pnl_pct < dip_max_dd:
                        action = "HOLD"
                        qty = 0
                        raw_tier = ""
                        risk_notes.append(f"浮亏{pnl_pct:+.1f}%已超结构补仓底线({dip_max_dd:.1f}%)，严禁破位摊平")
                    elif dip_adds >= max_dip_adds:
                        action = "HOLD"
                        qty = 0
                        raw_tier = ""
                        risk_notes.append(f"该标的已完成{dip_adds}次计划内低吸补仓(上限{max_dip_adds}次)，不再加码")
                    elif pnl_pct > dip_min_dd:
                        action = "HOLD"
                        qty = 0
                        raw_tier = ""
                        risk_notes.append(f"浮亏仅{pnl_pct:+.1f}%尚未回撤到计划补仓区({dip_min_dd:.1f}%~{dip_max_dd:.1f}%)，先持股等待")
                    else:
                        # 合法计划内结构低吸补仓：默认限制为 C_PROBE 轻仓补单控制风险
                        is_dip_add = True
                        if raw_tier == "A_SNIPER":
                            raw_tier = "C_PROBE"
                        risk_notes.append(f"计划内结构低吸补仓({dip_adds + 1}/{max_dip_adds}次,浮亏{pnl_pct:+.1f}%)")

            # 1.45 【v5.2 防追高乖离率铁闸】：拦截高位追买 BUY 与非低吸补仓 ADD，自动转潜伏线等回踩！
            anti_chase_trap: Optional[Dict[str, Any]] = None
            if action == "BUY" or (action == "ADD" and not is_dip_add):
                m5_d = q.get("ma5_dev_pct")
                m20_d = q.get("ma20_dev_pct")
                r5_d = q.get("ret_5d_pct")
                atr_v = q.get("atr14_pct")
                chase_reasons: List[str] = []
                if m5_d is not None and float(m5_d) > anti_chase_ma5:
                    chase_reasons.append(f"偏离MA5达+{float(m5_d):.1f}%>{anti_chase_ma5:.1f}%")
                if m20_d is not None and float(m20_d) > anti_chase_ma20:
                    chase_reasons.append(f"偏离MA20达+{float(m20_d):.1f}%>{anti_chase_ma20:.1f}%")
                if r5_d is not None and atr_v is not None and float(atr_v) > 0 and float(r5_d) > float(atr_v) * anti_chase_ret5_mult:
                    chase_reasons.append(f"近5日已涨+{float(r5_d):.1f}%>{anti_chase_ret5_mult:.1f}×ATR")
                if chase_reasons:
                    ma_candidates = [
                        float(p)
                        for p in (q.get("ma5"), q.get("ma10"))
                        if p and 0 < float(p) < live_price * 0.995
                    ]
                    pullback_p = round(max(ma_candidates) if ma_candidates else live_price * 0.975, 3)
                    anti_chase_trap = {
                        "symbol": sym,
                        "op": "<=",
                        "target_price": pullback_p,
                        "note": "防追高自动潜伏等回踩低吸",
                    }
                    action = "HOLD" if is_held else "WATCH"
                    qty = 0
                    raw_tier = ""
                    risk_notes.append(f"防追高拦截({'、'.join(chase_reasons)})，已自动转为≤{pullback_p:.3f}潜伏等回踩")

            # 1.5 可选硬次数上限（默认 enforce_hard_trade_cap=false，不锁死，交给独立审慎思考复核把关）
            if enforce_hard_cap:
                if action in {"BUY", "ADD"} and quota_left <= 0:
                    action = "HOLD" if is_held else "WATCH"
                    qty = 0
                    risk_notes.append(f"交易额度已达硬上限({max_daily_trades})，已锁死")
                elif action in {"SELL", "REDUCE"} and quota_left <= 0 and not is_urgent:
                    action = "HOLD"
                    qty = 0
                    risk_notes.append(f"交易额度已达硬上限({max_daily_trades})，非紧急止损暂不操作")

            # 2. 买入/加仓硬风控（按 A/B/C 三档仓位动态预算）
            if action in {"BUY", "ADD"}:
                if is_cb:
                    prem = q.get("premium_pct")
                    if prem is None and fail_closed_missing_prem:
                        action = "HOLD" if is_held else "WATCH"
                        qty = 0
                        risk_notes.append("跨境IOPV溢价率MISSING，硬风控禁止建议买入")
                    elif prem is not None and float(prem) > max_prem:
                        action = "HOLD" if is_held else "WATCH"
                        qty = 0
                        risk_notes.append(f"跨境溢价率{float(prem):+.2f}%>{max_prem:.1f}%，硬风控熔断")

                if action in {"BUY", "ADD"}:
                    # 大盘状态机强制限制最高仓位档位（如 BEAR 下最多 C_PROBE）
                    if market_regime:
                        clamped_tier, was_clamped = self._clamp_tier_by_regime(raw_tier, regime_max_tier)
                        if was_clamped:
                            risk_notes.append(f"大盘{regime_state}状态限制档位({raw_tier}→{clamped_tier})")
                            raw_tier = clamped_tier

                    eff_ratio = min(max_ratio, self._tier_ratio(raw_tier))
                    tier_budget = total_assets * eff_ratio
                    if action == "ADD" and pos is not None:
                        cur_mv = int(pos.get("total_qty", 0)) * live_price
                        room = max(0.0, total_assets * max_total_sym_ratio - cur_mv)
                        tier_budget = min(tier_budget, room)

                    # v5.2 硬风控：大盘总仓位帽 & 单一宏观风险簇暴露帽 & 小资金1手适配
                    sym_cluster = str(q.get("risk_cluster") or get_risk_cluster(meta.get("category", ""), custom_clusters))
                    sym_room = max(0.0, total_assets * max_total_sym_ratio - (int(pos.get("total_qty", 0)) * live_price if (action == "ADD" and pos is not None) else 0.0))
                    regime_room = max(0.0, total_assets * regime_max_exp - projected_mv) if market_regime else tier_budget
                    cluster_room = max(0.0, total_assets * max_cluster_ratio - cluster_mv.get(sym_cluster, 0.0))
                    cash_room = max(0.0, remaining_cash - min_buffer)
                    max_budget = min(tier_budget, sym_room, regime_room, cluster_room, cash_room)
                    one_lot_cost = live_price * lot_size

                    # 1000元级小资金适配：若非 BEAR 且 1 手在单标/风险簇/大盘/现金硬帽内，允许按 1 手最小单位下放
                    small_cap_one_lot = False
                    if (
                        max_budget < one_lot_cost
                        and total_assets <= 1500.0
                        and regime_state != "BEAR"
                        and one_lot_cost <= min(total_assets * max_ratio, sym_room, regime_room, cluster_room) + 1e-6
                    ):
                        one_lot_fee = float(estimate_commission_fn(one_lot_cost))
                        if (remaining_cash - one_lot_cost - one_lot_fee) >= min_buffer - 1e-6:
                            max_budget = one_lot_cost
                            small_cap_one_lot = True

                    if qty < lot_size or qty % lot_size != 0:
                        qty = int((max_budget // one_lot_cost) * lot_size)
                    order_amt = live_price * qty
                    fee = float(estimate_commission_fn(order_amt))
                    if qty < lot_size or order_amt > max_budget + 1e-6 or (remaining_cash - order_amt - fee) < min_buffer - 1e-6:
                        affordable_lots = int((max_budget // one_lot_cost) * lot_size)
                        if affordable_lots >= lot_size:
                            est_amt = live_price * affordable_lots
                            est_fee = float(estimate_commission_fn(est_amt))
                            if (remaining_cash - est_amt - est_fee) >= min_buffer - 1e-6:
                                qty = affordable_lots
                                order_amt = est_amt
                                fee = est_fee
                                if small_cap_one_lot:
                                    risk_notes.append(f"小资金按1手最小单位适配({qty}份,约{est_amt:.0f}元)")
                                elif market_regime and regime_room <= tier_budget + 1e-6 and regime_room <= cluster_room + 1e-6:
                                    risk_notes.append(f"受大盘{regime_state}总仓位上限({int(regime_max_exp*100)}%)约束校准为{qty}份")
                                elif cluster_room <= tier_budget + 1e-6:
                                    risk_notes.append(f"受「{sym_cluster}」风险簇上限({int(max_cluster_ratio*100)}%)约束校准为{qty}份")
                                else:
                                    risk_notes.append(f"已按{raw_tier}({int(eff_ratio*100)}%)仓位与现金缓冲校准为{qty}份")
                            else:
                                action = "HOLD" if is_held else "WATCH"
                                qty = 0
                                risk_notes.append(f"1手需{one_lot_cost:.0f}元，叠加佣金与缓冲后现金不足，已降级观望")
                        else:
                            action = "HOLD" if is_held else "WATCH"
                            qty = 0
                            if market_regime and regime_room < one_lot_cost:
                                risk_notes.append(f"大盘{regime_state}状态总仓位上限({int(regime_max_exp*100)}%)已满，硬风控拦截新开仓")
                            elif cluster_room < one_lot_cost:
                                risk_notes.append(f"「{sym_cluster}」风险簇暴露已达上限({int(max_cluster_ratio*100)}%)，硬风控拦截防同涨同跌")
                            else:
                                risk_notes.append(f"1手需{one_lot_cost:.0f}元超过可用预算({max_budget:.0f}元)，已降级观望")
                    elif small_cap_one_lot:
                        risk_notes.append(f"小资金按1手最小单位适配({qty}份,约{order_amt:.0f}元)")

                if action in {"BUY", "ADD"} and require_sl_tp:
                    atr_sl, atr_tp = self._atr_default_sl_tp(live_price, q.get("atr14_pct"))
                    if sl is None or sl >= live_price:
                        sl = atr_sl
                    if tp is None or tp <= live_price:
                        tp = atr_tp

                if action in {"BUY", "ADD"}:
                    remaining_cash = max(0.0, remaining_cash - order_amt - fee)
                    projected_mv += order_amt
                    cluster_mv[sym_cluster] = cluster_mv.get(sym_cluster, 0.0) + order_amt
                    quota_left = max(0, quota_left - 1)

            # 3. 卖出/减仓 T+0 / T+1 严格隔离 + 修复 100 份持仓 REDUCE 变相清仓 Bug
            elif action in {"SELL", "REDUCE"} and pos is not None:
                avail = int(pos.get("available_qty", 0))
                locked = int(pos.get("locked_qty", 0))
                if avail <= 0:
                    action = "T1_LOCKED_ALERT"
                    qty = 0
                    risk_notes.append(f"T+1今日新买{locked}份冻结不可卖，请做好次日开盘风控预案")
                elif action == "REDUCE" and avail <= lot_size:
                    if hard_stop_hit:
                        action = "SELL"
                        qty = avail
                        risk_notes.append(f"仅持1手({avail}份)无法减半，触及硬止损转为全仓SELL")
                    else:
                        action = "HOLD"
                        qty = 0
                        raw_tier = ""
                        risk_notes.append(f"仅持1手({avail}份)无法分批减仓，维持HOLD（如需离场请全仓SELL）")
                else:
                    if qty <= 0 or qty % lot_size != 0 or qty > avail:
                        qty = avail if action == "SELL" else max(lot_size, (avail // (2 * lot_size)) * lot_size)
                        qty = min(qty, avail)
                    if action == "REDUCE" and qty >= avail:
                        action = "SELL"
                        risk_notes.append("减仓份数等于全部可卖，已规范化为全仓SELL")
                    quota_left = max(0, quota_left - 1)

            else:
                qty = 0
                raw_tier = ""

            validated_list.append(
                {
                    "symbol": sym,
                    "name": q["name"],
                    "holding_status": c["holding_label"],
                    "t_rule": "T+0" if is_t0 else "T+1",
                    "action": action,
                    "is_dip_add": bool(is_dip_add and action == "ADD"),
                    "position_tier": raw_tier if action in {"BUY", "ADD"} else "",
                    "hard_stop_hit": hard_stop_hit,
                    "effective_stop": c.get("effective_stop"),
                    "stop_gap_pct": c.get("stop_gap_pct"),
                    "ref_price": live_price,
                    "suggested_qty": qty,
                    "stop_loss": sl if sl else (pos.get("stop_loss") if pos else None),
                    "take_profit": tp if tp else (pos.get("take_profit") if pos else None),
                    "key_levels": str(raw.get("key_levels") or "").strip()[:80],
                    "watch_trigger": str(raw.get("watch_trigger") or "").strip()[:120],
                    "news_impact": str(raw.get("news_impact") or "无新增新闻").strip()[:16],
                    "news_analysis": str(raw.get("news_analysis") or "本轮暂无新增强相关新闻").strip()[:130],
                    "decision_reason": str(raw.get("decision_reason") or ("、".join(c.get("reasons", [])) or "维持纪律观望")).strip()[:220],
                    "risk_note": "；".join(risk_notes),
                    "anti_chase_trap": anti_chase_trap,
                    "confidence": round(max(0.0, min(1.0, float(raw.get("confidence", 0.5) or 0.5))), 2),
                }
            )
        return validated_list

    def _build_fallback_analysis(
        self,
        candidates: List[Dict[str, Any]],
        portfolio_state: Dict[str, Any],
        valuation: Dict[str, Any],
        estimate_commission_fn: Any,
        err_msg: str,
    ) -> Dict[str, Any]:
        """当 DeepSeek 未配置或临时超时时的确定性降级战报：仅真破硬止损才发卖出军令，其余只提醒绝不盲卖。"""
        raw_recs: List[Dict[str, Any]] = []
        positions = portfolio_state.get("positions", {})
        for c in candidates:
            sym = c["symbol"]
            q = c["quote"]
            pos = positions.get(sym)
            is_held = bool(pos and int(pos.get("total_qty", 0)) > 0)
            action = "HOLD" if is_held else "WATCH"
            # 安全铁律：AI 超时降级时，严禁因大盘下跌/普通告警盲目清仓；仅真实跌破硬止损/移动保本线才发 SELL
            if is_held and c.get("hard_stop_hit"):
                action = "SELL"
            reason_base = "、".join(c.get("reasons", [])) or "定时巡检汇总"
            if is_held and action == "HOLD" and c.get("urgent"):
                reason_base = f"{reason_base}（⚠️AI大脑临时超时降级，未破硬止损不盲下卖单，请主人留意盘面）"
            raw_recs.append(
                {
                    "symbol": sym,
                    "action": action,
                    "suggested_qty": int(pos.get("available_qty", 0)) if (pos and action == "SELL") else 0,
                    "news_impact": "待AI恢复",
                    "news_analysis": f"DeepSeek 暂不可用({err_msg[:30]})，已切换本地硬风控降级",
                    "decision_reason": reason_base,
                }
            )
        validated = self._validate_and_normalize_recommendations(
            raw_recs, candidates, portfolio_state, valuation, estimate_commission_fn
        )
        return {
            "market_mood": f"⚠️ AI 大脑临时超时({err_msg[:26]})，本地硬风控降级模式（仅真破硬止损才发卖单）",
            "news_summary": f"DeepSeek 调用异常降级: {err_msg[:50]}",
            "recommendations": validated,
            "deliberation_overall": f"⚠️ AI 大脑临时超时({err_msg[:24]})，已切换本地硬风控降级：仅真破硬止损放行，不盲目清仓",
            "meow_diary": "大脑临时掉线了一秒，本喵绝不瞎指挥，只有真破硬止损才拉警报喵~",
            "fallback": True,
        }

    def deliberate_actions(
        self,
        validated_recs: List[Dict[str, Any]],
        trade_pace_info: str,
        indices_markdown: str,
        portfolio_summary: str,
        kline_and_tape: str,
        fresh_news_markdown: str,
        global_markets: str = "",
        intraday_plan: str = "",
        model_memory: str = "",
        total_assets: float = 0.0,
        cash_available: float = 0.0,
        quant_board: str = "",
        market_regime: Optional[Dict[str, Any]] = None,
        current_market_value: float = 0.0,
        portfolio_state: Optional[Dict[str, Any]] = None,
        quotes: Optional[Dict[str, Dict[str, Any]]] = None,
        estimate_commission_fn: Any = None,
    ) -> tuple[List[Dict[str, Any]], str, List[Dict[str, Any]]]:
        """CRO 首席风控与仓位校准：硬止损铁血豁免否决、支持 APPROVE / AUTO_TRAP / REJECT 三态裁决与仓位档位校准。"""
        if not bool(self.risk_cfg.get("require_deliberation_on_action", True)):
            return validated_recs, "", []

        actionable = [r for r in validated_recs if str(r.get("action", "")).upper() in {"BUY", "ADD", "SELL", "REDUCE"}]
        if not actionable:
            return validated_recs, "", []

        # 极速直通：若所有行动单均为已确认的硬止损/极端崩盘卖出（CRO 铁律不可否决），直接免调第二次 LLM 节省 15~25 秒！
        if all(bool(r.get("hard_stop_hit")) and str(r.get("action", "")).upper() in {"SELL", "REDUCE"} for r in actionable):
            updated_fast: List[Dict[str, Any]] = []
            for r in validated_recs:
                rec = dict(r)
                if bool(rec.get("hard_stop_hit")) and str(rec.get("action", "")).upper() in {"SELL", "REDUCE"}:
                    rec["deliberation_verdict"] = "APPROVE"
                    rec["deliberation_summary"] = "已确认触及硬止损/移动保本线，铁律极速直通放行护本金喵~"
                updated_fast.append(rec)
            return updated_fast, "硬止损铁律极速直通放行（免二次等待）", []

        if not self.deliberation_prompt_path.exists():
            return validated_recs, "", []

        # 瘦身 CRO 上下文：仅传涉及行动标的的 K 线区块，减少 ~60% 无关 Token 加速响应
        action_syms = {str(r["symbol"]).zfill(6) for r in actionable}
        trimmed_kline = kline_and_tape
        if kline_and_tape and "**" in kline_and_tape:
            blocks = re.split(r"(?=\*\*[^*\n]+\(\d{6}\|)", kline_and_tape)
            kept = [b.strip() for b in blocks if b.strip() and any(f"({s}|" in b for s in action_syms)]
            if kept:
                trimmed_kline = "\n".join(kept)

        proposed_lines: List[str] = []
        for r in actionable:
            tier_s = f" [{r['position_tier']}]" if r.get("position_tier") else ""
            if r.get("hard_stop_hit"):
                hard_s = " [⚠️硬止损已触达，铁律放行]"
            elif r.get("effective_stop") and r.get("stop_gap_pct") is not None:
                hard_s = f" [未破硬止损: 止损{float(r['effective_stop']):.3f}, 现价还高于止损{float(r['stop_gap_pct']):+.2f}%, 严禁误称已破止损]"
            else:
                hard_s = ""
            proposed_lines.append(
                f"- {r['name']}({r['symbol']}) | {r['holding_status']} | {r['t_rule']} | 拟执行: {r['action']}{tier_s}{hard_s} "
                f"{r['suggested_qty']}份 @ {r['ref_price']:.3f} (止损 {r.get('stop_loss')} / 止盈 {r.get('take_profit')})\n"
                f"  主脑理由: {r.get('decision_reason', '-')} | 关键位: {r.get('key_levels') or '-'} | 新闻({r.get('news_impact', '-')}): {r.get('news_analysis', '-')}"
            )
        template = self.deliberation_prompt_path.read_text(encoding="utf-8")
        replacements = {
            "{{proposed_actions}}": "\n".join(proposed_lines),
            "{{trade_pace_info}}": trade_pace_info,
            "{{market_indices}}": indices_markdown,
            "{{quant_board}}": quant_board or "- 暂无量化状态机与动量排位数据",
            "{{global_markets}}": global_markets or "- 暂无",
            "{{intraday_plan}}": intraday_plan or "- 暂无今日盘前/盘中计划",
            "{{portfolio_summary}}": portfolio_summary,
            "{{kline_and_tape}}": trimmed_kline,
            "{{fresh_news}}": self._truncate_lines(fresh_news_markdown or "", 1200),
            "{{model_memory}}": self._truncate_lines(model_memory or "- 暂无长期备忘录", 900),
        }
        prompt = template
        for k, v in replacements.items():
            prompt = prompt.replace(k, v)

        auto_traps: List[Dict[str, Any]] = []
        lot_size = int(self.risk_cfg.get("min_lot_size", 100))
        min_buffer = float(self.risk_cfg.get("min_cash_buffer", 10.00))
        max_ratio = float(self.risk_cfg.get("max_single_position_ratio", 0.50))
        max_total_sym_ratio = float(self.risk_cfg.get("max_total_single_symbol_ratio", 0.60))
        max_cluster_ratio = float(self.quant_cfg.get("max_risk_cluster_ratio", 0.60))
        custom_clusters = dict(self.quant_cfg.get("risk_clusters") or {})
        positions_map = (portfolio_state or {}).get("positions", {})
        quotes_map = quotes or {}
        comm_fn = estimate_commission_fn or (lambda amt: round(max(amt * 0.0001, 0.10), 2) if amt > 0 else 0.0)

        # 初始化 CRO 复核期动态暴露跟踪（严格防多笔买单或调档绕过风险簇/单标的/现金上限）
        proj_mv = float(current_market_value)
        rem_cash = float(cash_available)
        cluster_mv: Dict[str, float] = {}
        for psym, pinfo in positions_map.items():
            pqty = int(pinfo.get("total_qty", 0))
            if pqty <= 0:
                continue
            p_meta = self.etf_meta.get(psym, {})
            p_cluster = get_risk_cluster(p_meta.get("category", ""), custom_clusters)
            p_live = float(quotes_map.get(psym, {}).get("price") or pinfo.get("avg_cost") or 0.0)
            cluster_mv[p_cluster] = cluster_mv.get(p_cluster, 0.0) + pqty * p_live
        try:
            raw = self._call_deepseek_json(
                system_role=(
                    "你是火箭喵喵首席风控与仓位校准官(CRO)：硬止损铁血放行、严防低位错杀与追高，善用 AUTO_TRAP 等回踩低吸。"
                    "必须只输出合法 JSON 对象。"
                ),
                prompt=prompt,
                max_tokens=self.cro_max_tokens,
                model_override=self.fast_model,
                timeout_override=min(18.0, self.timeout_seconds),
                total_budget_override=self.cro_total_budget_seconds,
                tag="cro",
            )
            overall = str(raw.get("overall_thought") or "已完成 CRO 仓位与风控校准喵~").strip()[:140]
            verdict_map: Dict[str, Dict[str, Any]] = {}
            for v in raw.get("verdicts") or []:
                if isinstance(v, dict) and v.get("symbol"):
                    verdict_map[str(v["symbol"]).strip().zfill(6)] = v

            updated: List[Dict[str, Any]] = []
            for r in validated_recs:
                rec = dict(r)
                act = str(rec.get("action", "")).upper()
                if act in {"BUY", "ADD", "SELL", "REDUCE"}:
                    v = verdict_map.get(str(rec["symbol"]).zfill(6), {})
                    verdict = str(v.get("verdict", "APPROVE")).strip().upper()
                    if verdict == "WAIT_LIMIT":
                        verdict = "AUTO_TRAP"
                    if verdict not in {"APPROVE", "AUTO_TRAP", "REJECT"}:
                        verdict = "APPROVE"

                    # 铁律豁免：已触及硬止损/移动保本线的卖出指令，严禁 CRO 心软否决！
                    if rec.get("hard_stop_hit") and act in {"SELL", "REDUCE"} and verdict != "APPROVE":
                        verdict = "APPROVE"
                        thinking = "触及硬止损/移动保本线，铁律强制放行保护本金，绝不幻想扛单喵~"
                    else:
                        thinking = str(v.get("thinking_summary") or overall).strip()[:200]

                    is_special = bool(v.get("is_special_case", False))
                    limit_p = _opt_float(v.get("limit_price"))
                    final_tier = str(v.get("final_tier") or "").strip().upper()
                    rec["deliberation_verdict"] = verdict
                    rec["deliberation_summary"] = thinking
                    rec["is_special_case"] = is_special

                    if verdict == "APPROVE" and act in {"BUY", "ADD"}:
                        use_tier = rec.get("position_tier") or "B_STANDARD"
                        if final_tier in {"A_SNIPER", "B_STANDARD", "C_PROBE"}:
                            use_tier = final_tier
                        if market_regime:
                            use_tier, _ = self._clamp_tier_by_regime(
                                use_tier, str(market_regime.get("max_allowed_tier", "A_SNIPER"))
                            )
                        rec["position_tier"] = use_tier
                        ref_p = float(rec.get("ref_price") or 0.0)
                        if total_assets > 0 and ref_p > 0:
                            sym_z = str(rec["symbol"]).zfill(6)
                            meta_s = self.etf_meta.get(sym_z, {})
                            sym_cluster = str(
                                quotes_map.get(sym_z, {}).get("risk_cluster")
                                or get_risk_cluster(meta_s.get("category", ""), custom_clusters)
                            )
                            reg_cap = float(market_regime.get("max_portfolio_ratio", 0.90)) if market_regime else 0.90
                            reg_state = str(market_regime.get("state", "RANGE")).upper() if market_regime else "RANGE"
                            reg_room = max(0.0, total_assets * reg_cap - proj_mv) if market_regime else max(0.0, rem_cash - min_buffer)
                            cluster_room = max(0.0, total_assets * max_cluster_ratio - cluster_mv.get(sym_cluster, 0.0))
                            pos_s = positions_map.get(sym_z)
                            cur_sym_mv = int(pos_s.get("total_qty", 0)) * ref_p if (act == "ADD" and pos_s) else 0.0
                            sym_room = max(0.0, total_assets * max_total_sym_ratio - cur_sym_mv)
                            tier_cap = total_assets * min(max_ratio, self._tier_ratio(use_tier))
                            cash_room = max(0.0, rem_cash - min_buffer)
                            eff_budget = min(tier_cap, reg_room, cluster_room, sym_room, cash_room)
                            one_lot_cost = ref_p * lot_size
                            if (
                                eff_budget < one_lot_cost
                                and total_assets <= 1500.0
                                and reg_state != "BEAR"
                                and one_lot_cost <= min(total_assets * max_ratio, reg_room, cluster_room, sym_room) + 1e-6
                                and (rem_cash - one_lot_cost - float(comm_fn(one_lot_cost))) >= min_buffer - 1e-6
                            ):
                                eff_budget = one_lot_cost
                            if final_tier in {"A_SNIPER", "B_STANDARD", "C_PROBE"} or int(rec.get("suggested_qty", 0)) * ref_p > eff_budget + 1e-6:
                                new_qty = int((eff_budget // one_lot_cost) * lot_size)
                            else:
                                new_qty = int(rec.get("suggested_qty", 0))
                            if new_qty >= lot_size:
                                order_amt = new_qty * ref_p
                                fee = float(comm_fn(order_amt))
                                if (rem_cash - order_amt - fee) < min_buffer - 1e-6:
                                    new_qty = max(0, new_qty - lot_size)
                                    order_amt = new_qty * ref_p
                                    fee = float(comm_fn(order_amt)) if new_qty > 0 else 0.0
                            if new_qty >= lot_size:
                                rec["suggested_qty"] = new_qty
                                proj_mv += order_amt
                                cluster_mv[sym_cluster] = cluster_mv.get(sym_cluster, 0.0) + order_amt
                                rem_cash = max(0.0, rem_cash - order_amt - fee)
                            else:
                                is_held_label = "已持仓" in str(rec.get("holding_status", ""))
                                rec["action"] = "HOLD" if is_held_label else "WATCH"
                                rec["suggested_qty"] = 0
                                rec["position_tier"] = ""
                                note_add = f"CRO调档后超出「{sym_cluster}」风险簇/总仓位/现金硬帽，已降级观望"
                                rec["risk_note"] = (rec.get("risk_note", "") + "；" + note_add).strip("；")
                    elif verdict == "AUTO_TRAP":
                        rec["original_proposed_action"] = act
                        tgt_p = limit_p or round(float(rec["ref_price"]) * (0.988 if act in {"BUY", "ADD"} else 1.012), 3)
                        rec["wait_limit_price"] = tgt_p
                        op = "<=" if act in {"BUY", "ADD"} else ">="
                        trap_note = str(v.get("trap_note") or f"CRO自动潜伏({act})").strip()[:50]
                        auto_traps.append({"symbol": rec["symbol"], "op": op, "target_price": tgt_p, "note": trap_note})
                        is_held_label = "已持仓" in str(rec.get("holding_status", ""))
                        rec["action"] = "HOLD" if is_held_label else "WATCH"
                        rec["suggested_qty"] = 0
                    elif verdict == "REJECT":
                        rec["original_proposed_action"] = act
                        is_held_label = "已持仓" in str(rec.get("holding_status", ""))
                        rec["action"] = "HOLD" if is_held_label else "WATCH"
                        rec["suggested_qty"] = 0
                updated.append(rec)
            return updated, overall, auto_traps
        except Exception as exc:
            logger.warning("CRO 风控校准调用异常（保留主脑建议）: %s", exc)
            for r in validated_recs:
                if str(r.get("action", "")).upper() in {"BUY", "ADD", "SELL", "REDUCE"}:
                    r["deliberation_verdict"] = "FALLBACK"
                    r["deliberation_summary"] = "CRO 临时超时，按主操盘手硬风控参数执行喵~"
            return validated_recs, "CRO 临时超时，已按硬风控铁闸放行", []

    def _sanitize_ai_traps(self, raw_traps: Any) -> List[Dict[str, Any]]:
        cleaned: List[Dict[str, Any]] = []
        for t in (raw_traps or [])[:4]:
            if not isinstance(t, dict):
                continue
            sym = str(t.get("symbol", "") or "").strip().zfill(6)
            tgt = _opt_float(t.get("target_price"))
            if sym in self.etf_meta and tgt:
                op = "<=" if str(t.get("op", "<=")).strip() in {"<=", "<", "跌破", "低于", "低吸"} else ">="
                cleaned.append({"symbol": sym, "op": op, "target_price": tgt, "note": str(t.get("note") or "AI潜伏狙击").strip()[:50]})
        return cleaned

    def _sanitize_adjust_stops(
        self,
        raw_adjusts: Any,
        portfolio_state: Dict[str, Any],
        quotes: Dict[str, Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        """仅允许 AI 主动上移/收紧已持仓的止损线锁利，绝不允许放宽/下移止损线！"""
        positions = portfolio_state.get("positions", {})
        cleaned: List[Dict[str, Any]] = []
        for item in (raw_adjusts or [])[:4]:
            if not isinstance(item, dict):
                continue
            sym = str(item.get("symbol", "") or "").strip().zfill(6)
            pos = positions.get(sym)
            if not pos or int(pos.get("total_qty", 0)) <= 0:
                continue
            new_sl = _opt_float(item.get("new_stop_loss"))
            old_sl = float(pos.get("stop_loss") or 0.0)
            live_p = float(quotes.get(sym, {}).get("price") or 0.0)
            # 硬铁律：只能严格上移止损，且必须低于当前价至少 1%
            if new_sl and live_p > 0 and new_sl > old_sl + 0.002 and new_sl < live_p * 0.99:
                cleaned.append(
                    {
                        "symbol": sym,
                        "name": str(pos.get("name", sym)),
                        "old_stop_loss": round(old_sl, 3),
                        "new_stop_loss": round(new_sl, 3),
                        "reason": str(item.get("reason") or "利润垫厚上移止损锁利").strip()[:60],
                    }
                )
        return cleaned

    def analyze_candidates_with_news(
        self,
        current_time: str,
        push_reason: str,
        snapshot: Dict[str, Any],
        candidates: List[Dict[str, Any]],
        candidate_table: str,
        kline_and_tape: str,
        fresh_news: Dict[str, Any],
        portfolio_state: Dict[str, Any],
        valuation: Dict[str, Any],
        portfolio_summary: str,
        recent_journal: str,
        estimate_commission_fn: Any,
        quota_stats: Optional[Dict[str, Any]] = None,
        model_memory: str = "",
        intraday_plan: str = "",
    ) -> Dict[str, Any]:
        q_stats = quota_stats or {"executed_this_week": 0, "executed_today": 0, "weekly_target": int(self.risk_cfg.get("weekly_trade_target", 5))}
        w_used = int(q_stats.get("executed_this_week", q_stats.get("used", 0)))
        w_target = int(q_stats.get("weekly_target", 5))
        t_used = int(q_stats.get("executed_today", 0))
        pace_hint = (
            "本周操作已达/超过参考节奏，非硬止损或 A 级大机会优先按兵不动"
            if w_used >= w_target
            else "坚持独立主权低频波段原则：平庸震荡观望并自主布控 ai_traps 潜伏线，高确定性机会按 C/B/A 档果断下军令"
        )
        trade_pace_info = (
            f"- 本周实盘已成交 {w_used} 笔（今日 {t_used} 笔），建议参考节奏：约 {w_target} 笔/周（不设死上限，大机会果断出击）。\n"
            f"- 节奏提示：{pace_hint}。"
        )
        global_md = snapshot.get("global_markdown", "- 暂无")
        quant_board_md = snapshot.get("quant_board_markdown", "- 暂无量化状态机与动量排位数据")
        market_regime = snapshot.get("market_regime")
        prompt = self._build_analysis_prompt(
            current_time=current_time,
            push_reason=push_reason,
            indices_markdown=snapshot.get("indices_markdown", "-"),
            global_markets=global_md,
            watchlist_breadth=snapshot.get("watchlist_breadth_markdown", "-"),
            intraday_plan=intraday_plan,
            portfolio_summary=portfolio_summary,
            candidate_table=candidate_table,
            kline_and_tape=kline_and_tape,
            fresh_news_markdown=fresh_news.get("markdown", "无新增新闻"),
            missing_sources_summary=snapshot.get("missing_sources_summary", "- 无"),
            recent_journal=recent_journal,
            trade_pace_info=trade_pace_info,
            model_memory=model_memory,
            quant_board=quant_board_md,
        )
        try:
            raw = self._call_deepseek_json(
                system_role=(
                    "你是火箭喵喵（Rocket-Meow）v5.0 量化增强波段操盘手：尊重程序化大盘状态机与28只ETF动量质量排位，"
                    "聚焦事件催化定性、识破利好兑现与份额背离陷阱，严格遵守风控边界；必须只输出合法 JSON 对象。"
                ),
                prompt=prompt,
            )
            validated = self._validate_and_normalize_recommendations(
                raw_recs=raw.get("recommendations") or [],
                candidates=candidates,
                portfolio_state=portfolio_state,
                valuation=valuation,
                estimate_commission_fn=estimate_commission_fn,
                daily_trades_used=t_used,
                market_regime=market_regime,
                quotes=snapshot.get("quotes"),
            )
            # 核心防线：只要存在 BUY/ADD/SELL/REDUCE，必经 CRO 逆向魔鬼代言人审查（硬止损强制放行）
            validated, deliberation_overall, cro_traps = self.deliberate_actions(
                validated_recs=validated,
                trade_pace_info=trade_pace_info,
                indices_markdown=snapshot.get("indices_markdown", "-"),
                portfolio_summary=portfolio_summary,
                kline_and_tape=kline_and_tape,
                fresh_news_markdown=fresh_news.get("markdown", "无新增新闻"),
                global_markets=global_md,
                intraday_plan=intraday_plan,
                model_memory=model_memory,
                total_assets=float(valuation.get("total_assets", 0.0)),
                cash_available=float(portfolio_state.get("cash_available", 0.0)),
                quant_board=quant_board_md,
                market_regime=market_regime,
                current_market_value=float(valuation.get("market_value", 0.0)),
                portfolio_state=portfolio_state,
                quotes=snapshot.get("quotes"),
                estimate_commission_fn=estimate_commission_fn,
            )
            anti_chase_traps = [r["anti_chase_trap"] for r in validated if r.get("anti_chase_trap")]
            ai_traps = self._sanitize_ai_traps(raw.get("ai_traps")) + cro_traps + anti_chase_traps
            adjust_stops = self._sanitize_adjust_stops(
                raw.get("adjust_stops"), portfolio_state, snapshot.get("quotes", {})
            )
            return {
                "market_mood": str(raw.get("market_mood") or "盘面平稳波动，本喵继续睁大眼睛盯着喵~").strip()[:120],
                "news_summary": str(raw.get("news_summary") or "本轮没扒到新增大消息，纯资金和技术面波动喵~").strip()[:140],
                "recommendations": validated,
                "ai_traps": ai_traps,
                "adjust_stops": adjust_stops,
                "deliberation_overall": deliberation_overall,
                "meow_diary": str(raw.get("meow_diary") or "宁缺毋滥、看准敢重手，护好本喵的小鱼干喵~").strip()[:100],
                "fallback": False,
            }
        except Exception as exc:
            logger.error("DeepSeek 分析调用失败，启用本地规则降级输出: %s", exc)
            return self._build_fallback_analysis(
                candidates, portfolio_state, valuation, estimate_commission_fn, str(exc)
            )

    def analyze_eod_summary(
        self,
        current_time: str,
        indices_markdown: str,
        watchlist_movers: str,
        portfolio_summary: str,
        review_summary: str,
        day_news: str,
        model_memory: str = "",
    ) -> Dict[str, Any]:
        """15:05 盘后收盘深度总结（结合收盘指数、自选强弱、持仓、胜率统计与当日要闻）。"""
        if not self.eod_prompt_path.exists():
            return {
                "market_summary": "今日收盘整理完成，请查看上方指数与涨跌明细喵~",
                "holding_review": "持仓已同步收盘净值，保持低频波段耐心喵~",
                "tomorrow_plan": "明日 09:10 本喵会结合隔夜外盘发盘前早报，今晚好好休息喵~",
                "meow_diary": "收盘收工！不急不躁才能稳稳赚小鱼干喵~",
                "fallback": True,
            }
        template = self.eod_prompt_path.read_text(encoding="utf-8")
        replacements = {
            "{{current_time}}": current_time,
            "{{market_indices}}": indices_markdown,
            "{{watchlist_movers}}": watchlist_movers,
            "{{portfolio_summary}}": portfolio_summary,
            "{{review_summary}}": review_summary,
            "{{day_news}}": day_news,
            "{{model_memory}}": model_memory or "- 暂无长期备忘录",
        }
        prompt = template
        for k, v in replacements.items():
            prompt = prompt.replace(k, v)
        try:
            raw = self._call_deepseek_json(
                system_role="你是火箭喵喵盘后总结官，冷静复盘、鼓励低频波段耐心，只输出合法 JSON 对象。",
                prompt=prompt,
                max_tokens=self.max_tokens,
            )
            return {
                "market_summary": str(raw.get("market_summary") or "今日大盘已收盘，节奏以稳为主喵~").strip()[:180],
                "holding_review": str(raw.get("holding_review") or "持仓已按收盘价核对，继续守好止盈止损线喵~").strip()[:190],
                "tomorrow_plan": str(raw.get("tomorrow_plan") or "明日 09:10 看隔夜外盘再定开盘计划，不提前拍脑袋喵~").strip()[:190],
                "meow_diary": str(raw.get("meow_diary") or "收盘收工啦，明天继续稳扎稳打护住小鱼干喵~").strip()[:100],
                "fallback": False,
            }
        except Exception as exc:
            logger.warning("盘后 AI 总结生成失败，降级为纯数据复盘卡片: %s", exc)
            return {
                "market_summary": f"盘后 AI 总结临时超时({str(exc)[:26]})，以下为收盘真实数据与胜率统计。",
                "holding_review": "请结合下方收盘账本核对当前浮盈亏与守护线。",
                "tomorrow_plan": "明日 09:10 本喵准时推送盘前隔夜早报喵~",
                "meow_diary": "收盘收工，好好休息明天再战喵~",
                "fallback": True,
            }

    def evolve_model_memory(
        self,
        current_time: str,
        current_memory: str,
        market_and_movers: str,
        eod_summary: Dict[str, Any],
        review_details: str,
    ) -> Optional[Dict[str, Any]]:
        """每日盘后（或手动）调用大模型蒸馏更新 memo/model_memory.md 的近期主线与实战教训。"""
        if not self.api_key or not self.memory_evolve_prompt_path.exists():
            return None
        template = self.memory_evolve_prompt_path.read_text(encoding="utf-8")
        eod_text = (
            f"- 盘面复盘: {eod_summary.get('market_summary', '-')}\n"
            f"- 持仓诊断: {eod_summary.get('holding_review', '-')}\n"
            f"- 明日观察: {eod_summary.get('tomorrow_plan', '-')}"
        )
        replacements = {
            "{{current_time}}": current_time,
            "{{current_memory}}": current_memory,
            "{{market_and_movers}}": market_and_movers,
            "{{eod_summary}}": eod_text,
            "{{review_details}}": review_details,
        }
        prompt = template
        for k, v in replacements.items():
            prompt = prompt.replace(k, v)
        try:
            raw = self._call_deepseek_json(
                system_role="你是火箭喵喵的长期记忆蒸馏官，擅长去粗取精提炼硬核交易规律，必须只输出合法 JSON。",
                prompt=prompt,
                max_tokens=self.max_tokens,
            )
            market_regime = [str(x).strip() for x in (raw.get("market_regime") or []) if str(x).strip()]
            etf_lessons = [str(x).strip() for x in (raw.get("etf_lessons") or []) if str(x).strip()]
            change_summary = str(raw.get("change_summary") or "完成盘后记忆提炼与去重").strip()[:80]
            if not market_regime and not etf_lessons:
                return None
            return {
                "market_regime": market_regime,
                "etf_lessons": etf_lessons,
                "change_summary": change_summary,
            }
        except Exception as exc:
            logger.warning("模型长期记忆自动演进失败（保留原记忆不变）: %s", exc)
            return None

    # ------------------------------------------------------------------
    # 盘前隔夜情报早报分析引擎（火箭喵喵版）
    # ------------------------------------------------------------------
    def analyze_premarket_briefing(
        self,
        current_time: str,
        overnight_bundle: Dict[str, Any],
        catalyst_table: str,
        portfolio_summary: str,
        unlocked_info: str,
        recent_journal: str,
        overnight_global_markets: str = "- 暂未获取到隔夜外盘涨跌",
        model_memory: str = "",
        quant_board: str = "",
    ) -> Dict[str, Any]:
        """汇总前一晚至今早隔夜外盘真实数据、量化状态机与全量电报，生成火箭喵喵盘前开盘早报与预案。"""
        template = self.premarket_prompt_path.read_text(encoding="utf-8")
        replacements = {
            "{{risk_checklist}}": self._load_checklist(),
            "{{current_time}}": current_time,
            "{{total_scanned}}": str(overnight_bundle.get("total_scanned", 0)),
            "{{unlocked_info}}": unlocked_info or "无新增解冻持仓",
            "{{overnight_global_markets}}": overnight_global_markets or "- 暂未获取到隔夜外盘涨跌",
            "{{quant_board}}": quant_board or "- 暂无量化状态机与动量排位数据",
            "{{portfolio_summary}}": portfolio_summary,
            "{{catalyst_table}}": catalyst_table,
            "{{overnight_symbol_news}}": overnight_bundle.get("symbol_markdown", "- 暂无"),
            "{{overnight_macro_news}}": overnight_bundle.get("macro_markdown", "- 暂无"),
            "{{recent_journal}}": recent_journal,
            "{{model_memory}}": model_memory or "- 暂无长期备忘录",
        }
        prompt = template
        for k, v in replacements.items():
            prompt = prompt.replace(k, v)

        try:
            raw = self._call_deepseek_json(
                system_role=(
                    "你是火箭喵喵（Rocket-Meow）盘前情报官，既专业严谨又充满元气猫娘口吻。"
                    "必须严格区分自选 ETF 的 T+0 与 T+1 制度，并只输出合法 JSON 对象。"
                ),
                prompt=prompt,
            )
            # 规范化并强制校正 T+0 / T+1 与名称，防止模型幻觉
            opps: List[Dict[str, Any]] = []
            for item in (raw.get("watch_opportunities") or [])[:4]:
                if not isinstance(item, dict):
                    continue
                sym = str(item.get("symbol", "") or "").strip().zfill(6)
                if sym not in self.etf_meta:
                    continue
                meta = self.etf_meta[sym]
                opps.append(
                    {
                        "symbol": sym,
                        "name": meta.get("name", item.get("name") or sym),
                        "t_rule": "T+0" if meta.get("is_t0") else "T+1",
                        "holding_status": str(item.get("holding_status") or "未持仓")[:10],
                        "catalyst": str(item.get("catalyst") or "隔夜有正面催化").strip()[:70],
                        "open_plan": str(item.get("open_plan") or "开盘先看15分钟承接，不追高开喵~").strip()[:100],
                    }
                )

            warns: List[Dict[str, Any]] = []
            for item in (raw.get("risk_warnings") or [])[:3]:
                if not isinstance(item, dict):
                    continue
                sym = str(item.get("symbol", "") or "").strip().zfill(6)
                if sym not in self.etf_meta:
                    continue
                meta = self.etf_meta[sym]
                warns.append(
                    {
                        "symbol": sym,
                        "name": meta.get("name", item.get("name") or sym),
                        "t_rule": "T+0" if meta.get("is_t0") else "T+1",
                        "risk_reason": str(item.get("risk_reason") or "注意隔夜波动或高溢价回落").strip()[:75],
                        "action_plan": str(item.get("action_plan") or "按住爪子先避雷观察喵~").strip()[:75],
                    }
                )

            return {
                "overnight_overview": str(
                    raw.get("overnight_overview") or "早安主人！本喵把隔夜外盘和电报都翻完啦，开盘前先看清节奏再伸爪喵~"
                ).strip()[:100],
                "watch_opportunities": opps,
                "risk_warnings": warns,
                "held_strategy": str(
                    raw.get("held_strategy") or "开盘前 15 分钟波动最大，先看承接再决定动不动爪喵~"
                ).strip()[:110],
                "ai_traps": self._sanitize_ai_traps(raw.get("ai_traps")),
                "meow_diary": str(
                    raw.get("meow_diary") or "新的一天元气满满！背好小火箭，稳扎稳打守住小鱼干喵~"
                ).strip()[:80],
                "fallback": False,
            }
        except Exception as exc:
            logger.error("盘前早报 LLM 分析失败，启用本地降级早报: %s", exc)
            return {
                "overnight_overview": f"早安主人！本喵扫了 {overnight_bundle.get('total_scanned', 0)} 条隔夜快讯，但大模型临时打盹啦({str(exc)[:28]})，先奉上原始重点喵~",
                "watch_opportunities": [],
                "risk_warnings": [],
                "held_strategy": "请重点关注今日 09:30 开盘前 15 分钟量价与预设止损/止盈线，切忌集合竞价追高喵~",
                "meow_diary": "大脑稍微打了个盹，但本喵 09:30 准时开启每 2 分钟哨兵盯盘喵~",
                "fallback": True,
            }

    # ------------------------------------------------------------------
    # 飞书 AI 统一指令解析与安全写账路由（支持多笔买卖/清仓/军令复命/改止损/整账本同步/记忆备忘）
    # ------------------------------------------------------------------
    def route_user_instruction(
        self,
        user_text: str,
        portfolio_state: Dict[str, Any],
        pending_orders_context: str = "",
        live_quotes: Optional[Dict[str, Dict[str, Any]]] = None,
        chat_history: Optional[List[Dict[str, str]]] = None,
    ) -> Optional[Dict[str, Any]]:
        """将用户自然语言交由 AI 结合真实持仓与待执行军令做结构化意图解析；AI 只输出动作数组，由代码硬校验写账本。"""
        if not self.api_key:
            return None
        live_quotes = live_quotes or {}
        positions = portfolio_state.get("positions", {})
        pos_lines: List[str] = []
        for sym, pos in positions.items():
            lp = live_quotes.get(sym, {}).get("price")
            lp_s = f" 现价{float(lp):.3f}" if lp else ""
            pos_lines.append(
                f"- {sym} {pos.get('name', sym)}: 总{pos.get('total_qty', 0)}份(可卖{pos.get('available_qty', 0)}/冻结{pos.get('locked_qty', 0)}), "
                f"成本{float(pos.get('avg_cost', 0)):.3f}, 止损{pos.get('stop_loss')}, 止盈{pos.get('take_profit')}{lp_s}"
            )
        held_block = "\n".join(pos_lines) if pos_lines else "（当前空仓）"
        cash_val = float(portfolio_state.get("cash_available", 0.0))
        pool_brief = ", ".join(f"{x['symbol']}:{x['name']}" for x in self.etf_pool)
        hist_lines = []
        for turn in (chat_history or [])[-4:]:
            role = "主人" if turn.get("role") == "user" else "本喵"
            hist_lines.append(f"{role}: {str(turn.get('content', ''))[:120]}")
        hist_block = "\n".join(hist_lines) if hist_lines else "（无）"

        prompt = (
            "你是火箭喵喵的【AI 指令路由与账本解析器】。请结合主人当前真实持仓、待执行军令和对话上下文，判断主人这条消息是：\n"
            "- `EXECUTE_ACTIONS`：明确汇报已发生的实盘成交、军令复命、批量买卖/清仓、同步整个账本、改止损止盈、校准现金、取消/不执行军令、撤回上笔、或要求长期记住某条操盘纪律；\n"
            "- `NEED_CLARIFICATION`：主人明显是在汇报成交/修改账本，但缺少关键字段（例如没给成交价且没有 10 分钟内有效军令可引用、或试图复命已超时作废的军令、或标的歧义无法确定）；\n"
            "- `CHAT_ONLY`：纯咨询、提问、假设讨论（如「现在能买吗」「如果 0.65 卖了亏多少」「为什么看空通信」），严禁产出任何写账本动作！\n\n"
            "【绝对安全铁律】\n"
            "1. 任何提问句、假设句、商量句（包含「吗/要不要/能不能/如果/怎么看/值得吗/帮我算」等），必须输出 `mode: \"CHAT_ONLY\"` 且 `actions: []`！\n"
            "2. 多笔成交（如「通信ETF和科创ETF均已卖出，前者卖出成本0.65，后者1.330」）必须拆成多条动作放进 `actions` 数组！\n"
            "3. 简称消歧必须优先匹配【当前真实持仓】和【待执行军令】（例如持仓有 588230 科创200ETF华泰，说「科创ETF」必指 588230，绝不能选未持仓的 589160）！\n"
            "4. 若主人说「均已卖出/都卖了/全卖/清仓」未写份数，自动按该标的当前 `available_qty` 填写 `quantity` 并设 `sell_all: true`；口语里的「卖出成本 0.65」指的就是卖出成交价 `price: 0.65`！\n"
            "5. 若某条待执行军令已标注 `[已超时作废]`，严禁输出 `ACK_PENDING`！若主人只说「已执行」但军令已作废，输出 `NEED_CLARIFICATION` 提醒军令已超 10 分钟自动作废，请直接报标的和成交价；若主人已明确给出了具体标的和成交价（如「通信0.65卖了」），可直接输出 `SELL` 动作入账！\n"
            "6. 口头买卖若缺成交价且没有 10 分钟内有效军令可对应，严禁瞎编价格，必须输出 `NEED_CLARIFICATION` 在 `clarify_question` 里温和反问成交价！\n\n"
            "【合法 JSON 输出格式（只输出 JSON，不要 Markdown 代码块）】\n"
            "{\n"
            '  "mode": "EXECUTE_ACTIONS | NEED_CLARIFICATION | CHAT_ONLY",\n'
            '  "actions": [\n'
            '    // 支持的动作类型（可组合多条）：\n'
            '    // 1) 复命10分钟内有效军令: {"type": "ACK_PENDING", "index": 1, "symbol": "159695", "price": 0.652或null}\n'
            '    // 2) 取消/不执行军令: {"type": "CANCEL_PENDING", "index": 1或null(null表示全部取消), "symbol": "可选6位代码"}\n'
            '    // 3) 买入: {"type": "BUY", "symbol": "6位代码", "quantity": 100, "price": 1.015, "stop_loss": null, "take_profit": null, "buy_thesis": ""}\n'
            '    // 4) 卖出/清仓: {"type": "SELL", "symbol": "6位代码", "quantity": 100, "price": 0.65, "sell_all": true}\n'
            '    // 5) 整账本同步: {"type": "SYNC_PORTFOLIO", "cash": 618.9或null, "replace_all": true, "positions": [{"symbol": "6位代码", "quantity": 100, "avg_cost": null, "market_value": 137.2, "bought_today": false}]}\n'
            '    // 6) 改现金: {"type": "SET_CASH", "cash": 800.0}\n'
            '    // 7) 改止损止盈: {"type": "UPDATE_SL_TP", "symbol": "6位代码", "stop_loss": 1.18或null, "take_profit": 1.35或null}\n'
            '    // 8) 撤回上笔: {"type": "UNDO"}\n'
            '    // 9) 写入长期操盘记忆/纪律: {"type": "ADD_NOTE", "note": "简洁提炼的主人要求/纪律"}\n'
            "  ],\n"
            '  "clarify_question": "当 mode=NEED_CLARIFICATION 时用猫娘口吻礼貌追问缺失信息，否则留空字符串",\n'
            '  "brief_ack_note": "当 mode=EXECUTE_ACTIONS 时一句简短确认语（可留空）"\n'
            "}\n\n"
            f"【当前账本】可用现金: {cash_val:.2f} 元\n{held_block}\n\n"
            f"【近期军令状态（10分钟内有效，超时自动作废）】\n{pending_orders_context or '（暂无军令）'}\n\n"
            f"【最近对话上下文】\n{hist_block}\n\n"
            f"【自选 ETF 池】{pool_brief}\n\n"
            f"【主人最新消息】{user_text}"
        )
        try:
            res = self._call_deepseek_json(
                system_role="你是极度精准且严谨的交易指令路由器，宁缺毋滥绝不误写账本，必须只输出合法 JSON 对象。",
                prompt=prompt,
                max_tokens=self.router_max_tokens,
                model_override=self.fast_model,
                timeout_override=min(14.0, self.timeout_seconds),
                total_budget_override=self.router_total_budget_seconds,
                tag="router",
            )
            if isinstance(res, dict):
                return res
            return None
        except Exception as exc:
            logger.warning("AI 统一指令路由解析失败: %s", exc)
            return None

    def parse_natural_trade_message(self, user_text: str) -> Optional[Dict[str, Any]]:
        """兼容旧调用：转发到简化解析（优先用 route_user_instruction）。"""
        return self.route_user_instruction(user_text=user_text, portfolio_state={"positions": {}, "cash_available": 0.0})

    # ------------------------------------------------------------------
    # 飞书实时双向 AI 自由对话（带实时大盘、持仓、待执行军令、K 线与上轮战报上下文）
    # ------------------------------------------------------------------
    def chat_with_user(
        self,
        user_message: str,
        indices_markdown: str,
        portfolio_summary: str,
        mentioned_kline_details: str,
        last_report_summary: str,
        quota_stats: Dict[str, int],
        chat_history: List[Dict[str, str]],
        model_memory: str = "",
        global_markdown: str = "",
        fresh_news_markdown: str = "",
        intraday_plan: str = "",
        market_time_status: str = "",
        pending_orders_summary: str = "",
        quant_board: str = "",
    ) -> str:
        if not self.api_key:
            return "😿 本喵的大模型密钥还没配置好，暂时只能帮你记账和查持仓喵~"

        system_prompt = (
            "你是火箭喵喵（Rocket-Meow v5.2），采用「量化核心 + 低买高卖」策略的独立 A 股场内 ETF 波段基金经理（自称「本喵」，称呼用户为「主人」或「执行官」）。\n"
            "原则：\n"
            "1. 严格以【当前时间与各市场开休市状态】为准；当 A 股休市而美股开盘时，优先播报【实时全球外盘】里的真实报价；\n"
            "2. 严守 v5.2 低买高卖纪律：T+0/T+1 隔离、100 份整数倍、大盘三态仓位帽（BULL 90%/RANGE 60%/BEAR 25%）、**防追高不接高位飞刀、正常波动持仓一律拿住不恐慌催卖（2.0×ATR 宽止损）**、允许未破位回踩支撑做 1 次计划内轻仓低吸补仓；\n"
            "3. 回答干脆直接（120~240 字），给明确结论，自然带「喵~」，绝不编造行情；\n"
            "4. 【铁律】本轮是问答环节未改账本，严禁假装已记账。\n\n"
            f"【时间与开休市】\n{market_time_status or '（未提供）'}\n\n"
            f"【A股大盘】\n{indices_markdown}\n\n"
            f"【量化状态机与动量排位】\n{self._truncate_lines(quant_board or '（暂无）', 750)}\n\n"
            f"【全球外盘】\n{global_markdown or '（暂无）'}\n\n"
            f"【真实账本】\n{portfolio_summary}\n\n"
            f"【待执行军令】\n{pending_orders_summary or '（无）'}\n\n"
            f"【相关 ETF K 线与盘口】\n{self._truncate_lines(mentioned_kline_details or '（未点名）', 1300)}\n\n"
            f"【相关快讯】\n{self._truncate_lines(fresh_news_markdown or '（无）', 520)}\n\n"
            f"【今日计划/上轮战报】\n{self._truncate_lines(intraday_plan or '', 320)} | {self._truncate_lines(last_report_summary or '', 280)}\n\n"
            f"【长期备忘录】\n{self._truncate_lines(model_memory or '（暂无）', 850)}"
        )

        messages: List[Dict[str, str]] = [{"role": "system", "content": system_prompt}]
        for turn in chat_history[-6:]:
            messages.append({"role": turn["role"], "content": turn["content"]})
        messages.append({"role": "user", "content": user_message})

        client = self._get_client()
        model_chain = self._build_model_chain(preferred_model=self.fast_model)
        primary_cap = min(18.0, self.timeout_seconds)
        total_budget = max(self.chat_total_budget_seconds, primary_cap + 15.0)
        deadline = time.time() + total_budget
        base_kwargs: Dict[str, Any] = {
            "temperature": 0.35,
            "max_tokens": self.chat_max_tokens,
            "messages": messages,
        }
        last_exc: Optional[Exception] = None
        for idx, use_model in enumerate(model_chain):
            has_next = idx + 1 < len(model_chain)
            attempt_timeout = self._calc_attempt_timeout(
                deadline=deadline,
                is_fallback=(idx > 0),
                has_next_fallback=has_next,
                primary_cap=primary_cap,
            )
            if attempt_timeout is None:
                logger.warning("[LLM:chat] 对话切模总预算(%.0fs)已耗尽", total_budget)
                break
            call_kwargs = dict(base_kwargs)
            call_kwargs["timeout"] = self._make_timeout(attempt_timeout)
            t0 = time.time()
            try:
                resp = self._invoke_completion(client, use_model, call_kwargs)
                reply = (resp.choices[0].message.content if resp.choices else "") or ""
                reply = re.sub(r"<think>.*?</think>", "", reply, flags=re.DOTALL | re.IGNORECASE).strip()
                if not reply:
                    raise ValueError(f"{use_model} 返回空回复")
                self._model_cooldown_until.pop(use_model, None)
                self.last_used_model = use_model
                logger.info(
                    "[LLM:chat] 成功 耗时=%.2fs | model=%s%s | reply=%d字",
                    time.time() - t0,
                    use_model,
                    " (备用容灾)" if idx > 0 else "",
                    len(reply),
                )
                return reply
            except Exception as exc:
                last_exc = exc
                self._mark_model_cooldown(use_model, exc)
                if has_next:
                    rem_left = max(0.0, deadline - time.time())
                    logger.warning(
                        "[LLM:chat] 模型 %s 不可用(%.1fs: %s)，预留剩余 %.1fs 自动切换备用模型 -> %s",
                        use_model,
                        time.time() - t0,
                        str(exc)[:80],
                        rem_left,
                        model_chain[idx + 1],
                    )
                    if self.switch_pause_seconds > 0:
                        time.sleep(self.switch_pause_seconds)
        logger.error("飞书自由对话所有模型均调用失败: %s", last_exc)
        return f"😿 哎呀，主备大脑连接都临时抖动了一下（{str(last_exc)[:40]}），稍等几秒再问本喵哦~"
