"""Project Rocket-Meow v3.1 — 飞书双向记账 + 2分钟实时 ETF 盯盘 + 增量新闻 AI 决策助手。

核心流程：
1. 飞书双向长连接（免公网 IP，异步不阻塞）：随时在飞书汇报买入/卖出/撤回/查持仓/秒看行情/自定义到价盯盘；
2. 交易日盘中（09:30-11:30、13:00-15:00）每 2 分钟轻量拉取【6大A股指数+两市广度+实时港股外盘大宗+28只自选ETF】；
3. 本地零成本规则引擎结合 ATR 波动率自适应与 4 类波段结构买点实时监测（严格区分 T+0 与 T+1）；
4. 仅在命中异动/自定义到价或到达固定节点（09:10 早报 / 10:30 & 14:00 盘中 / 15:05 盘后）时，抓取三源均衡增量新闻，
   调用 DeepSeek 结合大盘、盘前作战计划、持仓、K线量价与长期备忘录给出建议并经二次审慎复核（非紧急假机会静默拦截不刷屏）。

常用命令：
    python main.py                        # 启动守护进程（2分钟盯盘 + 飞书双向长连接）
    python main.py --scan-test            # 立即拉一次实时大盘+28只ETF行情指标（不调LLM、不推飞书）
    python main.py --once                 # 立即执行一次完整分析（含增量新闻+DeepSeek+飞书推送）
    python main.py --portfolio            # 打印当前持仓与实时浮盈亏
    python main.py --buy 589160 200 1.015 # 终端手动记一笔买入
    python main.py --sell 513310 100 3.75 # 终端手动记一笔卖出
    python main.py --set-cash 1000        # 校准可用现金
"""

from __future__ import annotations

import argparse
import json
import logging
from logging.handlers import TimedRotatingFileHandler
import os
import re
import sys
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import yaml
from apscheduler.schedulers.blocking import BlockingScheduler
from apscheduler.triggers.cron import CronTrigger

from core.feishu_bot import HELP_TEXT, FeishuBot
from core.llm_brain import LLMBrain
from core.market_fetcher import MarketFetcher, _match_keyword
from core.memory_manager import MemoryManager
from core.portfolio_manager import PortfolioManager
from core.signal_monitor import SignalMonitor

BASE_DIR = Path(__file__).resolve().parent


def load_dotenv(env_path: Path) -> None:
    """轻量加载同目录 .env 文件（不覆盖外部已显式设置的环境变量）。"""
    if not env_path.exists():
        return
    try:
        for raw_line in env_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, val = line.split("=", 1)
            key = key.strip()
            val = val.strip().strip('"').strip("'")
            if key and key not in os.environ:
                os.environ[key] = val
    except OSError:
        pass


def _apply_custom_watchlist_overlay(config: Dict[str, Any], base_dir: Path) -> None:
    """将用户通过飞书动态增删的 data/custom_watchlist.json 叠加到 etf_pool（避免污染 settings.yaml 影响 git pull）。"""
    wl_path = base_dir / "data" / "custom_watchlist.json"
    if not wl_path.exists():
        return
    try:
        overlay = json.loads(wl_path.read_text(encoding="utf-8"))
        if not isinstance(overlay, dict):
            return
        removed = {str(s).zfill(6) for s in (overlay.get("removed") or [])}
        pool = [item for item in config.get("etf_pool", []) if str(item.get("symbol", "")).zfill(6) not in removed]
        existing_syms = {str(item.get("symbol", "")).zfill(6) for item in pool}
        for item in overlay.get("added") or []:
            if isinstance(item, dict) and item.get("symbol"):
                sym = str(item["symbol"]).zfill(6)
                if sym not in existing_syms and sym not in removed:
                    pool.append(item)
                    existing_syms.add(sym)
        config["etf_pool"] = pool
    except Exception:
        pass


def load_config(config_path: Path) -> Dict[str, Any]:
    with config_path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise ValueError(f"配置文件格式错误: {config_path}")
    # 支持通过 .env 覆盖初始本金与最低佣金，开箱适配任意资金规模与券商
    rc = data.setdefault("risk_control", {})
    env_cap = os.environ.get("INITIAL_CAPITAL", "").strip()
    if env_cap:
        try:
            if float(env_cap) > 0:
                rc["initial_capital"] = float(env_cap)
        except ValueError:
            pass
    env_min_c = os.environ.get("MIN_COMMISSION", "").strip()
    if env_min_c:
        try:
            if float(env_min_c) >= 0:
                rc["min_commission"] = float(env_min_c)
        except ValueError:
            pass
    _apply_custom_watchlist_overlay(data, BASE_DIR)
    return data


def _acquire_single_instance_lock(lock_path: Path) -> Optional[Any]:
    """Windows 单实例进程锁：防止误双击两次 .bat 导致双倍消息轰炸与并发写账本冲突。"""
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    f = lock_path.open("a+", encoding="utf-8")
    try:
        if sys.platform == "win32":
            import msvcrt

            f.seek(0)
            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        f.seek(0)
        f.truncate()
        f.write(f"pid={os.getpid()} started={datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.flush()
        return f
    except OSError:
        f.close()
        return None


def setup_logging(config: Dict[str, Any]) -> None:
    log_rel = config.get("system", {}).get("paths", {}).get("log_file", "logs/rocket_meow.log")
    log_path = BASE_DIR / log_rel
    log_path.parent.mkdir(parents=True, exist_ok=True)
    rotating_handler = TimedRotatingFileHandler(
        filename=str(log_path),
        when="midnight",
        interval=1,
        backupCount=14,
        encoding="utf-8",
    )
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
        handlers=[
            logging.StreamHandler(sys.stdout),
            rotating_handler,
        ],
    )


class RocketMeowAssistant:
    """v3.0 飞书双向盯盘与增量新闻 AI 决策核心流水线。"""

    def __init__(self, config: Dict[str, Any]) -> None:
        self.config = config
        self.logger = logging.getLogger("RocketMeowAssistant")
        self._cycle_lock = threading.Lock()

        self.fetcher = MarketFetcher(config, BASE_DIR)
        self.monitor = SignalMonitor(config, BASE_DIR)
        self.portfolio = PortfolioManager(config, BASE_DIR)
        self.memory = MemoryManager(config, BASE_DIR)
        self.brain = LLMBrain(config, BASE_DIR)
        self.feishu = FeishuBot(config, BASE_DIR)
        self._last_unlocked_info: str = ""
        self._last_report_summary: str = ""
        self._last_snapshot: Optional[Dict[str, Any]] = None
        self._last_snapshot_ts: float = 0.0
        self._digest_time_set: set[str] = {
            str(t) for t in config.get("system", {}).get("schedule", {}).get("digest_times", ["10:30", "14:00"])
        }
        self._silent_review_gate: bool = bool(config.get("monitor", {}).get("silent_review_gate", True))
        self._silent_blocks_date: str = datetime.now().strftime("%Y-%m-%d")
        self._silent_blocks_today: List[str] = []
        self._recent_ai_recs: Dict[str, Dict[str, Any]] = {}
        paths_cfg = config.get("system", {}).get("paths", {})
        self._intraday_plan_path: Path = BASE_DIR / paths_cfg.get("intraday_plan_file", "data/intraday_plan.json")
        self._pending_order_ttl_min: int = max(1, int(config.get("monitor", {}).get("pending_order_ttl_minutes", 10)))
        self._pending_order_ttl_sec: int = self._pending_order_ttl_min * 60
        self._pending_orders_path: Path = BASE_DIR / "data" / "pending_orders.json"
        self._chat_history: List[Dict[str, str]] = []
        self._chat_lock = threading.Lock()

    # ------------------------------------------------------------------
    # 待执行军令持久化（10分钟内有效，超时自动作废；支持批量复命与取消）
    # ------------------------------------------------------------------
    def _save_pending_orders(self, recs: List[Dict[str, Any]], quotes: Dict[str, Dict[str, Any]]) -> None:
        slip_tick = float(self.config.get("risk_control", {}).get("price_slippage_tick", 0.001))
        new_orders: List[Dict[str, Any]] = []
        now_ts = time.time()
        new_syms: set[str] = set()
        for r in recs:
            act = str(r.get("action", "")).upper()
            if act not in {"BUY", "ADD", "SELL", "REDUCE"}:
                continue
            sym = str(r.get("symbol", "")).zfill(6)
            is_buy = act in {"BUY", "ADD"}
            ref_p = float(quotes.get(sym, {}).get("price") or r.get("ref_price") or 0.0)
            limit_p = round(ref_p + slip_tick, 3) if is_buy else round(max(0.001, ref_p - slip_tick), 3)
            qty = int(r.get("suggested_qty", 0))
            if qty <= 0 or limit_p <= 0:
                continue
            new_syms.add(sym)
            new_orders.append(
                {
                    "ts": now_ts,
                    "symbol": sym,
                    "name": r.get("name", sym),
                    "is_buy": is_buy,
                    "action": act,
                    "position_tier": r.get("position_tier", ""),
                    "quantity": qty,
                    "ref_price": limit_p,
                    "stop_loss": r.get("stop_loss"),
                    "take_profit": r.get("take_profit"),
                    "thesis": (r.get("deliberation_summary") or r.get("decision_reason") or "")[:95],
                }
            )
        if not new_orders:
            return
        existing_active = [o for o in self._load_pending_orders() if str(o.get("symbol", "")).zfill(6) not in new_syms]
        self._write_pending_orders_list(new_orders + existing_active)

    def _load_pending_orders_split(self) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        """返回 (10分钟内有效军令, 10~60分钟内刚超时作废的军令)，用于严格作废校验与上下文说明。"""
        if not self._pending_orders_path.exists():
            return [], []
        try:
            data = json.loads(self._pending_orders_path.read_text(encoding="utf-8"))
            if not isinstance(data, list):
                return [], []
            now_ts = time.time()
            active: List[Dict[str, Any]] = []
            recently_expired: List[Dict[str, Any]] = []
            for o in data:
                if not isinstance(o, dict):
                    continue
                age = now_ts - float(o.get("ts", 0.0))
                if age <= self._pending_order_ttl_sec:
                    active.append(o)
                elif age <= 3600:
                    recently_expired.append(o)
            return active, recently_expired
        except Exception:
            return [], []

    def _load_pending_orders(self) -> List[Dict[str, Any]]:
        active, _ = self._load_pending_orders_split()
        return active

    def _write_pending_orders_list(self, orders: List[Dict[str, Any]]) -> None:
        try:
            self._pending_orders_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self._pending_orders_path.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(orders, ensure_ascii=False, indent=2), encoding="utf-8")
            os.replace(tmp, self._pending_orders_path)
        except OSError:
            pass

    def _remove_matching_pending_order(self, symbol: str, is_buy: bool) -> None:
        sym_z = str(symbol).zfill(6)
        active = self._load_pending_orders()
        remaining = [o for o in active if not (str(o.get("symbol", "")).zfill(6) == sym_z and bool(o.get("is_buy")) == is_buy)]
        if len(remaining) != len(active):
            self._write_pending_orders_list(remaining)

    def _format_pending_orders_context(self) -> str:
        active, expired = self._load_pending_orders_split()
        now_ts = time.time()
        lines: List[str] = []
        for idx, o in enumerate(active, start=1):
            rem = max(0, int(self._pending_order_ttl_sec - (now_ts - float(o.get("ts", 0.0)))))
            side = "买入/加仓" if o.get("is_buy") else "卖出/减仓"
            lines.append(
                f"- #{idx} [有效, 剩余{rem // 60}分{rem % 60:02d}秒] {side} {o.get('name', o['symbol'])}({o['symbol']}) "
                f"{o.get('quantity', 0)}份 参考价 {float(o.get('ref_price', 0)):.3f}"
            )
        for o in expired[:4]:
            side = "买入/加仓" if o.get("is_buy") else "卖出/减仓"
            lines.append(
                f"- [已超时作废 >{self._pending_order_ttl_min}分钟, 禁止用已执行复命] {side} "
                f"{o.get('name', o['symbol'])}({o['symbol']}) {o.get('quantity', 0)}份 参考价 {float(o.get('ref_price', 0)):.3f}"
            )
        return "\n".join(lines)

    def _handle_cancel_pending(self, text: str) -> Tuple[str, str, str]:
        """执行官放弃/跳过当前待执行军令：「不执行」「取消军令」「不执行 2」。"""
        active = self._load_pending_orders()
        if not active:
            return ("ℹ️ 当前无有效待执行军令", "当前没有未过期的军令需要取消喵~", "grey")
        rest = re.sub(r"^(?:不执行|取消军令|放弃军令|跳过军令|作废军令|不买|不卖|放弃|跳过)\s*", "", text, flags=re.IGNORECASE).strip()
        if not rest or rest in {"全部", "all", "*"}:
            cnt = len(active)
            self._write_pending_orders_list([])
            return ("🗑️🐾 已作废全部待执行军令", f"收到喵！已将当前 `{cnt}` 笔待执行军令全部标记作废，不会再误触发复命。", "grey")
        tokens = re.sub(r"[,，、;；:：]+", " ", rest).split()
        drop_indices: set[int] = set()
        for tok in tokens:
            if re.fullmatch(r"\d{6}", tok):
                for i, o in enumerate(active):
                    if str(o.get("symbol", "")).zfill(6) == tok:
                        drop_indices.add(i)
            elif re.fullmatch(r"[1-9]", tok) and int(tok) <= len(active):
                drop_indices.add(int(tok) - 1)
        if not drop_indices:
            return ("🤔 未识别要取消的军令编号", "请发 `不执行`（清空全部）或 `不执行 1` / `不执行 2` 喵~", "orange")
        dropped = [active[i] for i in sorted(drop_indices)]
        remaining = [o for i, o in enumerate(active) if i not in drop_indices]
        self._write_pending_orders_list(remaining)
        names = "、".join(f"{o.get('name', o['symbol'])}({o['symbol']})" for o in dropped)
        return ("🗑️🐾 已取消指定军令", f"收到喵！已作废：**{names}**（剩余有效军令 `{len(remaining)}` 笔）。", "grey")

    def _handle_quick_ack_execution(self, text: str) -> Optional[Tuple[str, str, str]]:
        """执行官极速复命（支持无空格、中英文逗号、单笔与批量多笔，严格校验 10 分钟有效期）。"""
        active, expired = self._load_pending_orders_split()
        if not active:
            if expired:
                brief = "、".join(
                    f"{'买' if o.get('is_buy') else '卖'}{o.get('name', o['symbol'])}({o['symbol']})"
                    for o in expired[:4]
                )
                return (
                    f"⏰ 军令已超过 {self._pending_order_ttl_min} 分钟自动作废",
                    (
                        f"上条军令（**{brief}**）已超过 **{self._pending_order_ttl_min} 分钟**未回复，系统已按规定自动判为无效，避免误按过时价格记账喵~\n"
                        "💡 若你已经实际成交，直接用大白话报给本喵即可自动入账，例如：\n"
                        "- `通信和科创都卖了，0.652 和 1.330` 或 `卖了 159695 100 0.652`"
                    ),
                    "orange",
                )
            return (
                "ℹ️ 暂无有效待复命军令",
                f"近 {self._pending_order_ttl_min} 分钟内没有未确认的军令喵~ 如需补记成交，直接发大白话（如「通信卖在 0.652」）或 `买了/卖了 代码 份数 价格` 即可。",
                "grey",
            )

        cleaned = re.sub(
            r"(?:已执行|执行完成|成交|搞定|下单了|已下单|复命|ok)",
            " ",
            text,
            flags=re.IGNORECASE,
        ).strip()
        cleaned_norm = re.sub(r"[,，、;；:：@价元!！]+", " ", cleaned).strip()

        if cleaned_norm in {"", "全部", "全执行", "全做了", "都执行了", "都做了", "全买", "全卖", "all"}:
            plan: List[Tuple[int, Optional[float]]] = [(i, None) for i in range(len(active))]
        else:
            if re.search(r"[\u4e00-\u9fffA-Za-z]", cleaned_norm):
                return None
            tokens = [t for t in cleaned_norm.split() if t]
            plan = []
            cur_idx: Optional[int] = None
            cur_price: Optional[float] = None
            for i_tok, tok in enumerate(tokens):
                next_tok = tokens[i_tok + 1] if i_tok + 1 < len(tokens) else ""
                matched_sym_idx: Optional[int] = None
                if re.fullmatch(r"\d{6}", tok):
                    for idx_o, o in enumerate(active):
                        if str(o.get("symbol", "")).zfill(6) == tok:
                            matched_sym_idx = idx_o
                            break
                if matched_sym_idx is not None:
                    if cur_idx is not None:
                        plan.append((cur_idx, cur_price))
                    cur_idx, cur_price = matched_sym_idx, None
                    continue

                is_valid_ord = re.fullmatch(r"[1-9]", tok) is not None and int(tok) <= len(active)
                next_is_decimal = bool(re.fullmatch(r"\d+\.\d+", next_tok))
                if is_valid_ord and (cur_idx is None or cur_price is not None or next_is_decimal):
                    if cur_idx is not None:
                        plan.append((cur_idx, cur_price))
                    cur_idx, cur_price = int(tok) - 1, None
                    continue

                if re.fullmatch(r"\d+(?:\.\d+)?", tok):
                    val = float(tok)
                    if cur_idx is None:
                        if len(active) == 1:
                            cur_idx, cur_price = 0, val
                        else:
                            return None
                    elif cur_price is None:
                        cur_price = val
                    else:
                        return None
                else:
                    return None
            if cur_idx is not None:
                plan.append((cur_idx, cur_price))

        if not plan:
            return None

        seen_indices: set[int] = set()
        results_ok: List[str] = []
        results_err: List[str] = []
        done_indices: set[int] = set()
        for idx_o, override_p in plan:
            if idx_o in seen_indices or idx_o < 0 or idx_o >= len(active):
                continue
            seen_indices.add(idx_o)
            chosen = active[idx_o]
            fill_price = override_p if (override_p and override_p > 0) else float(chosen["ref_price"])
            res = self._execute_feishu_trade(
                is_buy=bool(chosen["is_buy"]),
                symbol=str(chosen["symbol"]),
                quantity=int(chosen["quantity"]),
                price=fill_price,
                stop_loss=chosen.get("stop_loss"),
                take_profit=chosen.get("take_profit"),
                buy_thesis=str(chosen.get("thesis") or ""),
            )
            if isinstance(res, tuple) and res[2] == "red":
                results_err.append(f"❌ #{idx_o + 1} {chosen.get('name', chosen['symbol'])}：{res[1]}")
            else:
                done_indices.add(idx_o)
                side_cn = "买入" if chosen["is_buy"] else "卖出"
                results_ok.append(
                    f"✅ #{idx_o + 1} {side_cn} **{chosen.get('name', chosen['symbol'])}**(`{chosen['symbol']}`) "
                    f"`{chosen['quantity']}` 份 @ **`{fill_price:.3f}`**"
                )

        remaining = [o for i, o in enumerate(active) if i not in done_indices]
        self._write_pending_orders_list(remaining)

        val = self.portfolio.get_valuation(self._get_fresh_snapshot(need_premium=False, max_age_sec=60).get("quotes", {}))
        if len(plan) == 1 and len(results_ok) == 1 and not results_err:
            only_idx = next(iter(done_indices))
            chosen = active[only_idx]
            body = (
                f"{results_ok[0]}\n"
                f"- 最新可用现金：**`{val['cash_available']:.2f}`** 元 | 当前持仓：`{len(val['positions'])}` 只\n"
                + (f"- 剩余未复命军令：`{len(remaining)}` 笔\n" if remaining else "")
                + "💡 *若价格有误，发 `撤回` 可一键回滚喵~*"
            )
            return ("✅🐾 军令复命入账完成", body, "green" if chosen["is_buy"] else "orange")

        lines = [f"**已批量完成 `{len(results_ok)}` 笔军令复命入账喵！**"]
        lines.extend(results_ok)
        lines.extend(results_err)
        lines.append("---")
        lines.append(
            f"🐟 **最新账本**：总资产 `{val['total_assets']:.2f}` 元 | 可用现金 **`{val['cash_available']:.2f}`** 元 | 持仓 `{len(val['positions'])}` 只"
        )
        if remaining:
            lines.append(f"⏳ 还有 `{len(remaining)}` 笔有效军令待复命（不做可回 `不执行`）。")
        lines.append("💡 *若某笔价格有误，发 `撤回` 可逐笔回滚喵~*")
        return ("✅🐾 批量军令复命入账完成", "\n".join(lines), "green" if not results_err else "orange")

    # ------------------------------------------------------------------
    # 当日作战计划持久化（连接 09:10 盘前早报 -> 盘中盯盘 -> 自由问答）
    # ------------------------------------------------------------------
    def _load_intraday_plan_obj(self) -> Dict[str, Any]:
        today = datetime.now().strftime("%Y-%m-%d")
        if self._intraday_plan_path.exists():
            try:
                data = json.loads(self._intraday_plan_path.read_text(encoding="utf-8"))
                if isinstance(data, dict) and data.get("date") == today:
                    return data
            except Exception:
                pass
        return {"date": today, "premarket": "", "watch_notes": []}

    def _save_intraday_plan_obj(self, obj: Dict[str, Any]) -> None:
        try:
            self._intraday_plan_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self._intraday_plan_path.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
            os.replace(tmp, self._intraday_plan_path)
        except OSError:
            pass

    def _update_intraday_plan_from_premarket(self, briefing: Dict[str, Any]) -> None:
        obj = self._load_intraday_plan_obj()
        parts: List[str] = [f"盘前定调: {briefing.get('overnight_overview', '-')}"]
        for o in (briefing.get("watch_opportunities") or [])[:4]:
            parts.append(f"关注 {o['name']}({o['symbol']}): {o.get('open_plan', '-')}")
        for w in (briefing.get("risk_warnings") or [])[:2]:
            parts.append(f"避雷 {w['name']}({w['symbol']}): {w.get('risk_reason', '-')}")
        obj["premarket"] = " | ".join(parts)[:600]
        self._save_intraday_plan_obj(obj)

    def _update_intraday_plan_from_recs(self, recs: List[Dict[str, Any]]) -> None:
        now_ts = time.time()
        now_hm = datetime.now().strftime("%H:%M")
        obj = self._load_intraday_plan_obj()
        notes: List[str] = list(obj.get("watch_notes") or [])
        for r in recs:
            sym = str(r.get("symbol", "")).zfill(6)
            act = str(r.get("action", "")).upper()
            # 缓存 2 小时内 AI 给出的止损/止盈与开仓逻辑，方便主人极简发「买了 代码 份数 价格」自动继承
            if act in {"BUY", "ADD"} or str(r.get("deliberation_verdict", "")).upper() == "WAIT_LIMIT":
                self._recent_ai_recs[sym] = {
                    "ts": now_ts,
                    "stop_loss": r.get("stop_loss"),
                    "take_profit": r.get("take_profit"),
                    "thesis": (r.get("watch_trigger") or r.get("decision_reason") or "")[:90],
                }
            if str(r.get("deliberation_verdict", "")).upper() == "WAIT_LIMIT":
                notes.append(f"[{now_hm}] {r['name']}({sym}) 潜伏等好价 {r.get('wait_limit_price')}")
            elif r.get("watch_trigger") and act in {"WATCH", "HOLD"}:
                notes.append(f"[{now_hm}] {r['name']}({sym}): {r['watch_trigger'][:65]}")
        obj["watch_notes"] = notes[-8:]
        self._save_intraday_plan_obj(obj)

    def _format_intraday_plan(self) -> str:
        obj = self._load_intraday_plan_obj()
        lines: List[str] = []
        if obj.get("premarket"):
            lines.append(f"- 09:10早报预案: {obj['premarket']}")
        if obj.get("watch_notes"):
            lines.append("- 盘中潜伏与关键观察位:")
            for n in obj["watch_notes"][-5:]:
                lines.append(f"  - {n}")
        alerts = self.monitor.list_price_alerts()
        if alerts:
            a_str = "；".join(f"{a['name']}({a['symbol']}) {a['op']}{float(a['target_price']):.3f}" for a in alerts[:6])
            lines.append(f"- 主人自定义到价盯盘: {a_str}")
        return "\n".join(lines) if lines else "- 今日暂无盘前/盘中作战计划记录"

    # ------------------------------------------------------------------
    # 每日 09:05 日切解冻 T+1 + 刷新历史 K 线缓存
    # ------------------------------------------------------------------
    def run_daily_prepare(self, force: bool = False) -> None:
        try:
            if not force and not self.fetcher.is_trading_day():
                self.logger.info("今日非交易日，跳过盘前准备")
                return
            unlocked = self.portfolio.daily_settlement()
            ok_cnt = self.fetcher.refresh_history_cache(force=True)
            if unlocked:
                self._last_unlocked_info = "、".join(
                    f"{self.portfolio.etf_meta.get(s, {}).get('name', s)}({s}) {q}份" for s, q in unlocked.items()
                )
            else:
                self._last_unlocked_info = "无新增解冻持仓"
            self.portfolio.record_agent_journal(
                {
                    "event": "DAILY_PREPARE",
                    "unlocked_positions": unlocked,
                    "hist_refreshed": ok_cnt,
                    "summary": f"日切解冻={unlocked or '无'} | K线缓存刷新={ok_cnt}只",
                }
            )
        except Exception as exc:
            self.logger.exception("盘前准备任务异常: %s", exc)

    # ------------------------------------------------------------------
    # 每日 09:10 盘前隔夜情报早报（汇总前一晚至今早全量隔夜消息 + 开盘预案）
    # ------------------------------------------------------------------
    def run_premarket_briefing(
        self,
        force: bool = False,
        target_chat_id: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        if not self._cycle_lock.acquire(timeout=45):
            self.logger.info("等待上一轮任务超时，跳过本轮盘前早报")
            return None
        try:
            if not force and not self.fetcher.is_trading_day():
                self.logger.info("今日非交易日，跳过盘前隔夜情报早报")
                return None
            if not force and self.feishu.is_quiet_mode():
                self.feishu.send_quiet_mode_notice_once()
                self.logger.info("主人多日未上线，当前处于低打扰防轰炸模式，跳过今日 09:10 盘前早报（发任意飞书消息即可唤醒）")
                return None

            self.portfolio.ensure_daily_settlement()
            state = self.portfolio.get_state_snapshot()
            held_symbols = [s for s, p in state.get("positions", {}).items() if int(p.get("total_qty", 0)) > 0]

            # 1. 拉取隔夜全球核心资产真实涨跌 + 昨收/盘前参考行情
            global_markets = self.fetcher.fetch_overnight_global_markets()
            global_md = global_markets.get("markdown", "- 暂无")
            snapshot = self.fetcher.fetch_realtime_snapshot(prev_prices=self.monitor.prev_prices, fetch_premium=True)
            self._last_snapshot = snapshot
            self._last_snapshot_ts = time.time()
            quotes = snapshot.get("quotes", {})

            # 2. 深度扫描隔夜 7x24 快讯（财联社 + 东财全球 + 持仓个股资讯）
            overnight_bundle = self.fetcher.fetch_overnight_news_bundle(held_symbols=held_symbols, max_catalyst_symbols=8)
            catalyst_syms = overnight_bundle.get("catalyst_symbols") or list(quotes.keys())[:6]

            catalyst_rows = []
            for sym in catalyst_syms:
                q = quotes.get(sym)
                if not q:
                    continue
                pos = state.get("positions", {}).get(sym)
                is_held = bool(pos and int(pos.get("total_qty", 0)) > 0)
                if is_held and pos is not None:
                    avail = int(pos.get("available_qty", 0))
                    t_hint = "T+0可卖" if q["is_t0"] else (f"T+1可卖{avail}" if avail > 0 else "T+1冻结")
                    h_label = f"已持仓({t_hint})"
                else:
                    h_label = "未持仓"
                hit_cnt = len(overnight_bundle.get("per_symbol", {}).get(sym, []))
                catalyst_rows.append(
                    {
                        "symbol": sym,
                        "quote": q,
                        "holding_label": h_label,
                        "reasons": [f"隔夜命中{hit_cnt}条情报"] if hit_cnt > 0 else ["持仓重点盯盘"],
                    }
                )

            catalyst_table = self.fetcher.format_candidate_table(catalyst_rows)
            valuation = self.portfolio.get_valuation(quotes)
            portfolio_summary = self.portfolio.format_portfolio_summary(quotes)
            recent_journal = self.portfolio.format_recent_journal()

            briefing = self.brain.analyze_premarket_briefing(
                current_time=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                overnight_bundle=overnight_bundle,
                catalyst_table=catalyst_table,
                portfolio_summary=portfolio_summary,
                unlocked_info=self._last_unlocked_info or "无新增解冻持仓",
                recent_journal=recent_journal,
                overnight_global_markets=global_md,
                model_memory=self.memory.read_memory(),
                quant_board=snapshot.get("quant_board_markdown", ""),
            )

            if target_chat_id:
                old_id, _ = self.feishu.get_bound_target()
                if not old_id:
                    self.feishu.bind_chat(target_chat_id, "chat_id")

            if briefing.get("ai_traps"):
                planted = self.monitor.sync_ai_traps(briefing["ai_traps"], self.portfolio.etf_meta, quotes=quotes)
                if planted:
                    self.logger.info("[AI自主潜伏] 盘前早报自动布控 %d 条狙击线", len(planted))

            regime_pm = snapshot.get("market_regime") or {}
            top3_pm = snapshot.get("momentum_ranking") or []
            q_sum = ""
            if regime_pm:
                r_s = f"{regime_pm['hs300_rsrs']:+.2f}" if regime_pm.get("hs300_rsrs") is not None else "N/A"
                t3_s = "、".join(f"#{x['rank']}{x['name']}" for x in top3_pm[:3]) if top3_pm else "-"
                q_sum = f"`{regime_pm.get('label', '-')}` (RSRS=`{r_s}`, 仓位帽`{int(float(regime_pm.get('max_portfolio_ratio', 0.6))*100)}%`) | 动量Top3: {t3_s}"

            self.feishu.send_premarket_briefing(
                briefing=briefing,
                overnight_bundle=overnight_bundle,
                valuation=valuation,
                unlocked_info=self._last_unlocked_info,
                overnight_global_markets=global_md,
                active_traps_summary=self.monitor.format_active_traps_summary(),
                quant_summary=q_sum,
            )
            self._update_intraday_plan_from_premarket(briefing)
            if not force:
                self.feishu.record_push_event(is_alert=False)

            self.fetcher.mark_news_seen(overnight_bundle.get("pending_fingerprints", []))
            self.portfolio.record_agent_journal(
                {
                    "event": "PREMARKET_BRIEFING",
                    "total_scanned": overnight_bundle.get("total_scanned", 0),
                    "market_mood": briefing.get("overnight_overview", ""),
                    "recommendations": [
                        {"symbol": o["symbol"], "action": "PREMARKET_WATCH"}
                        for o in briefing.get("watch_opportunities", [])
                    ],
                }
            )
            return briefing
        except Exception as exc:
            self.logger.exception("盘前隔夜情报早报异常: %s", exc)
            return None
        finally:
            self._cycle_lock.release()

    # ------------------------------------------------------------------
    # 每日 15:05 盘后收盘总结（AI 深度复盘 + 明日关注 + 7 日推荐信号胜率统计）
    # ------------------------------------------------------------------
    def run_eod_review(
        self,
        force: bool = False,
        target_chat_id: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        if not self._cycle_lock.acquire(timeout=45):
            self.logger.info("等待上一轮任务超时，跳过本轮收盘复盘")
            return None
        try:
            if not force and not self.fetcher.is_trading_day():
                self.logger.info("今日非交易日，跳过 15:05 盘后收盘总结")
                return None

            snapshot = self.fetcher.fetch_realtime_snapshot(prev_prices=self.monitor.prev_prices, fetch_premium=False)
            self._last_snapshot = snapshot
            self._last_snapshot_ts = time.time()
            quotes = snapshot.get("quotes", {})

            review_stats = self.portfolio.evaluate_signal_review(quotes, days=7)
            pace_stats = self.portfolio.get_today_trade_quota_stats()
            valuation = self.portfolio.get_valuation(quotes)
            portfolio_summary = self.portfolio.format_portfolio_summary(quotes)

            # 组装 28 只自选 ETF 收盘领涨 / 领跌 Top 5 强弱榜
            sorted_q = sorted(quotes.values(), key=lambda x: float(x.get("pct_chg", 0.0)), reverse=True)
            top_up = "、".join(f"{x['name']}({x['pct_chg']:+.2f}%)" for x in sorted_q[:5])
            top_dn = "、".join(f"{x['name']}({x['pct_chg']:+.2f}%)" for x in sorted_q[-5:][::-1])
            watchlist_movers = f"- 领涨 Top5: {top_up or '-'}\n- 领跌 Top5: {top_dn or '-'}"

            t_st = review_stats["today_stats"]
            r_st = review_stats["rolling_stats"]
            review_summary = (
                f"- 本周实盘成交 {pace_stats['executed_this_week']} 笔（参考约 {pace_stats['weekly_target']} 笔/周）；"
                f"今日成交 {pace_stats['executed_today']} 笔。\n"
                f"- 今日推荐信号: {t_st['count']} 笔，胜率 {t_st['win_rate_pct']:.1f}%，理论均收益 {t_st['avg_ret_pct']:+.2f}%。\n"
                f"- 近 7 日滚动信号: {r_st['count']} 笔，胜率 {r_st['win_rate_pct']:.1f}%，理论均收益 {r_st['avg_ret_pct']:+.2f}%。"
            )

            telegraphs = self.fetcher._fetch_cls_telegraph(limit=15)
            day_news = "\n".join(f"- [{it['time']}|{it['source']}] {it['title']}" for it in telegraphs[:8]) or "- 暂无当日重点快讯"

            cur_memory = self.memory.read_memory()
            eod_summary = self.brain.analyze_eod_summary(
                current_time=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                indices_markdown=snapshot.get("indices_markdown", "-"),
                watchlist_movers=watchlist_movers,
                portfolio_summary=portfolio_summary,
                review_summary=review_summary,
                day_news=day_news,
                model_memory=cur_memory,
            )

            # 自动蒸馏并演进模型长期备忘录 (memo/model_memory.md) + 落盘当日复盘档案 (memo/daily/YYYY-MM-DD.md)
            memory_change = ""
            evolved = self.brain.evolve_model_memory(
                current_time=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                current_memory=cur_memory,
                market_and_movers=f"{snapshot.get('indices_markdown', '-')}\n{watchlist_movers}",
                eod_summary=eod_summary,
                review_details=review_summary,
            )
            if evolved:
                memory_change = evolved["change_summary"]
                self.memory.apply_evolved_memory(
                    market_regime=evolved["market_regime"],
                    etf_lessons=evolved["etf_lessons"],
                    change_summary=memory_change,
                )
            self.memory.save_daily_archive(
                date_str=review_stats.get("date", datetime.now().strftime("%Y-%m-%d")),
                indices_markdown=snapshot.get("indices_markdown", "-"),
                watchlist_movers=watchlist_movers,
                review_stats=review_stats,
                valuation=valuation,
                eod_summary=eod_summary,
                memory_change=memory_change,
            )

            if target_chat_id:
                old_id, _ = self.feishu.get_bound_target()
                if not old_id:
                    self.feishu.bind_chat(target_chat_id, "chat_id")

            # 低打扰防轰炸模式下静默完成本地记忆演进与归档，但不轰炸飞书未读消息
            if force or not self.feishu.is_quiet_mode():
                self.feishu.send_eod_review_card(
                    review_stats=review_stats,
                    valuation=valuation,
                    indices_markdown=snapshot.get("indices_markdown", "-"),
                    eod_summary=eod_summary,
                    pace_stats=pace_stats,
                    memory_change=memory_change,
                )
                if not force:
                    self.feishu.record_push_event(is_alert=False)
            else:
                self.feishu.send_quiet_mode_notice_once()
                self.logger.info("低打扰防轰炸模式：已完成本地盘后复盘与记忆归档，跳过飞书推送")
            self.portfolio.record_agent_journal(
                {
                    "event": "EOD_REVIEW",
                    "market_mood": eod_summary.get("market_summary", ""),
                    "today_stats": review_stats["today_stats"],
                    "rolling_stats": review_stats["rolling_stats"],
                    "total_assets": valuation["total_assets"],
                }
            )
            return review_stats
        except Exception as exc:
            self.logger.exception("盘后收盘总结异常: %s", exc)
            return None
        finally:
            self._cycle_lock.release()

    # ------------------------------------------------------------------
    # 核心盯盘周期（每 2 分钟执行 / 固定播报 / 手动触发）
    # ------------------------------------------------------------------
    def run_monitor_cycle(
        self,
        is_digest: bool = False,
        digest_label: str = "",
        force: bool = False,
        target_chat_id: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        # 常规 2 分钟巡检在 10:30 / 14:00 固定播报点自动让路，避免同一分钟重复触发
        if not is_digest and not force and datetime.now().strftime("%H:%M") in self._digest_time_set:
            return None

        # 固定播报/手动扫描等待锁最多 45s（预留上一轮模型切换完成时间）绝不漏报；常规 2 分钟巡检非阻塞防堆积
        acquired = self._cycle_lock.acquire(timeout=45) if (is_digest or force) else self._cycle_lock.acquire(blocking=False)
        if not acquired:
            self.logger.info("上一轮扫描尚未结束，跳过本轮重入")
            return None
        try:
            if not force:
                if not self.fetcher.is_trading_day():
                    return None
                if not is_digest and not self.fetcher.is_market_open():
                    return None

            self.portfolio.ensure_daily_settlement()
            snapshot = self.fetcher.fetch_realtime_snapshot(prev_prices=self.monitor.prev_prices)
            self._last_snapshot = snapshot
            self._last_snapshot_ts = time.time()
            quotes = snapshot.get("quotes", {})
            if not quotes:
                self.logger.warning("本轮未获取到任何 ETF 实时行情，跳过分析")
                return None

            # 刷新已持仓最高价并自动激活/上移移动止盈保本线（浮盈+6%激活）
            trailing_events = self.portfolio.update_position_peaks(quotes)
            for tev in trailing_events:
                self.logger.info("[移动止盈保护] %s", tev)

            state = self.portfolio.get_state_snapshot()
            eval_res = self.monitor.evaluate(
                quotes=quotes,
                portfolio_state=state,
                is_digest=is_digest,
                digest_label=digest_label,
                indices=snapshot.get("indices"),
                market_regime=snapshot.get("market_regime"),
            )
            # 更新上轮价格用于下一次计算 2 分钟涨速
            self.monitor.update_prev_prices(quotes)

            if not eval_res["should_push"]:
                self.logger.info(
                    "[2m巡检] 28只ETF平稳无异动 | 持仓%d只 | %s",
                    len(state.get("positions", {})),
                    snapshot.get("indices_markdown", "").lstrip("- ")[:90],
                )
                return None

            has_urgent = bool(eval_res.get("has_urgent"))
            has_custom_alert = bool(eval_res.get("has_custom_alert"))
            # 防轰炸保护：
            # 1) 多日未上线处于静音模式时，仅放行【已持仓止损/移动保本紧急告警 + 主人自定义到价提醒】，其余静默；
            # 2) 非紧急常规盘中异动每日最多主动推 max_daily_alert_pushes 条（默认 3 条），防震荡市刷屏。
            if not force and not has_urgent and not has_custom_alert:
                if self.feishu.is_quiet_mode():
                    self.feishu.send_quiet_mode_notice_once()
                    self.logger.info("低打扰防轰炸模式：跳过非紧急推送 [%s]（仅保留持仓保命警报与自定义到价提醒）", eval_res["push_reason"])
                    return None
                if (not is_digest) and (not self.feishu.can_send_non_urgent_alert()):
                    self.logger.info("当日非紧急盘中异动推送已达上限(%d条)，跳过防刷屏", self.feishu.max_daily_alert_pushes)
                    return None

            candidates = eval_res["candidates"]
            push_reason = eval_res["push_reason"]
            candidate_symbols = [c["symbol"] for c in candidates]
            self.logger.info("命中推送条件 [%s] -> 候选标的: %s", push_reason, ", ".join(candidate_symbols))

            # 仅对本轮准备推送的 ETF 抓取新发生的相关增量新闻 + 拼装近 7 日 K 线与盘口详情
            fresh_news = self.fetcher.fetch_fresh_news_for_symbols(candidate_symbols)
            valuation = self.portfolio.get_valuation(quotes)
            portfolio_summary = self.portfolio.format_portfolio_summary(quotes)
            candidate_table = self.fetcher.format_candidate_table(candidates)
            kline_and_tape = self.fetcher.format_kline_and_tape_details(quotes, candidate_symbols)
            recent_journal = self.portfolio.format_recent_journal()
            quota_stats = self.portfolio.get_today_trade_quota_stats()
            intraday_plan = self._format_intraday_plan()

            analysis = self.brain.analyze_candidates_with_news(
                current_time=snapshot["timestamp"],
                push_reason=push_reason,
                snapshot=snapshot,
                candidates=candidates,
                candidate_table=candidate_table,
                kline_and_tape=kline_and_tape,
                fresh_news=fresh_news,
                portfolio_state=state,
                valuation=valuation,
                portfolio_summary=portfolio_summary,
                recent_journal=recent_journal,
                estimate_commission_fn=self.portfolio.estimate_commission,
                quota_stats=quota_stats,
                model_memory=self.memory.read_memory(),
                intraday_plan=intraday_plan,
            )
            recs = analysis.get("recommendations") or []
            self._update_intraday_plan_from_recs(recs)

            if eval_res.get("hit_custom_alerts"):
                self.monitor.consume_triggered_alerts(eval_res["hit_custom_alerts"])

            if analysis.get("ai_traps"):
                planted = self.monitor.sync_ai_traps(analysis["ai_traps"], self.portfolio.etf_meta, quotes=quotes)
                if planted:
                    self.logger.info("[AI自主潜伏] 本轮自动布控 %d 条狙击线", len(planted))

            applied_stops: List[Dict[str, Any]] = []
            for adj in analysis.get("adjust_stops") or []:
                try:
                    self.portfolio.update_sl_tp(adj["symbol"], stop_loss=adj["new_stop_loss"])
                    applied_stops.append(adj)
                    self.logger.info(
                        "[AI动态锁利] 已自动上移 %s(%s) 止损: %.3f -> %.3f (%s)",
                        adj["name"],
                        adj["symbol"],
                        adj["old_stop_loss"],
                        adj["new_stop_loss"],
                        adj["reason"],
                    )
                except Exception as exc:
                    self.logger.debug("自动上移止损跳过 %s: %s", adj.get("symbol"), exc)

            today_str = datetime.now().strftime("%Y-%m-%d")
            if self._silent_blocks_date != today_str:
                self._silent_blocks_date = today_str
                self._silent_blocks_today = []

            has_signal_worth_push = any(
                str(r.get("action", "")).upper() in {"BUY", "ADD", "SELL", "REDUCE", "T1_LOCKED_ALERT"}
                for r in recs
            ) or bool(applied_stops)
            if (
                self._silent_review_gate
                and (not is_digest)
                and (not force)
                and (not has_urgent)
                and (not has_custom_alert)
                and (not has_signal_worth_push)
            ):
                blocked_syms = "、".join(f"{r['name']}({r['symbol']})" for r in recs[:3])
                self._silent_blocks_today.append(f"{snapshot['timestamp'][11:16]} {blocked_syms}")
                self.fetcher.mark_news_seen(fresh_news.get("pending_fingerprints", []))
                self.monitor.mark_pushed(candidates)
                self.portfolio.record_agent_journal(
                    {
                        "event": "SILENT_BLOCKED",
                        "push_reason": push_reason,
                        "market_mood": analysis.get("market_mood"),
                        "deliberation_overall": analysis.get("deliberation_overall", ""),
                        "symbols": [r["symbol"] for r in recs],
                    }
                )
                self.logger.info(
                    "[静默过审制] 盘中扫描 (%s) 经主脑/CRO 判定暂不下军令（已自动维护潜伏线），静默拦截不弹窗",
                    blocked_syms,
                )
                return analysis

            self._save_pending_orders(recs, quotes)
            if target_chat_id:
                old_id, old_type = self.feishu.get_bound_target()
                if not old_id:
                    self.feishu.bind_chat(target_chat_id, "chat_id")

            silent_note = ""
            if is_digest and self._silent_blocks_today:
                silent_note = f"本时段已静默过滤 `{len(self._silent_blocks_today)}` 次不够格的波动（{'；'.join(self._silent_blocks_today[-3:])}），只出高确定性军令喵~"
                self._silent_blocks_today = []

            self.feishu.send_analysis_report(
                push_reason=push_reason,
                analysis=analysis,
                snapshot=snapshot,
                valuation=valuation,
                sector_resonance=eval_res.get("sector_resonance"),
                has_urgent=has_urgent or has_custom_alert,
                quota_stats=quota_stats,
                silent_blocked_note=silent_note,
                active_traps_summary=self.monitor.format_active_traps_summary(),
                stop_adjustments=applied_stops,
                is_digest=is_digest,
                order_ttl_minutes=self._pending_order_ttl_min,
            )
            if not force:
                self.feishu.record_push_event(is_alert=(not is_digest and not has_urgent and not has_custom_alert))

            # 缓存本次战报摘要供飞书自由对话追问使用
            rec_briefs = "；".join(
                f"{r['name']}({r['symbol']}):{r['action']}({r['decision_reason'][:30]})"
                for r in analysis.get("recommendations", [])
            )
            self._last_report_summary = (
                f"[{snapshot['timestamp'][11:16]} {push_reason}] "
                f"定调:{analysis.get('market_mood', '')} | 建议:{rec_briefs}"
            )

            # 仅在分析推送完成后：标记新闻已读 + 更新冷却时间 + 写 Agent 日志
            self.fetcher.mark_news_seen(fresh_news.get("pending_fingerprints", []))
            self.monitor.mark_pushed(candidates)
            self.portfolio.record_agent_journal(
                {
                    "event": "DIGEST_PUSH" if is_digest else "ALERT_PUSH",
                    "push_reason": push_reason,
                    "market_mood": analysis.get("market_mood"),
                    "news_summary": analysis.get("news_summary"),
                    "recommendations": [
                        {
                            "symbol": r["symbol"],
                            "action": r["action"],
                            "qty": r["suggested_qty"],
                            "price": r["ref_price"],
                        }
                        for r in analysis.get("recommendations", [])
                    ],
                }
            )
            return analysis
        except Exception as exc:
            self.logger.exception("盯盘流水线异常（守护进程保持存活）: %s", exc)
            return None
        finally:
            self._cycle_lock.release()

    # ------------------------------------------------------------------
    # 飞书双向消息指令处理器（买入 / 卖出 / 查持仓 / 止损止盈 / 现金 / 立即分析）
    # ------------------------------------------------------------------
    def _parse_sl_tp_extras(self, text: str) -> tuple[Optional[float], Optional[float], str]:
        sl_m = re.search(r"止损\s*[:：=]?\s*(\d+(?:\.\d+)?)", text)
        tp_m = re.search(r"止盈\s*[:：=]?\s*(\d+(?:\.\d+)?)", text)
        th_m = re.search(r"(?:理由|逻辑|原因)\s*[:：=]?\s*(.+)$", text)
        sl = float(sl_m.group(1)) if sl_m else None
        tp = float(tp_m.group(1)) if tp_m else None
        thesis = th_m.group(1).strip()[:100] if th_m else ""
        return sl, tp, thesis

    def _get_fresh_snapshot(self, need_premium: bool = True, max_age_sec: int = 60) -> Dict[str, Any]:
        """智能复用实时行情缓存：若请求需要跨境溢价但缓存不含溢价，自动重新拉取。"""
        if (
            self._last_snapshot is not None
            and (time.time() - self._last_snapshot_ts) < max_age_sec
            and ((not need_premium) or bool(self._last_snapshot.get("has_premium")))
        ):
            return self._last_snapshot
        snap = self.fetcher.fetch_realtime_snapshot(prev_prices=self.monitor.prev_prices, fetch_premium=need_premium)
        self._last_snapshot = snap
        self._last_snapshot_ts = time.time()
        return snap

    def handle_feishu_message(self, raw_text: str, chat_id: str) -> Union[str, Tuple[str, str, str]]:
        text = raw_text.strip()
        lower = text.lower()

        # 1. 帮助
        if lower in {"帮助", "help", "/help", "菜单", "指令", "?"}:
            return ("📖🐾 火箭喵喵·指令清单", HELP_TEXT, "blue")

        # 1.2 执行官极速复命（10分钟内有效，支持无空格、逗号和批量多笔）：如「已执行1，0.652，已执行2，1.330」
        if re.match(r"^(?:已执行|执行完成|成交|搞定|下单了|已下单|复命|ok)(?:[\s,，、;；:：!！\d].*|$)", text, flags=re.IGNORECASE):
            ack_res = self._handle_quick_ack_execution(text)
            if ack_res is not None:
                return ack_res

        # 1.3 放弃/取消待执行军令：「不执行」「不执行 2」「取消军令」
        if re.match(r"^(?:不执行|取消军令|放弃军令|跳过军令|作废军令)(?:[\s,，、\d].*|$)", text, flags=re.IGNORECASE):
            return self._handle_cancel_pending(text)

        # 1.5 免打扰开关
        if lower in {"静音", "勿扰", "免打扰", "暂停推送", "/mute"}:
            self.feishu.set_manual_quiet(True)
            return (
                "🌙🐾 已开启低打扰静音模式",
                "收到喵！已暂停常规早报/盘中/盘后推送。\n- 🛡️ 已持仓的**止损/移动保本/止盈**与**自定义到价盯盘**仍会第一时间提醒；\n- ☀️ 随时发 `恢复推送` 即可重新开启完整播报喵~",
                "grey",
            )
        if lower in {"恢复推送", "解除静音", "取消静音", "开播", "/unmute"}:
            self.feishu.set_manual_quiet(False)
            return (
                "☀️🐾 已恢复完整盯盘播报",
                "元气满格回来啦喵！盘前早报、10:30/14:00 盘中报告、15:05 盘后总结与盘中狙击预警已全部恢复~",
                "green",
            )

        # 1.6 误记后悔药：一键撤回最近一笔账本操作
        if lower in {"撤回", "撤销", "回滚", "undo", "/undo"}:
            try:
                res = self.portfolio.undo_last_action()
                return (
                    "↩️🐾 记账已一键撤回",
                    (
                        f"搞定喵！已回滚最近一笔操作：**{res['reverted_desc']}**（原操作时间 `{res['reverted_time']}`）\n"
                        f"- 回滚后可用现金：`{res['cash_after']:.2f}` 元 | 当前持仓：`{res['positions_count']}` 只\n"
                        "发 `持仓` 可立即核对最新账本喵~"
                    ),
                    "orange",
                )
            except Exception as exc:
                return ("😿 无法撤回", f"撤回失败喵：{exc}", "grey")

        # 2. 查持仓（带实时现价与浮盈亏）
        if lower in {"持仓", "查持仓", "资产", "账户", "账本", "我的持仓", "/portfolio"}:
            snap = self._get_fresh_snapshot(need_premium=False, max_age_sec=30)
            return ("📦🐾 我的小鱼干账本", self.portfolio.format_feishu_portfolio_reply(snap.get("quotes")), "turquoise")

        # 2.2 秒看 28 只自选实时涨跌榜（0 秒免等 LLM）
        if lower in {"行情", "榜单", "自选", "涨跌榜", "大盘", "/market"}:
            snap = self._get_fresh_snapshot(need_premium=True, max_age_sec=30)
            held = set(self.portfolio.get_state_snapshot().get("positions", {}).keys())
            return ("📊🐾 28只自选实时行情榜", self.fetcher.format_market_leaderboard(snap, held_symbols=held), "wathet")

        # 2.3 秒看 7 只跨境 T+0 ETF 实时 IOPV 溢价表（0 秒免等 LLM）
        if lower in {"溢价", "溢价率", "跨境", "跨境溢价", "/premium"}:
            snap = self._get_fresh_snapshot(need_premium=True, max_age_sec=60)
            return ("🌐🐾 跨境 T+0 实时溢价监控", self.fetcher.format_premium_board(snap), "indigo")

        # 2.4 秒查单只 ETF 详细指标（查 589160 / 查 纳指）
        query_m = re.match(r"^(?:查|查询|看看|看下|行情)\s+(\S+)$", text, flags=re.IGNORECASE)
        if query_m:
            sym = self.portfolio.resolve_symbol(query_m.group(1))
            if not sym:
                return ("😿 未找到标的", f"当前自选 ETF 池里没找到 `{query_m.group(1)}` 喵~ 可发 `加自选 6位代码` 加入监控，或发 `自选池` 查看清单。", "grey")
            need_p = bool(self.portfolio.etf_meta.get(sym, {}).get("is_cross_border"))
            snap = self._get_fresh_snapshot(need_premium=need_p, max_age_sec=30)
            pos = self.portfolio.get_state_snapshot().get("positions", {}).get(sym)
            return (f"🔎🐾 {self.portfolio.etf_meta[sym]['name']} 实时速查", self.fetcher.format_single_etf_summary(snap, sym, pos=pos), "blue")

        # 2.45 飞书动态管理自选池（自选池 / 加自选 510300 [T+0|T+1] / 删自选 510300）
        if lower in {"自选池", "自选列表", "监控列表", "watchlist", "/watchlist"}:
            t0_list = [f"`{x['symbol']}` {x['name']}" for x in self.fetcher.etf_pool if x.get("is_t0")]
            t1_list = [f"`{x['symbol']}` {x['name']}" for x in self.fetcher.etf_pool if not x.get("is_t0")]
            body = (
                f"当前共监控 **`{len(self.fetcher.etf_pool)}`** 只场内 ETF：\n"
                f"**🌐 T+0 跨境/港美股（{len(t0_list)} 只）**：\n" + "、".join(t0_list or ["无"]) + "\n\n"
                f"**📈 T+1 A股/跨市场（{len(t1_list)} 只）**：\n" + "、".join(t1_list or ["无"]) + "\n\n"
                "💡 发 `加自选 510300`（跨境可加 `T+0`）或 `删自选 510300` 随时热更新监控池喵~"
            )
            return ("📋🐾 当前自选 ETF 监控池", body, "indigo")

        add_wl_m = re.match(r"^(?:加自选|添加自选|新增自选|add)\s+(\d{6})(?:\s+(T\+0|T\+1|t0|t1))?(?:\s+(.+))?$", text, flags=re.IGNORECASE)
        if add_wl_m:
            code = add_wl_m.group(1)
            t_flag = (add_wl_m.group(2) or "").upper()
            force_t0 = True if t_flag in {"T+0", "T0"} else (False if t_flag in {"T+1", "T1"} else None)
            custom_name = (add_wl_m.group(3) or "").strip()
            return self._add_watchlist_symbol(code, force_t0=force_t0, custom_name=custom_name)

        del_wl_m = re.match(r"^(?:删自选|删除自选|移除自选|remove)\s+(\S+)$", text, flags=re.IGNORECASE)
        if del_wl_m:
            sym = self.portfolio.resolve_symbol(del_wl_m.group(1))
            if not sym:
                return ("😿 未找到标的", f"当前自选池中没有 `{del_wl_m.group(1)}` 喵~", "grey")
            return self._remove_watchlist_symbol(sym)

        # 2.5 查看当前 AI 自主潜伏狙击线与手动价格提醒
        if lower in {"盯盘清单", "提醒清单", "我的盯盘", "价格提醒", "潜伏线", "狙击线", "/alerts", "/traps"}:
            alerts = self.monitor.list_price_alerts()
            if not alerts:
                return (
                    "🎯🐾 本喵当前潜伏狙击线清单",
                    "本喵当前尚未布控潜伏线，将在下次盘前早报 / 盘中巡检时根据 K 线与大盘自动埋伏高盈亏比价位喵~",
                    "blue",
                )
            lines = ["**🎯 本喵每 2 分钟正在死死盯控的潜伏狙击线**："]
            for a in alerts:
                src_badge = "🎯AI自主潜伏" if a.get("source") == "ai" else "⏰手动提醒"
                note_s = f"（{a['note']}）" if a.get("note") else ""
                lines.append(f"- `{src_badge}` **{a['name']}** (`{a['symbol']}`) `{a['op']} {float(a['target_price']):.3f}`{note_s} · `{a.get('created_at', '')}`")
            lines.append("\n💡 本喵会在早报/盘中自动更新和清理过期狙击线；如需手动清除可发 `取消盯盘 代码`。")
            return ("🎯🐾 本喵当前潜伏狙击线清单", "\n".join(lines), "blue")

        cancel_alert_m = re.match(r"^(?:取消盯盘|删除盯盘|取消提醒)\s*(\S*)$", text)
        if cancel_alert_m:
            target = cancel_alert_m.group(1).strip()
            if not target or target in {"全部", "all", "*"}:
                cnt = self.monitor.remove_price_alert(None)
                return ("⏰🐾 盯盘提醒已清空", f"已清空全部 `{cnt}` 条自定义价格盯盘提醒喵~", "grey")
            sym = self.portfolio.resolve_symbol(target)
            if not sym:
                return ("😿 未找到标的", f"28 只自选里没找到 `{target}` 喵~", "grey")
            cnt = self.monitor.remove_price_alert(sym)
            return ("⏰🐾 盯盘提醒已取消", f"已取消 **{self.portfolio.etf_meta[sym]['name']}**(`{sym}`) 的 `{cnt}` 条价格提醒喵~", "grey")

        alert_m = re.match(
            r"^(?:盯盘|提醒|价格提醒|警报)\s+(\S+)\s*(<=|>=|<|>|跌破|低于|低吸|突破|高于|涨破)\s*(\d+(?:\.\d+)?)(?:\s+(.+))?$",
            text,
        )
        if alert_m:
            sym = self.portfolio.resolve_symbol(alert_m.group(1))
            if not sym:
                return ("😿 未找到标的", f"28 只自选里没找到 `{alert_m.group(1)}` 喵~", "grey")
            op_raw = alert_m.group(2)
            tgt_p = float(alert_m.group(3))
            note = (alert_m.group(4) or "").strip()
            name = str(self.portfolio.etf_meta[sym].get("name", sym))
            item = self.monitor.add_price_alert(sym, op_raw, tgt_p, name=name, note=note)
            note_line = f"\n- 备注：{item['note']}" if item.get("note") else ""
            return (
                "⏰🐾 自定义价格盯盘已生效",
                f"收到喵！本喵每 2 分钟都会死死盯住 **{name}** (`{sym}`)：\n"
                f"- 触发条件：现价 **`{item['op']} {item['target_price']:.3f}`** 元{note_line}\n"
                "- 一旦触达立刻弹窗并自动请 AI 做一次深度复核喵！发 `盯盘清单` 可随时查看。",
                "green",
            )

        # 3. 立即生成盘前隔夜早报
        if lower in {"早报", "盘前", "盘前早报", "隔夜", "隔夜消息", "/premarket"}:
            threading.Thread(
                target=self.run_premarket_briefing,
                kwargs={"force": True, "target_chat_id": chat_id},
                daemon=True,
            ).start()
            return ("🌅🐾 正在整理盘前早报", "🚀🐾 收到喵！本喵正在通宵扒取隔夜外盘和 200 条电报，结合你的 28 只自选 ETF 整理早报，稍等几秒卡片马上飞过去~", "wathet")

        # 4. 立即分析/扫描
        if lower in {"分析", "扫描", "立即扫描", "立即分析", "盘面", "战报", "/scan"}:
            threading.Thread(
                target=self.run_monitor_cycle,
                kwargs={
                    "is_digest": True,
                    "digest_label": "🚀🐾 火箭喵喵·手动实时战报",
                    "force": True,
                    "target_chat_id": chat_id,
                },
                daemon=True,
            ).start()
            return ("🚀🐾 正在实时扫盘分析", "🚀🐾 火箭喵喵起飞啦！正在狂扫大盘广度 + 实时外盘 + 28 只自选 ETF + 新增电报，马上把最新操盘卡片送到你手里喵~", "blue")

        # 4.5 立即触发盘后收盘总结与胜率统计
        if lower in {"复盘", "胜率", "战绩", "收盘复盘", "盘后", "盘后总结", "/review"}:
            threading.Thread(
                target=self.run_eod_review,
                kwargs={"force": True, "target_chat_id": chat_id},
                daemon=True,
            ).start()
            return ("📊🐾 正在生成盘后复盘", "📊🐾 收到喵！本喵正在汇总今日收盘强弱、持仓诊断、明日关注与 7 日胜率，盘后总结卡片马上送到~", "purple")

        # 4.6 查看或手动整理模型长期备忘录
        if lower in {"备忘录", "记忆", "查看记忆", "模型记忆", "/memo"}:
            return ("🧠🐾 模型长期备忘录", self.memory.read_memory(max_chars=2500), "indigo")

        if lower in {"整理记忆", "更新记忆", "蒸馏记忆", "/evolve"}:
            def _do_evolve() -> None:
                cur_mem = self.memory.read_memory()
                snap = self.fetcher.fetch_realtime_snapshot(prev_prices=self.monitor.prev_prices, fetch_premium=False)
                rev = self.portfolio.evaluate_signal_review(snap.get("quotes", {}), days=7)
                evolved = self.brain.evolve_model_memory(
                    current_time=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    current_memory=cur_mem,
                    market_and_movers=snap.get("indices_markdown", "-"),
                    eod_summary={"market_summary": self._last_report_summary or "手动触发整理", "holding_review": "-", "tomorrow_plan": "-"},
                    review_details=f"近7日信号: {rev['rolling_stats']}",
                )
                if evolved:
                    self.memory.apply_evolved_memory(
                        market_regime=evolved["market_regime"],
                        etf_lessons=evolved["etf_lessons"],
                        change_summary=evolved["change_summary"],
                    )
                    self.feishu.send_card(
                        "🧠🐾 模型备忘录整理完成",
                        f"**本次演进**：{evolved['change_summary']}\n---\n{self.memory.read_memory(max_chars=2000)}",
                        template="turquoise",
                        chat_id=chat_id,
                    )
            threading.Thread(target=_do_evolve, daemon=True).start()
            return "🧠🐾 收到喵！本喵正在把近期经验重新整理蒸馏进 `memo/model_memory.md`，马上把整理结果发给你~"

        # 5. 人工复盘笔记（同时写入日志与模型长期备忘录板块 4）
        note_m = re.match(r"^(?:笔记|复盘|备忘|note)\s+(.+)$", text, flags=re.IGNORECASE)
        if note_m:
            note = note_m.group(1).strip()
            self.portfolio.record_human_journal({"event": "MANUAL_NOTE", "note": note})
            self.memory.append_human_note(note)
            return f"📝 本喵已经工工整整写进 `memo/model_memory.md` 长期备忘录啦，以后每次做判断都会牢牢记住喵：\n> {note}"

        # 6. 校准可用现金
        cash_m = re.match(r"^(?:现金|可用现金|同步现金|资金|cash)\s*[:：=]?\s*(\d+(?:\.\d+)?)$", text, flags=re.IGNORECASE)
        if cash_m:
            amt = float(cash_m.group(1))
            res = self.portfolio.set_cash(amt)
            return f"🐟 收到喵！小鱼干可用现金已校准为 `{res['cash_available']:.2f}` 元！"

        # 7. 修改持仓止损止盈: 止损止盈 589160 0.96 1.10
        sltp_m = re.match(
            r"^(?:止损止盈|设置止损止盈|改止损止盈|止损)\s+(\S+)\s+(\d+(?:\.\d+)?)\s+(\d+(?:\.\d+)?)$",
            text,
        )
        if sltp_m:
            sym = self.portfolio.resolve_symbol(sltp_m.group(1))
            if not sym:
                return f"😿 哎呀，28 只自选 ETF 里没找到 `{sltp_m.group(1)}` 喵~"
            try:
                res = self.portfolio.update_sl_tp(sym, stop_loss=float(sltp_m.group(2)), take_profit=float(sltp_m.group(3)))
                return (
                    f"🛡️ 搞定喵！已更新 **{res['name']}** (`{sym}`) 守护线：\n"
                    f"- 止损位：`{res['stop_loss']:.3f}` | 止盈位：`{res['take_profit']:.3f}`\n"
                    "本喵每 2 分钟都会帮主人死死盯住这两条线！"
                )
            except Exception as exc:
                return f"😿 修改失败喵：{exc}"

        # 7. 结构化买入/卖出: 买了 589160 200 1.015 [止损0.96 止盈1.10]
        trade_m = re.match(
            r"^(买了|买入|建仓|加仓|buy|卖了|卖出|减仓|清仓|sell)\s+(\S+)\s+(\d+)\s*(?:份|股)?\s*[@价]?\s*(\d+(?:\.\d+)?)",
            text,
            flags=re.IGNORECASE,
        )
        if trade_m:
            verb = trade_m.group(1).lower()
            is_buy = verb in {"买了", "买入", "建仓", "加仓", "buy"}
            sym = self.portfolio.resolve_symbol(trade_m.group(2))
            qty = int(trade_m.group(3))
            price = float(trade_m.group(4))
            sl, tp, thesis = self._parse_sl_tp_extras(text)
            if not sym:
                return f"❌ 未在你的 28 只自选 ETF 中识别到 `{trade_m.group(2)}`，请核对代码或名称。"
            res_t = self._execute_feishu_trade(is_buy, sym, qty, price, sl, tp, thesis)
            if not (isinstance(res_t, tuple) and res_t[2] == "red"):
                self._remove_matching_pending_order(sym, is_buy)
            return res_t

        # 8. AI 统一指令解析与安全写账路由（支持口语多笔买卖/清仓/军令复命/改止损/同步账本/长期备忘，Python硬校验落盘）
        is_question = any(
            q in text
            for q in ("?", "？", "吗", "么", "呢", "要不要", "能不能", "可以买", "可以卖", "值得", "怎么看", "为啥", "为什么", "建议", "帮我看", "追不追", "要不要追", "如果")
        )
        has_action_clue = any(
            k in text
            for k in (
                "买了", "买入", "建仓", "加仓", "卖了", "卖出", "清了", "清仓", "减仓", "平了", "平仓",
                "成交", "执行", "复命", "止损", "止盈", "账本", "同步", "更新", "校准", "修正",
                "可用资金", "可用现金", "总资产", "总市值", "持有", "持仓", "现金",
                "不执行", "跳过", "放弃", "取消", "撤回", "撤销", "记住", "以后", "别再", "不要再",
                "均已", "全卖", "全清", "都卖", "都买", "成本",
            )
        )
        active_pending, expired_pending = self._load_pending_orders_split()
        # 提速：仅当文本含明确记账/执行线索，或存在未过期的有效军令且文本较短时才走路由器，避免闲聊触发 2 次大模型
        should_route = (not is_question) and (
            has_action_clue or (bool(active_pending) and len(text) <= 36)
        )
        if should_route:
            state_now = self.portfolio.get_state_snapshot()
            snap_quotes = self._last_snapshot.get("quotes", {}) if self._last_snapshot else {}
            with self._chat_lock:
                hist_copy = list(self._chat_history)
            routed = self.brain.route_user_instruction(
                user_text=text,
                portfolio_state=state_now,
                pending_orders_context=self._format_pending_orders_context(),
                live_quotes=snap_quotes,
                chat_history=hist_copy,
            )
            if routed:
                ai_exec_res = self._execute_ai_routed_actions(routed, text)
                if ai_exec_res is not None:
                    with self._chat_lock:
                        self._chat_history.append({"role": "user", "content": text[:200]})
                        self._chat_history.append({"role": "assistant", "content": f"[{ai_exec_res[0]}] {ai_exec_res[1][:260]}"})
                        if len(self._chat_history) > 10:
                            del self._chat_history[:-10]
                    return ai_exec_res
            else:
                fb = self._fallback_parse_portfolio_sync(text)
                if fb:
                    return self._execute_feishu_portfolio_sync(fb)

        # 9. 火箭喵喵自由 AI 对话（结合实时大盘广度 + 外盘 + 真实持仓 + 待执行军令 + 点名 ETF K线盘口 + 当日快讯 + 今日作战计划）
        reply_text = self._handle_ai_chat(text)
        return ("💬🐾 火箭喵喵·盘面问答", reply_text, "blue")

    def _execute_ai_routed_actions(self, routed: Dict[str, Any], raw_text: str) -> Optional[Tuple[str, str, str]]:
        """执行 AI 统一路由器输出的结构化动作数组（全部经由 Python 硬风控与 10 分钟 TTL 校验，绝不让 AI 直接改文件）。"""
        mode = str(routed.get("mode", "CHAT_ONLY")).strip().upper()
        if mode == "NEED_CLARIFICATION":
            q = str(routed.get("clarify_question") or "主人，这条记账指令还缺一点关键信息（比如成交价或标的），麻烦补充一句本喵立刻入账喵~").strip()
            return ("🤔🐾 请主人确认一下细节", q, "orange")
        if mode != "EXECUTE_ACTIONS":
            return None

        actions = routed.get("actions") or []
        if not isinstance(actions, list) or not actions:
            return None

        active_orders, expired_orders = self._load_pending_orders_split()
        pending_syms = [str(o.get("symbol", "")).zfill(6) for o in active_orders]
        ok_lines: List[str] = []
        err_lines: List[str] = []
        touched_ledger = False

        for act in actions[:10]:
            if not isinstance(act, dict):
                continue
            atype = str(act.get("type", "")).strip().upper()

            if atype == "ACK_PENDING":
                if not active_orders:
                    if expired_orders:
                        err_lines.append(f"⏰ 军令已超过 {self._pending_order_ttl_min} 分钟自动作废，无法按旧军令复命；请直接报标的与实际成交价")
                    else:
                        err_lines.append("ℹ️ 当前没有有效待执行军令")
                    continue
                target_idx: Optional[int] = None
                raw_idx = act.get("index")
                raw_sym = self.portfolio.resolve_symbol(str(act.get("symbol") or ""), preferred_symbols=pending_syms)
                if raw_idx is not None:
                    try:
                        idx_i = int(raw_idx) - 1
                        if 0 <= idx_i < len(active_orders):
                            target_idx = idx_i
                    except (TypeError, ValueError):
                        pass
                if target_idx is None and raw_sym:
                    for i, o in enumerate(active_orders):
                        if str(o.get("symbol", "")).zfill(6) == raw_sym:
                            target_idx = i
                            break
                if target_idx is None and len(active_orders) == 1:
                    target_idx = 0
                if target_idx is None:
                    err_lines.append("⚠️ 未匹配到对应的有效待执行军令")
                    continue
                chosen = active_orders[target_idx]
                try:
                    p_ov = float(act["price"]) if act.get("price") is not None else 0.0
                except (TypeError, ValueError):
                    p_ov = 0.0
                fill_p = p_ov if p_ov > 0 else float(chosen["ref_price"])
                res = self._execute_feishu_trade(
                    is_buy=bool(chosen["is_buy"]),
                    symbol=str(chosen["symbol"]),
                    quantity=int(chosen["quantity"]),
                    price=fill_p,
                    stop_loss=chosen.get("stop_loss"),
                    take_profit=chosen.get("take_profit"),
                    buy_thesis=str(chosen.get("thesis") or ""),
                )
                if isinstance(res, tuple) and res[2] == "red":
                    err_lines.append(f"❌ {chosen.get('name', chosen['symbol'])}：{res[1]}")
                else:
                    touched_ledger = True
                    side_cn = "买入" if chosen["is_buy"] else "卖出"
                    ok_lines.append(
                        f"✅ 复命{side_cn} **{chosen.get('name', chosen['symbol'])}**(`{chosen['symbol']}`) "
                        f"`{chosen['quantity']}` 份 @ **`{fill_p:.3f}`**"
                    )
                    active_orders.pop(target_idx)
                    self._write_pending_orders_list(active_orders)

            elif atype == "CANCEL_PENDING":
                if not active_orders:
                    ok_lines.append("ℹ️ 当前已无待执行军令")
                    continue
                raw_idx = act.get("index")
                raw_sym = self.portfolio.resolve_symbol(str(act.get("symbol") or ""), preferred_symbols=pending_syms)
                if raw_idx is None and not raw_sym:
                    cnt = len(active_orders)
                    active_orders = []
                    self._write_pending_orders_list([])
                    ok_lines.append(f"🗑️ 已取消全部 `{cnt}` 笔待执行军令")
                else:
                    dropped_name = ""
                    if raw_idx is not None:
                        try:
                            idx_i = int(raw_idx) - 1
                            if 0 <= idx_i < len(active_orders):
                                dropped = active_orders.pop(idx_i)
                                dropped_name = f"{dropped.get('name', dropped['symbol'])}({dropped['symbol']})"
                        except (TypeError, ValueError):
                            pass
                    if not dropped_name and raw_sym:
                        for i, o in enumerate(active_orders):
                            if str(o.get("symbol", "")).zfill(6) == raw_sym:
                                dropped = active_orders.pop(i)
                                dropped_name = f"{dropped.get('name', dropped['symbol'])}({dropped['symbol']})"
                                break
                    self._write_pending_orders_list(active_orders)
                    if dropped_name:
                        ok_lines.append(f"🗑️ 已取消军令：**{dropped_name}**")

            elif atype in {"BUY", "SELL"}:
                is_buy = atype == "BUY"
                sym = self.portfolio.resolve_symbol(str(act.get("symbol") or ""), preferred_symbols=pending_syms)
                if not sym:
                    err_lines.append(f"❌ 未识别标的 `{act.get('symbol')}`")
                    continue
                try:
                    price = float(act.get("price") or 0.0)
                except (TypeError, ValueError):
                    price = 0.0
                try:
                    qty = int(float(act.get("quantity") or 0))
                except (TypeError, ValueError):
                    qty = 0
                if (not is_buy) and (qty <= 0 or bool(act.get("sell_all"))):
                    pos_cur = self.portfolio.get_state_snapshot().get("positions", {}).get(sym)
                    if pos_cur and int(pos_cur.get("available_qty", 0)) > 0:
                        qty = int(pos_cur["available_qty"])
                if price <= 0:
                    err_lines.append(f"⚠️ **{self.portfolio.etf_meta[sym]['name']}**(`{sym}`) 缺少合法成交价，未入账（请补充成交价）")
                    continue
                if qty <= 0:
                    err_lines.append(f"⚠️ **{self.portfolio.etf_meta[sym]['name']}**(`{sym}`) 缺少合法份数或当前无可卖持仓，未入账")
                    continue
                res = self._execute_feishu_trade(
                    is_buy=is_buy,
                    symbol=sym,
                    quantity=qty,
                    price=price,
                    stop_loss=act.get("stop_loss"),
                    take_profit=act.get("take_profit"),
                    buy_thesis=str(act.get("buy_thesis") or ""),
                )
                if isinstance(res, tuple) and res[2] == "red":
                    err_lines.append(f"❌ {self.portfolio.etf_meta[sym]['name']}({sym})：{res[1]}")
                else:
                    touched_ledger = True
                    self._remove_matching_pending_order(sym, is_buy)
                    side_cn = "买入" if is_buy else "卖出"
                    ok_lines.append(
                        f"✅ {side_cn} **{self.portfolio.etf_meta[sym]['name']}**(`{sym}`) `{qty}` 份 @ **`{price:.3f}`**"
                    )

            elif atype == "SYNC_PORTFOLIO":
                res = self._execute_feishu_portfolio_sync(act)
                if len(actions) == 1:
                    return res
                if res[2] == "red":
                    err_lines.append(f"❌ 账本同步失败：{res[1]}")
                else:
                    touched_ledger = True
                    ok_lines.append("✅ 已完成全量账本与持仓同步")

            elif atype == "SET_CASH":
                try:
                    c_val = float(act.get("cash"))
                    res_c = self.portfolio.set_cash(c_val)
                    touched_ledger = True
                    ok_lines.append(f"✅ 可用现金已校准为 **`{res_c['cash_available']:.2f}`** 元")
                except Exception as exc:
                    err_lines.append(f"❌ 现金校准失败：{exc}")

            elif atype == "UPDATE_SL_TP":
                sym = self.portfolio.resolve_symbol(str(act.get("symbol") or ""), preferred_symbols=pending_syms)
                if not sym:
                    err_lines.append(f"❌ 未识别改止损标的 `{act.get('symbol')}`")
                    continue
                try:
                    res_s = self.portfolio.update_sl_tp(sym, act.get("stop_loss"), act.get("take_profit"))
                    touched_ledger = True
                    ok_lines.append(
                        f"🛡️ 已更新 **{res_s['name']}**(`{sym}`) 止损 `{res_s['stop_loss']}` / 止盈 `{res_s['take_profit']}`"
                    )
                except Exception as exc:
                    err_lines.append(f"❌ 更新守护线失败：{exc}")

            elif atype == "UNDO":
                try:
                    res_u = self.portfolio.undo_last_action()
                    touched_ledger = True
                    ok_lines.append(f"↩️ 已撤回：**{res_u['reverted_desc']}**")
                except Exception as exc:
                    err_lines.append(f"❌ 撤回失败：{exc}")

            elif atype == "ADD_NOTE":
                note = str(act.get("note") or "").strip()[:140]
                if note:
                    self.portfolio.record_human_journal({"event": "MANUAL_NOTE", "note": note})
                    self.memory.append_human_note(note)
                    ok_lines.append(f"📝 已记入长期操盘备忘录：`{note}`")

        if not ok_lines and not err_lines:
            return None

        lines: List[str] = []
        brief_note = str(routed.get("brief_ack_note") or "").strip()
        if brief_note:
            lines.append(f"**{brief_note}**")
        lines.extend(ok_lines)
        lines.extend(err_lines)
        if touched_ledger:
            snap_q = self._get_fresh_snapshot(need_premium=False, max_age_sec=60).get("quotes", {})
            val = self.portfolio.get_valuation(snap_q)
            held_brief = (
                "、".join(f"{p['name']}({p.get('total_qty', 0)}份)" for p in val.get("positions", []))
                if val.get("positions")
                else "空仓"
            )
            lines.append("---")
            lines.append(
                f"🐟 **最新账本**：总资产 `{val['total_assets']:.2f}` 元 | 可用现金 **`{val['cash_available']:.2f}`** 元 | "
                f"持仓：`{held_brief}`"
            )
            lines.append("💡 *以上已正式写入 `data/portfolio.json`；若有任何误判，发 `撤回` 一键回滚喵~*")

        tpl = "green" if (ok_lines and not err_lines) else ("orange" if ok_lines else "red")
        title = "✅🐾 AI 已解析并完成账本更新" if (touched_ledger and ok_lines) else ("📝🐾 指令已执行" if ok_lines else "⚠️ 指令未完成入账")
        return (title, "\n".join(lines), tpl)

    def _fallback_parse_portfolio_sync(self, text: str) -> Optional[Dict[str, Any]]:
        """当大模型解析超时或失败时，本地正则兜底解析「可用资金 + 多行 6位代码/份数/市值」整账本同步消息。"""
        cash_m = re.search(r"(?:可用资金|可用现金|现金)\s*[:：=]?\s*(\d+(?:\.\d+)?)", text)
        cash_val = float(cash_m.group(1)) if cash_m else None
        positions: List[Dict[str, Any]] = []
        for line in text.splitlines():
            code_m = re.search(r"(?<!\d)(\d{6})(?!\d)", line)
            qty_m = re.search(r"(?:持有|持仓|数量)?\s*(\d+)\s*(?:份|股)", line)
            if code_m and qty_m:
                sym = code_m.group(1)
                qty = int(qty_m.group(1))
                mv_m = re.search(r"市值\s*[:：=]?\s*(\d+(?:\.\d+)?)", line)
                cost_m = re.search(r"(?:成本|均价)\s*[:：=]?\s*(\d+(?:\.\d+)?)", line)
                positions.append(
                    {
                        "symbol": sym,
                        "quantity": qty,
                        "avg_cost": float(cost_m.group(1)) if cost_m else None,
                        "market_value": float(mv_m.group(1)) if mv_m else None,
                        "bought_today": False,
                    }
                )
        if positions or cash_val is not None:
            return {"intent": "SYNC_PORTFOLIO", "cash": cash_val, "replace_all": bool(positions), "positions": positions}
        return None

    def _execute_feishu_portfolio_sync(self, parsed: Dict[str, Any]) -> Tuple[str, str, str]:
        try:
            snap = self._get_fresh_snapshot(need_premium=False, max_age_sec=60)
            quotes = snap.get("quotes", {})
            raw_positions = parsed.get("positions") or []
            cash_val = parsed.get("cash")
            replace_all = bool(parsed.get("replace_all", True)) if raw_positions else False
            res = self.portfolio.sync_portfolio_snapshot(
                positions_input=raw_positions,
                cash_available=float(cash_val) if cash_val is not None else None,
                quotes=quotes,
                replace_all=replace_all,
                source="feishu",
            )
            val = self.portfolio.get_valuation(quotes)
            lines = [
                "✅ **已正式写入本地 `data/portfolio.json` 账本并开启 2 分钟持仓盯盘喵！**",
                f"- 总资产：**`{val['total_assets']:.2f}`** 元 | 持仓市值：**`{val['market_value']:.2f}`** 元 | 可用现金：**`{val['cash_available']:.2f}`** 元",
                f"- 累计盈亏：`{val['total_pnl']:+.2f}` 元 (`{val['total_pnl_pct']:+.2f}%`)",
            ]
            if res.get("synced_items"):
                lines.append("\n**📦 已落盘持仓明细**：")
                for it in res["synced_items"]:
                    rule = "T+0" if it["is_t0"] else "T+1"
                    lines.append(
                        f"- **{it['name']}** (`{it['symbol']}` | `{rule}`) `{it['quantity']}` 份 | "
                        f"基准价 `{it['avg_cost']:.3f}` ({it['cost_source']}) | 止损 `{it['stop_loss']:.3f}` / 止盈 `{it['take_profit']:.3f}`"
                    )
            if res.get("skipped_items"):
                lines.append(f"\n⚠️ 未识别并跳过：{', '.join(res['skipped_items'])}")
            lines.append("\n💡 *之后定时战报与 2 分钟盯盘都会严格按此账本执行！如需回滚发 `撤回`，改守护线发 `止损止盈 代码 止损 止盈`。*")
            return ("✅🐾 账本与持仓已正式同步入库", "\n".join(lines), "green")
        except Exception as exc:
            return ("❌ 账本同步失败", f"同步账本失败喵：{exc}", "red")

    def _extract_mentioned_symbols(self, text: str) -> List[str]:
        found: List[str] = []
        for code in re.findall(r"\b\d{6}\b", text):
            if code in self.portfolio.etf_meta and code not in found:
                found.append(code)
        low = text.lower()
        for sym, meta in self.portfolio.etf_meta.items():
            if sym in found:
                continue
            name_clean = str(meta.get("name", "")).lower().replace("etf", "")
            kws = [name_clean] + [str(k).lower() for k in meta.get("keywords", [])[:3]]
            if any(k and len(k) >= 2 and k in low for k in kws):
                found.append(sym)
            if len(found) >= 4:
                break
        return found

    def _handle_ai_chat(self, user_text: str) -> str:
        mentioned = self._extract_mentioned_symbols(user_text)
        # 若用户没点名具体标的，但手里有持仓，则自动带上已持仓的 K 线与盘口方便讨论
        if not mentioned:
            mentioned = list(self.portfolio.get_state_snapshot().get("positions", {}).keys())[:4]

        need_prem = any(bool(self.portfolio.etf_meta.get(s, {}).get("is_cross_border")) for s in mentioned) or ("溢价" in user_text)
        snap = self._get_fresh_snapshot(need_premium=need_prem, max_age_sec=60)

        quotes = snap.get("quotes", {})
        portfolio_summary = self.portfolio.format_portfolio_summary(quotes)
        quota_stats = self.portfolio.get_today_trade_quota_stats()
        kline_details = self.fetcher.format_kline_and_tape_details(quotes, mentioned) if mentioned else ""

        # 自由对话轻量附带当日最新相关快讯：短问候/纯账本闲聊跳过外部电报抓取提速 2~3 秒
        chat_news_md = ""
        is_casual_short = (len(user_text.strip()) <= 8) and (not mentioned) and not any(
            k in user_text for k in ("新闻", "消息", "利好", "利空", "大盘", "行情", "美股", "港股", "情况", "怎么")
        )
        if not is_casual_short:
            try:
                today_str = datetime.now().strftime("%Y-%m-%d")
                telegraphs = [
                    t for t in self.fetcher._fetch_cls_telegraph(limit=30)
                    if not t.get("pub_date") or t.get("pub_date") == today_str
                ]
                rel_lines: List[str] = []
                if mentioned:
                    for sym in mentioned[:2]:
                        meta = self.portfolio.etf_meta.get(sym, {})
                        kws = [str(k).lower() for k in meta.get("keywords", []) if k]
                        for t in telegraphs:
                            rl = t["raw"].lower()
                            if sym in rl or any(_match_keyword(k, rl) for k in kws if len(k) >= 2):
                                rel_lines.append(f"- [{t['time']}|{t['source']}] {t['title']}")
                                if len(rel_lines) >= 3:
                                    break
                if len(rel_lines) < 3:
                    for t in telegraphs[:3]:
                        line = f"- [{t['time']}|{t['source']}] {t['title']}"
                        if line not in rel_lines:
                            rel_lines.append(line)
                chat_news_md = "\n".join(rel_lines[:5])
            except Exception:
                chat_news_md = ""

        with self._chat_lock:
            history_copy = list(self._chat_history)

        reply = self.brain.chat_with_user(
            user_message=user_text,
            indices_markdown=snap.get("indices_markdown", "-"),
            portfolio_summary=portfolio_summary,
            mentioned_kline_details=kline_details,
            last_report_summary=self._last_report_summary,
            quota_stats=quota_stats,
            chat_history=history_copy,
            model_memory=self.memory.read_memory(),
            global_markdown=snap.get("global_markdown", "-"),
            fresh_news_markdown=chat_news_md,
            intraday_plan=self._format_intraday_plan(),
            market_time_status=self.fetcher.get_market_session_status(),
            pending_orders_summary=self._format_pending_orders_context(),
            quant_board=snap.get("quant_board_markdown", ""),
        )

        with self._chat_lock:
            self._chat_history.append({"role": "user", "content": user_text[:200]})
            self._chat_history.append({"role": "assistant", "content": reply[:350]})
            if len(self._chat_history) > 10:
                del self._chat_history[:-10]
        return reply

    def _reload_etf_pool_everywhere(self) -> None:
        pool = list(self.config.get("etf_pool", []))
        meta = {str(item["symbol"]).zfill(6): item for item in pool}
        self.fetcher.etf_pool = pool
        self.fetcher.etf_meta = meta
        self.portfolio.etf_pool = pool
        self.portfolio.etf_meta = meta
        self.brain.etf_pool = pool
        self.brain.etf_meta = meta
        self._last_snapshot = None

    def _add_watchlist_symbol(
        self,
        code: str,
        force_t0: Optional[bool] = None,
        custom_name: str = "",
    ) -> Tuple[str, str, str]:
        sym = str(code).zfill(6)
        if sym in self.fetcher.etf_meta:
            m = self.fetcher.etf_meta[sym]
            return ("ℹ️ 已在自选池中", f"**{m['name']}** (`{sym}`) 已经在监控池里啦喵，无需重复添加~", "blue")

        ex = "sh" if sym.startswith(("5", "6", "9")) else "sz"
        full_code = f"{ex}{sym}"
        detected_name = custom_name
        live_price: Optional[float] = None
        try:
            q_map = self.fetcher._fetch_tencent_batch([full_code])
            q = q_map.get(full_code)
            if q:
                detected_name = detected_name or str(q.get("name") or sym)
                live_price = float(q.get("price") or 0.0)
        except Exception:
            pass
        if not detected_name:
            return ("😿 代码校验失败", f"未能查到 `{sym}` 的实时行情，请核对 6 位场内 ETF 代码是否正确喵~", "red")

        # 若未显式指定 T+0 / T+1，则对典型 QDII 代码段（513xxx / 15950x / 159941 等）给出智能默认并提示可核对
        if force_t0 is None:
            is_t0 = sym.startswith(("513", "15950", "159941", "15960")) or any(
                k in detected_name for k in ("纳斯达克", "标普", "恒生", "港股", "中概", "日经", "德国", "法国", "沙特")
            )
        else:
            is_t0 = bool(force_t0)

        clean_kw = detected_name.replace("ETF", "").replace("etf", "").strip()
        new_entry = {
            "symbol": sym,
            "exchange": ex,
            "name": detected_name,
            "category": "自定义自选",
            "is_primary": True,
            "is_t0": is_t0,
            "is_cross_border": is_t0,
            "keywords": [k for k in [clean_kw, detected_name] if k],
        }

        wl_path = BASE_DIR / "data" / "custom_watchlist.json"
        wl_path.parent.mkdir(parents=True, exist_ok=True)
        overlay: Dict[str, Any] = {"added": [], "removed": []}
        if wl_path.exists():
            try:
                raw_ov = json.loads(wl_path.read_text(encoding="utf-8"))
                if isinstance(raw_ov, dict):
                    overlay["added"] = list(raw_ov.get("added") or [])
                    overlay["removed"] = list(raw_ov.get("removed") or [])
            except Exception:
                pass
        overlay["removed"] = [s for s in overlay["removed"] if str(s).zfill(6) != sym]
        overlay["added"] = [x for x in overlay["added"] if str(x.get("symbol", "")).zfill(6) != sym]
        overlay["added"].append(new_entry)
        wl_path.write_text(json.dumps(overlay, ensure_ascii=False, indent=2), encoding="utf-8")

        self.config.setdefault("etf_pool", []).append(new_entry)
        self._reload_etf_pool_everywhere()
        try:
            self.fetcher.refresh_history_cache(force=False)
        except Exception:
            pass

        rule_s = "T+0 跨境" if is_t0 else "T+1"
        p_s = f" | 当前价 `{live_price:.3f}`" if live_price else ""
        return (
            "✨🐾 新增自选 ETF 成功",
            (
                f"已将 **{detected_name}** (`{sym}` | `{rule_s}`{p_s}) 加入 2 分钟实时监控池喵！\n"
                f"- 当前监控总数：`{len(self.fetcher.etf_pool)}` 只\n"
                "- 💡 若 T+0/T+1 制度需调整，可先 `删自选 {sym}` 再发 `加自选 {sym} T+0` 或 `T+1`。"
            ).format(sym=sym),
            "green",
        )

    def _remove_watchlist_symbol(self, symbol: str) -> Tuple[str, str, str]:
        sym = str(symbol).zfill(6)
        pos = self.portfolio.get_state_snapshot().get("positions", {}).get(sym)
        if pos and int(pos.get("total_qty", 0)) > 0:
            return ("⚠️ 暂不可移除", f"你当前仍持有 **{pos.get('name', sym)}** (`{sym}`) `{pos['total_qty']}` 份，清仓后再移出自选池哦喵~", "orange")

        meta = self.fetcher.etf_meta.get(sym, {})
        name = str(meta.get("name", sym))

        wl_path = BASE_DIR / "data" / "custom_watchlist.json"
        wl_path.parent.mkdir(parents=True, exist_ok=True)
        overlay: Dict[str, Any] = {"added": [], "removed": []}
        if wl_path.exists():
            try:
                raw_ov = json.loads(wl_path.read_text(encoding="utf-8"))
                if isinstance(raw_ov, dict):
                    overlay["added"] = list(raw_ov.get("added") or [])
                    overlay["removed"] = list(raw_ov.get("removed") or [])
            except Exception:
                pass
        overlay["added"] = [x for x in overlay["added"] if str(x.get("symbol", "")).zfill(6) != sym]
        if sym not in {str(s).zfill(6) for s in overlay["removed"]}:
            overlay["removed"].append(sym)
        wl_path.write_text(json.dumps(overlay, ensure_ascii=False, indent=2), encoding="utf-8")

        self.config["etf_pool"] = [x for x in self.config.get("etf_pool", []) if str(x.get("symbol", "")).zfill(6) != sym]
        self._reload_etf_pool_everywhere()
        return (
            "🗑️🐾 已移出自选监控池",
            f"已将 **{name}** (`{sym}`) 移出监控池，当前监控总数：`{len(self.fetcher.etf_pool)}` 只喵~",
            "grey",
        )

    def _execute_feishu_trade(
        self,
        is_buy: bool,
        symbol: str,
        quantity: int,
        price: float,
        stop_loss: Optional[float] = None,
        take_profit: Optional[float] = None,
        buy_thesis: str = "",
    ) -> Union[str, Tuple[str, str, str]]:
        try:
            if is_buy:
                # 自动继承近 2 小时内 AI 对该标的刚给出的精准止损/止盈与开仓逻辑
                inherited_note = ""
                cached = self._recent_ai_recs.get(str(symbol).zfill(6))
                if cached and (time.time() - float(cached.get("ts", 0.0))) <= 7200:
                    inherited_fields: List[str] = []
                    if stop_loss is None and cached.get("stop_loss") and float(cached["stop_loss"]) < price:
                        stop_loss = float(cached["stop_loss"])
                        inherited_fields.append("止损")
                    if take_profit is None and cached.get("take_profit") and float(cached["take_profit"]) > price:
                        take_profit = float(cached["take_profit"])
                        inherited_fields.append("止盈")
                    if not buy_thesis and cached.get("thesis"):
                        buy_thesis = str(cached["thesis"])
                        inherited_fields.append("开仓逻辑")
                    if inherited_fields:
                        inherited_note = f"（已自动继承 AI 刚算好的{'/'.join(inherited_fields)}）"

                rec = self.portfolio.record_manual_buy(
                    symbol=symbol,
                    quantity=quantity,
                    price=price,
                    stop_loss=stop_loss,
                    take_profit=take_profit,
                    buy_thesis=buy_thesis,
                    source="feishu",
                )
                pos = rec["position_after"]
                t_desc = (
                    "**T+0 跨境 ETF（当日可随时卖出）**"
                    if rec["is_t0"]
                    else "**T+1 ETF（今日新买份额冻结，明日 09:05 自动解冻可卖）**"
                )
                extra = f"\n⚠️ {rec['cash_warning']}" if rec.get("cash_warning") else ""
                thesis_line = f"\n- 开仓逻辑：{pos['buy_thesis']}" if pos.get("buy_thesis") else ""
                body = (
                    f"🚀🐾 **收到买入！本喵已把它列入 2 分钟 VIP 重点盯盘名单喵~**{inherited_note}\n"
                    f"- 标的：**{rec['name']}** (`{rec['symbol']}`)\n"
                    f"- 成交：`{rec['quantity']}` 份 × `{rec['price']:.3f}` 元（免五佣金 `{rec['commission']:.2f}` 元）\n"
                    f"- 制度：{t_desc}\n"
                    f"- 持仓合计：`{pos['total_qty']}` 份（可卖 `{pos['available_qty']}` / 冻结 `{pos['locked_qty']}`），均价 `{pos['avg_cost']:.3f}`\n"
                    f"- 自动守护线：止损 `{pos['stop_loss']}` / 止盈 `{pos['take_profit']}`（浮盈达 `+6%` 自动开启移动保本线）{thesis_line}\n"
                    f"- 剩余小鱼干现金：`{rec['cash_after']:.2f}` 元{extra}\n"
                    "💡 *若输错价格/份数，发 `撤回` 可一键回滚喵~*"
                )
                return ("✅🐾 买入记账确认", body, "green")
            else:
                rec = self.portfolio.record_manual_sell(
                    symbol=symbol,
                    quantity=quantity,
                    price=price,
                    source="feishu",
                )
                # 实战清仓或显著盈亏即时沉淀至备忘录
                pnl_val = float(rec.get("realized_pnl", 0.0))
                if rec["remaining_qty"] == 0 or abs(pnl_val) >= 15.0:
                    tag = "盈利落袋" if pnl_val >= 0 else "止损/亏损复盘"
                    self.memory.append_trade_lesson(
                        f"{rec['name']}({rec['symbol']}) 卖出 {rec['quantity']}份 @ {rec['price']:.3f}，{tag} {pnl_val:+.2f}元"
                    )
                status = f"已漂亮清仓，移回观察池啦喵~" if rec["remaining_qty"] == 0 else f"还剩 `{rec['remaining_qty']}` 份，本喵继续盯紧！"
                body = (
                    f"💰🐾 **卖出记账完成喵！**\n"
                    f"- 标的：**{rec['name']}** (`{rec['symbol']}`)\n"
                    f"- 成交：`{rec['quantity']}` 份 × `{rec['price']:.3f}` 元（免五佣金 `{rec['commission']:.2f}` 元）\n"
                    f"- 本笔落袋盈亏：`{rec['realized_pnl']:+.2f}` 元\n"
                    f"- 状态：{status} | 当前小鱼干现金：`{rec['cash_after']:.2f}` 元\n"
                    "💡 *若输错发 `撤回` 可一键回滚喵~*"
                )
                return ("💰🐾 卖出记账确认", body, "orange")
        except Exception as exc:
            return ("❌ 记账失败", f"记账失败喵：{exc}", "red")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Project Rocket-Meow v4.1 — 独立主权操盘手 · 飞书 AI 双向记账 + 2分钟 ETF 盯盘")
    parser.add_argument("--config", type=str, default=str(BASE_DIR / "config" / "settings.yaml"))
    parser.add_argument("--scan-test", action="store_true", help="仅拉取一次实时大盘+28只ETF指标打印验收（不调LLM、不推飞书）")
    parser.add_argument("--once", action="store_true", help="立即执行一次完整分析（含增量新闻+AI+飞书推送）")
    parser.add_argument("--premarket", action="store_true", help="立即生成并推送一次【火箭喵喵·盘前隔夜情报早报】")
    parser.add_argument("--review", action="store_true", help="立即生成并推送一次【盘后收盘总结与 7 日胜率统计】")
    parser.add_argument("--memo", action="store_true", help="打印当前模型长期备忘录 (memo/model_memory.md)")
    parser.add_argument("--portfolio", action="store_true", help="查看当前账本持仓与实时浮盈亏")
    parser.add_argument("--settlement", action="store_true", help="手动执行一次 T+1 日切解冻 + 刷新历史K线")
    parser.add_argument("--buy", nargs=3, metavar=("SYMBOL", "QTY", "PRICE"), help="终端补记买入：--buy 589160 200 1.015")
    parser.add_argument("--sell", nargs=3, metavar=("SYMBOL", "QTY", "PRICE"), help="终端补记卖出：--sell 513310 100 3.75")
    parser.add_argument("--set-cash", type=float, default=None, help="终端校准可用现金：--set-cash 1000")
    parser.add_argument("--setup", action="store_true", help="启动交互式配置向导，重新填写飞书与模型供应商信息")
    parser.add_argument("--interactive-start", action="store_true", help="启动脚本模式：首次运行或输入 r 时引导填写基础信息")
    return parser.parse_args()


def main() -> None:
    load_dotenv(BASE_DIR / ".env")
    args = parse_args()

    from setup_wizard import run_setup_wizard

    if args.setup:
        run_setup_wizard(BASE_DIR, force=True)
        return

    is_offline_cli = any(
        [
            args.set_cash is not None,
            bool(args.buy),
            bool(args.sell),
            bool(args.settlement),
            bool(args.portfolio),
            bool(args.scan_test),
            bool(args.memo),
        ]
    )
    if args.interactive_start:
        run_setup_wizard(BASE_DIR, force=False, interactive_prompt_if_exists=True)
    elif (not is_offline_cli) and sys.stdin.isatty():
        run_setup_wizard(BASE_DIR, force=False, interactive_prompt_if_exists=False)

    config = load_config(Path(args.config))
    setup_logging(config)
    logger = logging.getLogger("main")

    app = RocketMeowAssistant(config)

    if args.set_cash is not None:
        res = app.portfolio.set_cash(args.set_cash)
        print(f"[OK] 可用现金已校准为 {res['cash_available']:.2f} RMB")
        return

    if args.buy:
        sym = app.portfolio.resolve_symbol(args.buy[0]) or args.buy[0]
        res = app._execute_feishu_trade(True, sym, int(args.buy[1]), float(args.buy[2]))
        print(res[1] if isinstance(res, tuple) else res)
        return

    if args.sell:
        sym = app.portfolio.resolve_symbol(args.sell[0]) or args.sell[0]
        res = app._execute_feishu_trade(False, sym, int(args.sell[1]), float(args.sell[2]))
        print(res[1] if isinstance(res, tuple) else res)
        return

    if args.settlement:
        app.run_daily_prepare(force=True)
        return

    if args.portfolio:
        snap = app.fetcher.fetch_realtime_snapshot(fetch_premium=False)
        print(app.portfolio.format_feishu_portfolio_reply(snap.get("quotes")))
        return

    if args.scan_test:
        snap = app.fetcher.fetch_realtime_snapshot(fetch_premium=True)
        print("=== A 股实时大盘走向 ===")
        print(snap["indices_markdown"])
        print("\n=== 量化大盘状态机 & 自选 ETF 动量质量排位 (v5.1) ===")
        print(snap.get("quant_board_markdown", "-"))
        print(f"\n=== 自选 ETF 实时快照（成功 {len(snap['quotes'])}/{len(app.fetcher.etf_pool)} 只，按动量排位排序）===")
        ordered_syms = sorted(
            snap["quotes"].keys(),
            key=lambda s: (snap["quotes"][s].get("mom_rank") or 999),
        )
        rows = [
            {
                "symbol": sym,
                "quote": snap["quotes"][sym],
                "holding_label": "已持仓" if sym in app.portfolio.state.get("positions", {}) else "未持仓",
                "reasons": [],
            }
            for sym in ordered_syms
        ]
        print(app.fetcher.format_candidate_table(rows))
        print("\n=== 缺失源检查 ===")
        print(snap["missing_sources_summary"])
        return

    if args.premarket:
        app.run_premarket_briefing(force=True)
        return

    if args.review:
        app.run_eod_review(force=True)
        return

    if args.memo:
        print(app.memory.read_memory(max_chars=4000))
        return

    if args.once:
        app.run_monitor_cycle(is_digest=True, digest_label="🚀🐾 火箭喵喵·手动实时战报", force=True)
        return

    # 守护进程模式：先加单实例进程锁防止误双击多开导致双倍消息轰炸
    instance_lock = _acquire_single_instance_lock(BASE_DIR / "data" / "rocket_meow.lock")
    if instance_lock is None:
        logger.warning("检测到另一个 Rocket-Meow 实例已在运行中，已自动退出避免重复推送与记账冲突！")
        print("⚠️ 火箭喵喵已经在后台运行中，无需重复启动！")
        return

    print("============================================================")
    print("  🚀🐾 Project Rocket-Meow v5.1 (量化核心+低买高卖+多模型容灾)")
    print("  - 09:05 日切解冻 T+1 + 并发刷新自选 ETF(80日) & 3大指数(300日RSRS) + ETF份额")
    print("  - 09:10 盘前总结（RSRS大盘状态 + 隔夜外盘公允估值 + 200条电报 + AI潜伏线）")
    print("  - 09:30-15:00 每 2 分钟盯盘（OLS×R²动量 · 低买高卖防追高 · 两级宽止损 · 吊灯锁利）")
    print("  - 10:30 / 14:00 每日 2 次盘中完整报告")
    print("  - 15:05 盘后收盘总结 + 7 日胜率 + 模型记忆自动演进")
    print("  - 飞书双向异步长连接（支持 批量复命 / AI自然语言记账 / 撤回 / 动态自选池）")
    print("============================================================")

    # 后台启动飞书双向 WebSocket 长连接 + 前台运行 2 分钟定时盯盘调度器
    ws_started = app.feishu.start_ws_listener(app.handle_feishu_message)

    tz = str(config.get("system", {}).get("timezone", "Asia/Shanghai"))
    sched_cfg = config.get("system", {}).get("schedule", {})
    settlement_time = str(sched_cfg.get("daily_settlement_time", "09:05"))
    premarket_time = str(sched_cfg.get("premarket_briefing_time", "09:10"))
    eod_review_time = str(sched_cfg.get("eod_review_time", "15:05"))
    interval_min = max(1, int(sched_cfg.get("monitor_interval_minutes", 2)))
    digest_times: List[str] = [str(t) for t in sched_cfg.get("digest_times", ["10:30", "14:00"])]

    # coalesce=True + max_instances=1 + 紧凑 misfire_grace_time：确保电脑休眠/离线几天后唤醒绝不补发历史积压任务
    scheduler = BlockingScheduler(
        timezone=tz,
        job_defaults={"coalesce": True, "max_instances": 1},
    )

    # 1. 交易日 09:05 日切解冻 T+1 + K线缓存刷新
    s_hour, s_min = (int(x) for x in settlement_time.split(":"))
    scheduler.add_job(
        app.run_daily_prepare,
        CronTrigger(day_of_week="mon-fri", hour=s_hour, minute=s_min, timezone=tz),
        id="daily_prepare",
        name="盘前T+1解冻与K线缓存",
        misfire_grace_time=120,
    )

    # 1.5 交易日 09:10 盘前隔夜情报早报
    p_hour, p_min = (int(x) for x in premarket_time.split(":"))
    scheduler.add_job(
        app.run_premarket_briefing,
        CronTrigger(day_of_week="mon-fri", hour=p_hour, minute=p_min, timezone=tz),
        id="premarket_briefing",
        name="火箭喵喵盘前隔夜情报早报",
        misfire_grace_time=120,
    )

    # 2. 盘中每 2 分钟高频盯盘（09:30-11:30 & 13:00-15:00）
    scheduler.add_job(
        app.run_monitor_cycle,
        CronTrigger(day_of_week="mon-fri", hour="9", minute=f"30-59/{interval_min}", timezone=tz),
        kwargs={"is_digest": False},
        id="monitor_am_early",
        misfire_grace_time=30,
    )
    scheduler.add_job(
        app.run_monitor_cycle,
        CronTrigger(day_of_week="mon-fri", hour="10", minute=f"*/{interval_min}", timezone=tz),
        kwargs={"is_digest": False},
        id="monitor_am_mid",
        misfire_grace_time=30,
    )
    scheduler.add_job(
        app.run_monitor_cycle,
        CronTrigger(day_of_week="mon-fri", hour="11", minute=f"0-30/{interval_min}", timezone=tz),
        kwargs={"is_digest": False},
        id="monitor_am_late",
        misfire_grace_time=30,
    )
    scheduler.add_job(
        app.run_monitor_cycle,
        CronTrigger(day_of_week="mon-fri", hour="13-14", minute=f"*/{interval_min}", timezone=tz),
        kwargs={"is_digest": False},
        id="monitor_pm",
        misfire_grace_time=30,
    )

    # 3. 每日 2 次盘中固定报告（10:30 与 14:00，2 分钟巡检在该分钟自动让路）
    digest_names = {
        "10:30": "☀️🐾 火箭喵喵·10:30 盘中总结",
        "14:00": "🌆🐾 火箭喵喵·14:00 盘中总结",
    }
    for slot in digest_times:
        h, m = (int(x) for x in slot.split(":"))
        label = digest_names.get(slot, f"🚀🐾 火箭喵喵·定时战报 ({slot})")
        scheduler.add_job(
            app.run_monitor_cycle,
            CronTrigger(day_of_week="mon-fri", hour=h, minute=m, timezone=tz),
            kwargs={"is_digest": True, "digest_label": label},
            id=f"digest_{h:02d}{m:02d}",
            misfire_grace_time=120,
        )

    # 4. 交易日 15:05 收盘复盘与 7 日推荐信号胜率统计
    r_hour, r_min = (int(x) for x in eod_review_time.split(":"))
    scheduler.add_job(
        app.run_eod_review,
        CronTrigger(day_of_week="mon-fri", hour=r_hour, minute=r_min, timezone=tz),
        id="eod_review",
        name="火箭喵喵收盘复盘与胜率统计",
        misfire_grace_time=120,
    )

    logger.info(
        "Project Rocket-Meow v4.1 已启动 | 自选=%d只ETF | 盘前早报=%s | 盘中每%d分钟盯盘 | 军令有效期=%d分钟 | 定时战报=%s | 收盘复盘=%s | 飞书双向长连接=%s",
        len(app.fetcher.etf_pool),
        premarket_time,
        interval_min,
        app._pending_order_ttl_min,
        ", ".join(digest_times),
        eod_review_time,
        "已开启" if ws_started else "未开启(请配FEISHU_APP_ID/SECRET)",
    )

    try:
        scheduler.start()
    except (KeyboardInterrupt, SystemExit):
        logger.info("收到退出信号，Rocket-Meow 已安全停止。")


if __name__ == "__main__":
    main()
