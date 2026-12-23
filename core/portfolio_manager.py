"""Module 2: 线程安全实盘持仓账本（飞书双向同步驱动）与双轨审计日志 (v3.0)。

核心职责：
1. 精准记录用户通过飞书汇报的每一笔实盘买入/卖出，清楚区分【已持仓】与【未持仓观察池】；
2. 严格区分 T+0（7 只跨境 ETF 当日买入立即可卖）与 T+1（21 只 A 股/沪深港 ETF 当日买入进入 locked_qty，
   次日 09:15 或跨日启动自动解冻）；
3. 按券商免五费率（默认万分之 1、最低 0.10 元、免印花税，可自定义）自动扣费并计算真实浮盈亏与已实现盈亏；
4. 维护双轨追加式日志（agent_journal.jsonl & human_journal.jsonl），持续喂给 DeepSeek 作为复盘记忆。
"""

from __future__ import annotations

import json
import logging
import os
import threading
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from core.market_fetcher import count_trading_days_between

logger = logging.getLogger(__name__)


class PortfolioManager:
    """线程安全的实盘持仓同步账本与双轨日志管理器。"""

    def __init__(self, config: Dict[str, Any], base_dir: Path) -> None:
        self.config = config
        self.base_dir = base_dir
        self._lock = threading.RLock()

        paths_cfg = config.get("system", {}).get("paths", {})
        risk_cfg = config.get("risk_control", {})
        journal_cfg = config.get("journal", {})

        self.portfolio_path: Path = base_dir / paths_cfg.get("portfolio_file", "data/portfolio.json")
        self.undo_path: Path = self.portfolio_path.with_name("portfolio_undo.json")
        self.agent_journal_path: Path = base_dir / paths_cfg.get(
            "agent_journal_file", "logs/agent_journal.jsonl"
        )
        self.human_journal_path: Path = base_dir / paths_cfg.get(
            "human_journal_file", "logs/human_journal.jsonl"
        )
        self.recent_memory_limit: int = int(journal_cfg.get("recent_memory_limit", 8))

        self.initial_capital: float = float(risk_cfg.get("initial_capital", 1000.00))
        self.commission_rate: float = float(risk_cfg.get("commission_rate", 0.0001))
        self.min_commission: float = float(risk_cfg.get("min_commission", 0.10))
        self.max_daily_trades: int = int(risk_cfg.get("max_daily_trades", 5))
        self.weekly_trade_target: int = int(risk_cfg.get("weekly_trade_target", 5))
        self.dip_add_min_dd: float = float(risk_cfg.get("dip_add_min_drawdown_pct", -3.5))
        mon_cfg = config.get("monitor", {})
        self.trailing_breakeven_pct: float = float(mon_cfg.get("trailing_breakeven_activate_pct", 5.0))
        self.trailing_activate_pct: float = float(mon_cfg.get("trailing_stop_activate_pct", 8.0))
        self.trailing_pullback_pct: float = float(mon_cfg.get("trailing_stop_pullback_pct", 3.0))
        self.trailing_atr_mult: float = float(mon_cfg.get("trailing_atr_multiplier", 1.6))

        self.etf_pool: List[Dict[str, Any]] = config.get("etf_pool", [])
        self.etf_meta: Dict[str, Dict[str, Any]] = {
            str(item["symbol"]).zfill(6): item for item in self.etf_pool
        }

        self.portfolio_path.parent.mkdir(parents=True, exist_ok=True)
        self.agent_journal_path.parent.mkdir(parents=True, exist_ok=True)
        self.human_journal_path.parent.mkdir(parents=True, exist_ok=True)
        self.agent_journal_path.touch(exist_ok=True)
        self.human_journal_path.touch(exist_ok=True)

        self.state: Dict[str, Any] = self._load_or_init()
        self.ensure_daily_settlement()

    def _default_state(self) -> Dict[str, Any]:
        today = datetime.now().strftime("%Y-%m-%d")
        return {
            "initial_capital": round(self.initial_capital, 2),
            "cash_available": round(self.initial_capital, 2),
            "realized_pnl": 0.0,
            "last_settlement_date": today,
            "last_updated": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "positions": {},
        }

    def _load_or_init(self) -> Dict[str, Any]:
        if not self.portfolio_path.exists():
            state = self._default_state()
            self._save_state(state)
            logger.info("初始化持仓账本: %s", self.portfolio_path)
            return state
        try:
            with self.portfolio_path.open("r", encoding="utf-8") as f:
                data = json.load(f)
            if not isinstance(data, dict) or "cash_available" not in data:
                raise ValueError("portfolio.json 结构无效")
            data.setdefault("initial_capital", self.initial_capital)
            data.setdefault("realized_pnl", 0.0)
            data.setdefault("last_settlement_date", str(data.get("last_updated", ""))[:10])
            data.setdefault("positions", {})
            # 自动同步最新的 T+0 / T+1 属性，防止配置更新后旧账本规则过期
            for sym, pos in data["positions"].items():
                meta = self.etf_meta.get(str(sym).zfill(6))
                if meta:
                    pos["is_t0"] = bool(meta.get("is_t0", False))
                    pos["name"] = meta.get("name", pos.get("name", sym))
            return data
        except Exception as exc:
            logger.error("读取账本失败 (%s)，备份并重建默认账本", exc)
            backup_path = self.portfolio_path.with_suffix(".json.bak")
            try:
                self.portfolio_path.replace(backup_path)
            except OSError:
                pass
            state = self._default_state()
            self._save_state(state)
            return state

    def _save_state(self, state: Optional[Dict[str, Any]] = None) -> None:
        target = state if state is not None else self.state
        target["last_updated"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        tmp_path = self.portfolio_path.with_name(
            f"{self.portfolio_path.name}.{os.getpid()}.{threading.get_ident()}.tmp"
        )
        with tmp_path.open("w", encoding="utf-8") as f:
            json.dump(target, f, ensure_ascii=False, indent=2)
        os.replace(tmp_path, self.portfolio_path)

    def _push_undo_snapshot(self, desc: str) -> None:
        """在修改账本前保存最近 5 次快照，支持飞书发「撤回」一键回滚误记操作。"""
        try:
            stack: List[Dict[str, Any]] = []
            if self.undo_path.exists():
                with self.undo_path.open("r", encoding="utf-8") as f:
                    raw = json.load(f)
                    if isinstance(raw, list):
                        stack = raw
            stack.append(
                {
                    "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    "desc": desc,
                    "state": json.loads(json.dumps(self.state)),
                }
            )
            stack = stack[-5:]
            tmp = self.undo_path.with_name(
                f"{self.undo_path.name}.{os.getpid()}.{threading.get_ident()}.tmp"
            )
            with tmp.open("w", encoding="utf-8") as f:
                json.dump(stack, f, ensure_ascii=False, indent=2)
            os.replace(tmp, self.undo_path)
        except Exception as exc:
            logger.debug("保存账本撤回快照失败: %s", exc)

    def undo_last_action(self) -> Dict[str, Any]:
        """一键撤回最近一笔账本变更（买入/卖出/改止损止盈/校准现金）。"""
        with self._lock:
            if not self.undo_path.exists():
                raise ValueError("当前没有可撤回的记账操作")
            with self.undo_path.open("r", encoding="utf-8") as f:
                stack = json.load(f)
            if not isinstance(stack, list) or not stack:
                raise ValueError("当前没有可撤回的记账操作")
            last = stack.pop()
            prev_state = last.get("state")
            if not isinstance(prev_state, dict) or "cash_available" not in prev_state:
                raise ValueError("撤回快照无效，无法回滚")
            self.state = prev_state
            self._save_state(self.state)
            tmp = self.undo_path.with_name(
                f"{self.undo_path.name}.{os.getpid()}.{threading.get_ident()}.tmp"
            )
            with tmp.open("w", encoding="utf-8") as f:
                json.dump(stack, f, ensure_ascii=False, indent=2)
            os.replace(tmp, self.undo_path)
            info = {
                "event": "UNDO_ACTION",
                "reverted_desc": str(last.get("desc", "上一笔操作")),
                "reverted_time": str(last.get("time", "")),
                "cash_after": float(self.state.get("cash_available", 0.0)),
                "positions_count": len(self.state.get("positions", {})),
            }
            self.record_human_journal(info)
            return info

    def get_state_snapshot(self) -> Dict[str, Any]:
        with self._lock:
            return json.loads(json.dumps(self.state))

    def estimate_commission(self, amount: float) -> float:
        """ETF 佣金估算（默认万分之 1、最低 0.10 RMB，免印花税）。"""
        if amount <= 0:
            return 0.0
        return round(max(amount * self.commission_rate, self.min_commission), 2)

    def resolve_symbol(self, query: str, preferred_symbols: Optional[List[str]] = None) -> Optional[str]:
        """根据 6 位代码或中文名称关键字解析自选池内的 ETF 代码（消歧优先级：指定偏好/待执行军令 > 当前已持仓 > 名称最短）。"""
        q = str(query or "").strip()
        if not q:
            return None
        digits = "".join(ch for ch in q if ch.isdigit())
        if len(digits) == 6 and digits in self.etf_meta:
            return digits

        q_lower = q.lower().replace("etf", "").strip()
        if not q_lower:
            return None

        pref_set = {str(s).zfill(6) for s in (preferred_symbols or []) if s}
        with self._lock:
            held_set = {
                str(sym).zfill(6)
                for sym, pos in self.state.get("positions", {}).items()
                if int(pos.get("total_qty", 0)) > 0
            }

        # 1. 精确名称匹配优先，模糊子串按「偏好/军令 > 当前持仓 > 名称最短」消歧
        matches: List[Tuple[int, int, int, str]] = []
        for sym, meta in self.etf_meta.items():
            name = str(meta.get("name", "")).lower()
            name_clean = name.replace("etf", "")
            if q_lower == name_clean or q_lower == name:
                return sym
            if q_lower in name or name_clean in q_lower:
                matches.append((0 if sym in pref_set else 1, 0 if sym in held_set else 1, len(name_clean), sym))
        if matches:
            matches.sort(key=lambda x: (x[0], x[1], x[2]))
            return matches[0][3]
        return None

    # ------------------------------------------------------------------
    # T+1 每日日切解冻（支持定时 + 跨日自动补触发）
    # ------------------------------------------------------------------
    def daily_settlement(self) -> Dict[str, int]:
        with self._lock:
            unlocked: Dict[str, int] = {}
            positions = self.state.get("positions", {})
            for sym, pos in positions.items():
                locked = int(pos.get("locked_qty", 0))
                if locked > 0:
                    pos["available_qty"] = int(pos.get("available_qty", 0)) + locked
                    pos["locked_qty"] = 0
                    pos["total_qty"] = pos["available_qty"]
                    unlocked[sym] = locked
            self.state["last_settlement_date"] = datetime.now().strftime("%Y-%m-%d")
            self._save_state()
            if unlocked:
                logger.info("T+1 日切解冻完成: %s", unlocked)
            return unlocked

    def ensure_daily_settlement(self) -> Dict[str, int]:
        today = datetime.now().strftime("%Y-%m-%d")
        with self._lock:
            last_date = str(self.state.get("last_settlement_date", ""))
            if last_date and last_date < today:
                return self.daily_settlement()
        return {}

    # ------------------------------------------------------------------
    # 飞书/人工实盘同步操作：买入、卖出、改止损止盈、校准现金
    # ------------------------------------------------------------------
    def record_manual_buy(
        self,
        symbol: str,
        quantity: int,
        price: float,
        stop_loss: Optional[float] = None,
        take_profit: Optional[float] = None,
        invalidation_rule: str = "",
        buy_thesis: str = "",
        source: str = "feishu",
    ) -> Dict[str, Any]:
        with self._lock:
            self.ensure_daily_settlement()
            sym = str(symbol).zfill(6)
            if sym not in self.etf_meta:
                raise ValueError(f"代码 {sym} 不在你的 28 只自选 ETF 池中")
            if quantity <= 0 or quantity % 100 != 0:
                raise ValueError(f"买入份数必须为 100 的正整数倍（当前收到 {quantity}）")
            if price <= 0:
                raise ValueError(f"买入价格必须大于 0（当前收到 {price}）")

            meta = self.etf_meta[sym]
            name = str(meta.get("name", sym))
            is_t0 = bool(meta.get("is_t0", False))
            self._push_undo_snapshot(f"买入 {name}({sym}) {quantity}份 @ {price:.3f}")

            amount = round(price * quantity, 2)
            fee = self.estimate_commission(amount)
            total_cost = round(amount + fee, 2)
            cash = float(self.state.get("cash_available", 0.0))
            cash_warning = ""
            if total_cost > cash + 1e-6:
                cash_warning = (
                    f"注意：账本原可用现金 {cash:.2f} 元不足以覆盖 {total_cost:.2f} 元，"
                    "已记录持仓并将可用现金归零，建议发“现金 实际金额”校准。"
                )
                self.state["cash_available"] = 0.0
            else:
                self.state["cash_available"] = round(cash - total_cost, 2)

            # 若用户未手填止损/参考目标，给一套宽幅抗洗盘守护线（-8% 止损 / +14% 参考目标，配合阶梯保本与吊灯止损）
            default_sl = round(price * 0.92, 3)
            default_tp = round(price * 1.14, 3)
            eff_sl = round(float(stop_loss), 3) if (stop_loss and float(stop_loss) > 0) else None
            eff_tp = round(float(take_profit), 3) if (take_profit and float(take_profit) > 0) else None

            positions = self.state.setdefault("positions", {})
            existing = positions.get(sym)
            if existing:
                old_qty = int(existing["total_qty"])
                old_cost = float(existing["avg_cost"])
                # 与风控补仓区间对齐：回撤达到 dip_add_min_drawdown_pct（默认 -3.5%）才计入低吸补仓次数
                if price <= old_cost * (1.0 + self.dip_add_min_dd / 100.0):
                    existing["dip_add_count"] = int(existing.get("dip_add_count", 0)) + 1
                new_qty = old_qty + quantity
                new_avg = ((old_qty * old_cost) + total_cost) / new_qty
                existing["total_qty"] = new_qty
                existing["avg_cost"] = round(new_avg, 4)
                existing["is_t0"] = is_t0
                if eff_sl is not None:
                    existing["stop_loss"] = eff_sl
                elif not existing.get("stop_loss"):
                    existing["stop_loss"] = default_sl
                if eff_tp is not None:
                    existing["take_profit"] = eff_tp
                elif not existing.get("take_profit"):
                    existing["take_profit"] = default_tp
                if invalidation_rule:
                    existing["invalidation_rule"] = invalidation_rule
                if buy_thesis:
                    existing["buy_thesis"] = buy_thesis.strip()[:100]
                existing["peak_price"] = round(max(float(existing.get("peak_price") or price), price), 3)
                existing.setdefault("first_buy_date", datetime.now().strftime("%Y-%m-%d"))
                if is_t0:
                    existing["available_qty"] = int(existing.get("available_qty", 0)) + quantity
                else:
                    existing["locked_qty"] = int(existing.get("locked_qty", 0)) + quantity
                existing["last_buy_time"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            else:
                positions[sym] = {
                    "name": name,
                    "total_qty": quantity,
                    "available_qty": quantity if is_t0 else 0,
                    "locked_qty": 0 if is_t0 else quantity,
                    "avg_cost": round(total_cost / quantity, 4),
                    "peak_price": round(price, 3),
                    "trailing_stop": None,
                    "is_t0": is_t0,
                    "stop_loss": eff_sl if eff_sl is not None else default_sl,
                    "take_profit": eff_tp if eff_tp is not None else default_tp,
                    "buy_thesis": buy_thesis.strip()[:100] if buy_thesis else "",
                    "invalidation_rule": invalidation_rule or "宽幅抗洗盘守护线(-8%默认止损/+14%参考目标，浮盈+5%保本/+8%吊灯锁利)",
                    "dip_add_count": 0,
                    "first_buy_date": datetime.now().strftime("%Y-%m-%d"),
                    "last_buy_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                }

            self._save_state()
            pos_after = dict(positions[sym])
            record = {
                "event": "MANUAL_BUY",
                "source": source,
                "symbol": sym,
                "name": name,
                "price": round(price, 3),
                "quantity": quantity,
                "amount": amount,
                "commission": fee,
                "is_t0": is_t0,
                "cash_after": self.state["cash_available"],
                "position_after": pos_after,
                "cash_warning": cash_warning,
            }
            self.record_human_journal(record)
            return record

    def record_manual_sell(
        self,
        symbol: str,
        quantity: int,
        price: float,
        source: str = "feishu",
    ) -> Dict[str, Any]:
        with self._lock:
            self.ensure_daily_settlement()
            sym = str(symbol).zfill(6)
            positions = self.state.get("positions", {})
            existing = positions.get(sym)
            if not existing:
                raise ValueError(f"账本中当前未持有 {sym}，无法记录卖出（若此前漏记买入，请先补记买入）")
            if quantity <= 0 or quantity % 100 != 0:
                raise ValueError(f"卖出份数必须为 100 的正整数倍（当前收到 {quantity}）")
            if price <= 0:
                raise ValueError(f"卖出价格必须大于 0（当前收到 {price}）")

            avail = int(existing.get("available_qty", 0))
            locked = int(existing.get("locked_qty", 0))
            is_t0 = bool(existing.get("is_t0", False))
            if quantity > avail:
                if not is_t0 and locked > 0:
                    raise ValueError(
                        f"{existing.get('name', sym)}({sym}) 为 T+1 标的，当前可卖仅 {avail} 份，"
                        f"今日新买 {locked} 份处于冻结状态次日才可卖。"
                    )
                raise ValueError(f"可卖份额不足：欲卖 {quantity} 份，账本当前可卖 {avail} 份")

            amount = round(price * quantity, 2)
            fee = self.estimate_commission(amount)
            net_proceeds = round(amount - fee, 2)
            avg_cost = float(existing.get("avg_cost", price))
            realized = round((price - avg_cost) * quantity - fee, 2)
            self._push_undo_snapshot(f"卖出 {existing.get('name', sym)}({sym}) {quantity}份 @ {price:.3f}")

            self.state["cash_available"] = round(float(self.state.get("cash_available", 0.0)) + net_proceeds, 2)
            self.state["realized_pnl"] = round(float(self.state.get("realized_pnl", 0.0)) + realized, 2)
            existing["available_qty"] = avail - quantity
            existing["total_qty"] = int(existing.get("total_qty", 0)) - quantity
            name = str(existing.get("name", sym))
            if existing["total_qty"] <= 0:
                positions.pop(sym, None)
                remaining_qty = 0
            else:
                remaining_qty = int(existing["total_qty"])

            self._save_state()
            record = {
                "event": "MANUAL_SELL",
                "source": source,
                "symbol": sym,
                "name": name,
                "price": round(price, 3),
                "quantity": quantity,
                "amount": amount,
                "commission": fee,
                "realized_pnl": realized,
                "remaining_qty": remaining_qty,
                "cash_after": self.state["cash_available"],
            }
            self.record_human_journal(record)
            return record

    def update_sl_tp(
        self,
        symbol: str,
        stop_loss: Optional[float] = None,
        take_profit: Optional[float] = None,
        invalidation_rule: Optional[str] = None,
    ) -> Dict[str, Any]:
        with self._lock:
            sym = str(symbol).zfill(6)
            pos = self.state.get("positions", {}).get(sym)
            if not pos:
                raise ValueError(f"当前未持有 {sym}，无法设置止损止盈")
            self._push_undo_snapshot(f"改止损止盈 {pos.get('name', sym)}({sym})")
            if stop_loss is not None and stop_loss > 0:
                pos["stop_loss"] = round(float(stop_loss), 3)
            if take_profit is not None and take_profit > 0:
                pos["take_profit"] = round(float(take_profit), 3)
            if invalidation_rule is not None:
                pos["invalidation_rule"] = invalidation_rule
            self._save_state()
            info = {
                "event": "UPDATE_SL_TP",
                "symbol": sym,
                "name": pos.get("name", sym),
                "stop_loss": pos.get("stop_loss"),
                "take_profit": pos.get("take_profit"),
            }
            self.record_human_journal(info)
            return info

    def set_cash(self, amount: float, update_initial: bool = False) -> Dict[str, Any]:
        with self._lock:
            if amount < 0:
                raise ValueError("现金金额不能为负")
            self._push_undo_snapshot(f"校准现金 -> {amount:.2f}元")
            self.state["cash_available"] = round(float(amount), 2)
            if update_initial:
                self.state["initial_capital"] = round(float(amount), 2)
            self._save_state()
            info = {
                "event": "SYNC_CASH",
                "cash_available": self.state["cash_available"],
                "initial_capital": self.state["initial_capital"],
            }
            self.record_human_journal(info)
            return info

    def sync_portfolio_snapshot(
        self,
        positions_input: List[Dict[str, Any]],
        cash_available: Optional[float] = None,
        quotes: Optional[Dict[str, Dict[str, Any]]] = None,
        replace_all: bool = True,
        source: str = "feishu",
    ) -> Dict[str, Any]:
        """整账本/多持仓一键校准落盘（支持自然语言同步全量持仓与可用资金，自动保存撤回快照）。"""
        quotes = quotes or {}
        with self._lock:
            self.ensure_daily_settlement()
            self._push_undo_snapshot(f"全账本同步({len(positions_input)}只持仓)")

            old_positions = dict(self.state.get("positions", {}))
            new_positions: Dict[str, Dict[str, Any]] = {} if replace_all else dict(old_positions)
            synced_items: List[Dict[str, Any]] = []
            skipped_items: List[str] = []
            now_date = datetime.now().strftime("%Y-%m-%d")
            now_ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

            for raw_item in positions_input or []:
                if not isinstance(raw_item, dict):
                    continue
                raw_sym = str(raw_item.get("symbol", "") or "").strip()
                sym = self.resolve_symbol(raw_sym)
                if not sym:
                    skipped_items.append(raw_sym or "未知标的")
                    continue
                try:
                    qty = int(float(raw_item.get("quantity") or 0))
                except (TypeError, ValueError):
                    qty = 0
                if qty <= 0:
                    new_positions.pop(sym, None)
                    continue

                meta = self.etf_meta[sym]
                name = str(meta.get("name", sym))
                is_t0 = bool(meta.get("is_t0", False))
                prev = old_positions.get(sym) or {}

                avg_cost = 0.0
                cost_source = "指定成本"
                if raw_item.get("avg_cost") and float(raw_item["avg_cost"]) > 0:
                    avg_cost = float(raw_item["avg_cost"])
                elif raw_item.get("market_value") and float(raw_item["market_value"]) > 0:
                    avg_cost = float(raw_item["market_value"]) / qty
                    cost_source = "按市值折算"
                elif quotes.get(sym, {}).get("price"):
                    avg_cost = float(quotes[sym]["price"])
                    cost_source = "按现价折算"
                elif prev.get("avg_cost"):
                    avg_cost = float(prev["avg_cost"])
                    cost_source = "沿用原成本"
                if avg_cost <= 0:
                    skipped_items.append(f"{name}({sym})缺少价格")
                    continue

                bought_today = bool(raw_item.get("bought_today", False))
                if is_t0:
                    avail_qty, locked_qty = qty, 0
                elif raw_item.get("available_qty") is not None or raw_item.get("locked_qty") is not None:
                    avail_qty = max(0, int(raw_item.get("available_qty") or 0))
                    locked_qty = max(0, int(raw_item.get("locked_qty") or max(0, qty - avail_qty)))
                    if avail_qty + locked_qty != qty:
                        avail_qty = max(0, qty - locked_qty)
                elif bought_today:
                    avail_qty, locked_qty = 0, qty
                else:
                    avail_qty, locked_qty = qty, 0

                sl_in = raw_item.get("stop_loss")
                tp_in = raw_item.get("take_profit")
                eff_sl = round(float(sl_in), 3) if (sl_in and float(sl_in) > 0) else (prev.get("stop_loss") or round(avg_cost * 0.92, 3))
                eff_tp = round(float(tp_in), 3) if (tp_in and float(tp_in) > 0) else (prev.get("take_profit") or round(avg_cost * 1.14, 3))
                thesis = str(raw_item.get("buy_thesis") or prev.get("buy_thesis") or "").strip()[:100]

                new_positions[sym] = {
                    "name": name,
                    "total_qty": qty,
                    "available_qty": avail_qty,
                    "locked_qty": locked_qty,
                    "avg_cost": round(avg_cost, 4),
                    "peak_price": round(max(float(prev.get("peak_price") or avg_cost), avg_cost), 3),
                    "trailing_stop": prev.get("trailing_stop"),
                    "is_t0": is_t0,
                    "stop_loss": eff_sl,
                    "take_profit": eff_tp,
                    "buy_thesis": thesis,
                    "invalidation_rule": prev.get("invalidation_rule") or "宽幅抗洗盘守护线(-8%默认止损/+14%参考目标，浮盈+5%保本/+8%吊灯锁利)",
                    "dip_add_count": int(prev.get("dip_add_count", 0)),
                    "first_buy_date": prev.get("first_buy_date") or now_date,
                    "last_buy_time": now_ts,
                }
                synced_items.append(
                    {
                        "symbol": sym,
                        "name": name,
                        "quantity": qty,
                        "avg_cost": round(avg_cost, 4),
                        "cost_source": cost_source,
                        "is_t0": is_t0,
                        "stop_loss": eff_sl,
                        "take_profit": eff_tp,
                    }
                )

            if cash_available is not None and float(cash_available) >= 0:
                self.state["cash_available"] = round(float(cash_available), 2)
            self.state["positions"] = new_positions
            self._save_state()

            info = {
                "event": "SYNC_PORTFOLIO",
                "source": source,
                "replace_all": replace_all,
                "cash_available": self.state["cash_available"],
                "positions_count": len(new_positions),
                "synced_items": synced_items,
                "skipped_items": skipped_items,
            }
            self.record_human_journal(info)
            return info

    # ------------------------------------------------------------------
    # 移动止盈 / 保本回撤保护：自动刷新持仓期间最高价并上移保护线
    # ------------------------------------------------------------------
    def update_position_peaks(self, quotes: Optional[Dict[str, Dict[str, Any]]] = None) -> List[str]:
        """每 2 分钟巡检调用：修复首日假高点 Bug，采用阶梯保本(+5%) + ATR 吊灯移动止损(+8%)。"""
        quotes = quotes or {}
        events: List[str] = []
        changed = False
        today_str = datetime.now().strftime("%Y-%m-%d")
        with self._lock:
            for sym, pos in self.state.get("positions", {}).items():
                if int(pos.get("total_qty", 0)) <= 0:
                    continue
                q = quotes.get(sym)
                if not q or not q.get("price"):
                    continue
                live_p = float(q["price"])
                # 修复首日假高点 Bug：买入当日严禁使用含买入前行情的全天 high，仅用实时成交价刷新峰值
                buy_day = str(pos.get("last_buy_time") or pos.get("first_buy_date") or "")[:10]
                if buy_day == today_str:
                    live_high = live_p
                else:
                    live_high = max(live_p, float(q.get("high") or live_p))
                avg_cost = float(pos.get("avg_cost", 0.0))
                if avg_cost <= 0:
                    continue
                old_peak = float(pos.get("peak_price") or avg_cost)
                if live_high > old_peak + 1e-5:
                    pos["peak_price"] = round(live_high, 3)
                    changed = True

                peak = float(pos.get("peak_price") or avg_cost)
                peak_gain_pct = (peak - avg_cost) / avg_cost * 100.0
                if peak_gain_pct >= self.trailing_breakeven_pct:
                    breakeven_floor = avg_cost * 1.005
                    if peak_gain_pct >= self.trailing_activate_pct:
                        atr_pct = q.get("atr14_pct")
                        if atr_pct is not None and float(atr_pct) > 0:
                            pb_frac = min(0.075, max(0.025, float(atr_pct) / 100.0 * self.trailing_atr_mult))
                        else:
                            pb_frac = self.trailing_pullback_pct / 100.0
                        chandelier_line = peak * (1.0 - pb_frac)
                        new_trailing = round(max(avg_cost * 1.03, chandelier_line), 3)
                        stage_tag = "ATR吊灯锁利"
                    else:
                        new_trailing = round(breakeven_floor, 3)
                        stage_tag = "阶梯保本"
                    old_trailing = float(pos.get("trailing_stop") or 0.0)
                    if new_trailing > old_trailing + 1e-4:
                        pos["trailing_stop"] = new_trailing
                        changed = True
                        events.append(
                            f"{pos.get('name', sym)}({sym}) 最高浮盈 {peak_gain_pct:+.1f}%，{stage_tag}线上移至 {new_trailing:.3f}"
                        )
            if changed:
                self._save_state()
        return events

    # ------------------------------------------------------------------
    # 估值、止盈止损检查与摘要格式化
    # ------------------------------------------------------------------
    def check_position_triggers(self, quotes: Optional[Dict[str, Dict[str, Any]]] = None) -> List[str]:
        quotes = quotes or {}
        triggers: List[str] = []
        with self._lock:
            for sym, pos in self.state.get("positions", {}).items():
                if int(pos.get("total_qty", 0)) <= 0:
                    continue
                live_price = quotes.get(sym, {}).get("price")
                if live_price is None:
                    continue
                lp = float(live_price)
                sl = pos.get("stop_loss")
                tp = pos.get("take_profit")
                ts = pos.get("trailing_stop")
                name = pos.get("name", sym)
                is_t0 = bool(pos.get("is_t0", False))
                avail = int(pos.get("available_qty", 0))
                locked = int(pos.get("locked_qty", 0))
                t_note = "T+0可立即卖" if is_t0 else (f"T+1可卖{avail}份" if avail > 0 else f"T+1今日冻结{locked}份不可卖")
                if sl and lp <= float(sl):
                    triggers.append(f"⚠️ [触及止损线] {name}({sym}) 现价 {lp:.3f} <= 止损 {float(sl):.3f} ({t_note})")
                elif ts and lp <= float(ts):
                    triggers.append(f"🛡️ [触及移动保本/吊灯线] {name}({sym}) 现价 {lp:.3f} <= 保护线 {float(ts):.3f} ({t_note})")
                elif tp and lp >= float(tp):
                    triggers.append(f"🎯 [达到参考目标位] {name}({sym}) 现价 {lp:.3f} >= 目标 {float(tp):.3f} (可继续移动止盈追踪, {t_note})")
        return triggers

    def get_valuation(
        self,
        quotes: Optional[Dict[str, Dict[str, Any]]] = None,
        trade_dates: Optional[set[str]] = None,
    ) -> Dict[str, Any]:
        quotes = quotes or {}
        with self._lock:
            cash = float(self.state.get("cash_available", 0.0))
            initial = float(self.state.get("initial_capital", self.initial_capital))
            realized_pnl = float(self.state.get("realized_pnl", 0.0))
            market_value = 0.0
            position_details: List[Dict[str, Any]] = []

            for sym, pos in self.state.get("positions", {}).items():
                total_qty = int(pos.get("total_qty", 0))
                if total_qty <= 0:
                    continue
                avg_cost = float(pos.get("avg_cost", 0.0))
                q = quotes.get(sym, {})
                live_price = float(q.get("price") or avg_cost)
                pos_val = total_qty * live_price
                pnl = (live_price - avg_cost) * total_qty
                pnl_pct = ((live_price - avg_cost) / avg_cost * 100.0) if avg_cost > 0 else 0.0
                market_value += pos_val
                buy_ts_str = str(pos.get("first_buy_date") or pos.get("last_buy_time") or "")[:10]
                holding_days = count_trading_days_between(buy_ts_str, trade_dates=trade_dates)
                position_details.append(
                    {
                        "symbol": sym,
                        "name": pos.get("name", sym),
                        "total_qty": total_qty,
                        "available_qty": int(pos.get("available_qty", 0)),
                        "locked_qty": int(pos.get("locked_qty", 0)),
                        "avg_cost": round(avg_cost, 3),
                        "live_price": round(live_price, 3),
                        "pct_chg": float(q.get("pct_chg", 0.0)),
                        "market_value": round(pos_val, 2),
                        "pnl": round(pnl, 2),
                        "pnl_pct": round(pnl_pct, 2),
                        "holding_days": holding_days,
                        "is_t0": bool(pos.get("is_t0", False)),
                        "stop_loss": pos.get("stop_loss"),
                        "take_profit": pos.get("take_profit"),
                        "trailing_stop": pos.get("trailing_stop"),
                        "peak_price": pos.get("peak_price"),
                        "buy_thesis": pos.get("buy_thesis", ""),
                        "invalidation_rule": pos.get("invalidation_rule", ""),
                    }
                )

            total_assets = round(cash + market_value, 2)
            total_pnl = round(total_assets - initial, 2)
            total_pnl_pct = round((total_pnl / initial * 100.0), 2) if initial > 0 else 0.0

            return {
                "initial_capital": round(initial, 2),
                "cash_available": round(cash, 2),
                "market_value": round(market_value, 2),
                "total_assets": total_assets,
                "total_pnl": total_pnl,
                "total_pnl_pct": total_pnl_pct,
                "realized_pnl": round(realized_pnl, 2),
                "positions": position_details,
                "held_symbols": [p["symbol"] for p in position_details],
                "watch_only_count": max(0, len(self.etf_pool) - len(position_details)),
                "triggers": self.check_position_triggers(quotes),
            }

    def format_portfolio_summary(self, quotes: Optional[Dict[str, Dict[str, Any]]] = None) -> str:
        val = self.get_valuation(quotes)
        lines = [
            (
                f"- 总资产: {val['total_assets']:.2f} RMB | 可用现金: {val['cash_available']:.2f} RMB | "
                f"持仓市值: {val['market_value']:.2f} RMB | 累计盈亏: {val['total_pnl']:+.2f} ({val['total_pnl_pct']:+.2f}%) | "
                f"已实现盈亏: {val['realized_pnl']:+.2f}"
            ),
            f"- 监控格局: 已持仓 {len(val['positions'])} 只（高优先级盯盘），未持仓观察池 {val['watch_only_count']} 只",
        ]
        if not val["positions"]:
            lines.append("- 当前已持仓: 空仓（所有 28 只自选 ETF 均处于未持仓观察池）")
        else:
            lines.append("|代码|名称|制度|持有天数|总份|可卖|冻结|成本|现价|浮盈%|止损位|移动保本|止盈位|")
            lines.append("|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
            for p in val["positions"]:
                rule = "T+0" if p["is_t0"] else "T+1"
                sl_s = f"{float(p['stop_loss']):.3f}" if p.get("stop_loss") else "-"
                ts_s = f"{float(p['trailing_stop']):.3f}" if p.get("trailing_stop") else "-"
                tp_s = f"{float(p['take_profit']):.3f}" if p.get("take_profit") else "-"
                lines.append(
                    f"|{p['symbol']}|{p['name']}|{rule}|{p.get('holding_days', 0)}天|{p['total_qty']}|{p['available_qty']}|"
                    f"{p['locked_qty']}|{p['avg_cost']:.3f}|{p['live_price']:.3f}|"
                    f"{p['pnl_pct']:+.2f}|{sl_s}|{ts_s}|{tp_s}|"
                )
            for p in val["positions"]:
                if p.get("buy_thesis"):
                    lines.append(f"- {p['name']}({p['symbol']}) 开仓逻辑: {p['buy_thesis']}")
        if val["triggers"]:
            lines.append("- **持仓预警触发**:")
            for t in val["triggers"]:
                lines.append(f"  - {t}")
        return "\n".join(lines)

    def format_feishu_portfolio_reply(self, quotes: Optional[Dict[str, Dict[str, Any]]] = None) -> str:
        val = self.get_valuation(quotes)
        lines = [
            f"💰 **总资产**: `{val['total_assets']:.2f}` 元 | **可用现金**: `{val['cash_available']:.2f}` 元",
            f"📈 **累计盈亏**: `{val['total_pnl']:+.2f}` 元 (`{val['total_pnl_pct']:+.2f}%`) | **已实现**: `{val['realized_pnl']:+.2f}` 元",
            f"👀 **自选监控**: 已持仓 `{len(val['positions'])}` 只 / 未持仓观察 `{val['watch_only_count']}` 只",
            "---",
        ]
        if not val["positions"]:
            lines.append("当前为 **空仓** 状态。\n你下单后发一句：`买了 589160 200 1.015`，我就会立刻记住并每 2 分钟重点盯盘！")
        else:
            lines.append("**📦 当前已持仓明细（每 2 分钟重点盯盘中）**：")
            for p in val["positions"]:
                rule = "T+0当日可卖" if p["is_t0"] else (
                    f"T+1可卖{p['available_qty']}份" if p["available_qty"] > 0 else f"T+1今日冻结{p['locked_qty']}份"
                )
                sl_s = f"{float(p['stop_loss']):.3f}" if p.get("stop_loss") else "-"
                ts_s = f" | 移动保本 `{float(p['trailing_stop']):.3f}`" if p.get("trailing_stop") else ""
                tp_s = f"{float(p['take_profit']):.3f}" if p.get("take_profit") else "-"
                thesis_s = f"\n  开仓逻辑：{p['buy_thesis']}" if p.get("buy_thesis") else ""
                lines.append(
                    f"- **{p['name']}** (`{p['symbol']}`) [{rule} · 已持{p.get('holding_days', 0)}天]\n"
                    f"  持仓 `{p['total_qty']}` 份 | 成本 `{p['avg_cost']:.3f}` → 现价 `{p['live_price']:.3f}` | "
                    f"浮盈 `{p['pnl']:+.2f}` (`{p['pnl_pct']:+.2f}%`)\n"
                    f"  守护线：止损 `{sl_s}`{ts_s} / 止盈 `{tp_s}`{thesis_s}"
                )
        if val["triggers"]:
            lines.append("\n**🚨 当前预警**：\n" + "\n".join(val["triggers"]))
        return "\n".join(lines)

    # ------------------------------------------------------------------
    # 双轨追加式交易日志
    # ------------------------------------------------------------------
    def _append_jsonl(self, path: Path, track: str, entry: Dict[str, Any]) -> None:
        record = {
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "track": track,
            **entry,
        }
        try:
            with path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
        except OSError as exc:
            logger.error("写入 %s 轨日志失败: %s", track, exc)

    def record_agent_journal(self, entry: Dict[str, Any]) -> None:
        with self._lock:
            self._append_jsonl(self.agent_journal_path, "agent", entry)

    def record_human_journal(self, entry: Dict[str, Any]) -> None:
        with self._lock:
            self._append_jsonl(self.human_journal_path, "human", entry)

    @staticmethod
    def _read_tail_jsonl(path: Path, limit: int) -> List[Dict[str, Any]]:
        if not path.exists() or limit <= 0:
            return []
        records: List[Dict[str, Any]] = []
        try:
            with path.open("r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        records.append(json.loads(line))
                    except json.JSONDecodeError:
                        continue
        except OSError:
            return []
        return records[-limit:]

    def get_today_trade_quota_stats(self) -> Dict[str, Any]:
        """统计本周（周一至今）与今日的实盘交易节奏（软参考约每周 5 次，不设硬性锁死）。"""
        from datetime import timedelta

        now_dt = datetime.now()
        today = now_dt.strftime("%Y-%m-%d")
        week_start = (now_dt - timedelta(days=now_dt.weekday())).strftime("%Y-%m-%d")
        executed_today = 0
        executed_week = 0
        suggested_today = 0
        suggested_week = 0
        with self._lock:
            for r in self._read_tail_jsonl(self.human_journal_path, 300):
                day_str = str(r.get("timestamp", ""))[:10]
                if r.get("event") in {"MANUAL_BUY", "MANUAL_SELL"}:
                    if day_str >= week_start:
                        executed_week += 1
                    if day_str == today:
                        executed_today += 1
            for r in self._read_tail_jsonl(self.agent_journal_path, 300):
                day_str = str(r.get("timestamp", ""))[:10]
                if r.get("event") in {"ALERT_PUSH", "DIGEST_PUSH"}:
                    cnt = sum(
                        1
                        for rec in (r.get("recommendations") or [])
                        if str(rec.get("action", "")).upper() in {"BUY", "ADD", "SELL", "REDUCE"}
                    )
                    if day_str >= week_start:
                        suggested_week += cnt
                    if day_str == today:
                        suggested_today += cnt

        return {
            "executed_today": executed_today,
            "executed_this_week": executed_week,
            "suggested_today": suggested_today,
            "suggested_this_week": suggested_week,
            "weekly_target": self.weekly_trade_target,
            "week_start": week_start,
            # 保留兼容字段
            "used": executed_week,
            "max_daily_trades": self.weekly_trade_target,
            "remaining": max(0, self.weekly_trade_target - executed_week),
        }

    def evaluate_signal_review(
        self,
        quotes: Dict[str, Dict[str, Any]],
        days: int = 7,
        trade_dates: Optional[set[str]] = None,
    ) -> Dict[str, Any]:
        """收盘复盘：同日同向去重、扣除双边佣金与滑点、区分当日即时与已成熟波段信号（满1交易日才计入成熟胜率）。"""
        from datetime import timedelta

        today = datetime.now().strftime("%Y-%m-%d")
        cutoff = (datetime.now() - timedelta(days=max(1, days) - 1)).strftime("%Y-%m-%d")
        friction_pct = round(max(0.04, self.commission_rate * 200.0 + 0.10), 3)

        today_signals: List[Dict[str, Any]] = []
        mature_signals: List[Dict[str, Any]] = []
        all_evals: List[Dict[str, Any]] = []
        today_execs: List[Dict[str, Any]] = []
        recent_realized: List[float] = []
        seen_day_sym_side: set[Tuple[str, str, str]] = set()

        with self._lock:
            agent_rows = self._read_tail_jsonl(self.agent_journal_path, 500)
            human_rows = self._read_tail_jsonl(self.human_journal_path, 200)

        for r in human_rows:
            ts_h = str(r.get("timestamp", ""))
            day_h = ts_h[:10]
            if r.get("event") in {"MANUAL_BUY", "MANUAL_SELL"}:
                if ts_h.startswith(today):
                    today_execs.append(r)
                if day_h >= cutoff and r.get("event") == "MANUAL_SELL" and "realized_pnl" in r:
                    try:
                        recent_realized.append(float(r["realized_pnl"]))
                    except (TypeError, ValueError):
                        pass

        for r in agent_rows:
            ts = str(r.get("timestamp", ""))
            day_str = ts[:10]
            if day_str < cutoff:
                continue
            if r.get("event") not in {"ALERT_PUSH", "DIGEST_PUSH"}:
                continue
            for rec in r.get("recommendations") or []:
                act = str(rec.get("action", "")).upper()
                if act not in {"BUY", "ADD", "SELL", "REDUCE"}:
                    continue
                sym = str(rec.get("symbol", "")).zfill(6)
                side = "BUY" if act in {"BUY", "ADD"} else "SELL"
                dedup_key = (day_str, sym, side)
                if dedup_key in seen_day_sym_side:
                    continue
                seen_day_sym_side.add(dedup_key)

                ref_p = float(rec.get("price", 0.0) or 0.0)
                cur_p = float(quotes.get(sym, {}).get("price", 0.0) or 0.0)
                if ref_p <= 0 or cur_p <= 0:
                    continue
                age_td = count_trading_days_between(day_str, trade_dates=trade_dates)
                if side == "SELL" and age_td > 3:
                    continue
                raw_ret = (cur_p - ref_p) / ref_p * 100.0
                effective_ret = (raw_ret if side == "BUY" else -raw_ret) - friction_pct
                is_mature = age_td >= 1
                item = {
                    "time": ts[5:16],
                    "day": day_str,
                    "symbol": sym,
                    "name": self.etf_meta.get(sym, {}).get("name", sym),
                    "action": act,
                    "ref_price": round(ref_p, 3),
                    "close_price": round(cur_p, 3),
                    "effective_ret_pct": round(effective_ret, 2),
                    "friction_pct": friction_pct,
                    "age_trading_days": age_td,
                    "mature": is_mature,
                    "win": effective_ret > 0,
                }
                all_evals.append(item)
                if is_mature:
                    mature_signals.append(item)
                if day_str == today:
                    today_signals.append(item)

        def _agg(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
            if not rows:
                return {"count": 0, "wins": 0, "win_rate_pct": 0.0, "avg_ret_pct": 0.0}
            wins = sum(1 for x in rows if x["win"])
            avg_r = sum(x["effective_ret_pct"] for x in rows) / len(rows)
            return {
                "count": len(rows),
                "wins": wins,
                "win_rate_pct": round(wins / len(rows) * 100.0, 1),
                "avg_ret_pct": round(avg_r, 2),
            }

        realized_wins = sum(1 for x in recent_realized if x > 0)
        realized_summary = {
            "count": len(recent_realized),
            "wins": realized_wins,
            "total_pnl": round(sum(recent_realized), 2),
            "win_rate_pct": round(realized_wins / len(recent_realized) * 100.0, 1) if recent_realized else 0.0,
        }

        return {
            "date": today,
            "days": days,
            "friction_pct": friction_pct,
            "today_signals": today_signals,
            "mature_signals": mature_signals,
            "today_stats": _agg(today_signals),
            "rolling_stats": _agg(mature_signals),
            "all_rolling_stats": _agg(all_evals),
            "realized_summary": realized_summary,
            "today_executions": today_execs,
        }

    def format_recent_journal(self, limit: Optional[int] = None) -> str:
        n = limit if limit is not None else self.recent_memory_limit
        with self._lock:
            agent_rows = self._read_tail_jsonl(self.agent_journal_path, n)
            human_rows = self._read_tail_jsonl(self.human_journal_path, n)
        merged = sorted(agent_rows + human_rows, key=lambda r: str(r.get("timestamp", "")))[-n:]
        if not merged:
            return "- 暂无历史操作记录"

        lines: List[str] = []
        for r in merged:
            ts = str(r.get("timestamp", ""))[5:16]
            track = str(r.get("track", "agent")).upper()
            event = str(r.get("event", "NOTE"))
            if track == "HUMAN":
                if event in {"MANUAL_BUY", "MANUAL_SELL"}:
                    act = "实盘买入" if event == "MANUAL_BUY" else "实盘卖出"
                    lines.append(
                        f"- [{ts}][HUMAN|{act}] {r.get('name', '')}({r.get('symbol', '')}) "
                        f"{r.get('quantity', 0)}份 @ {r.get('price', 0)}"
                    )
                else:
                    note = r.get("note") or r.get("reason") or json.dumps(
                        {k: v for k, v in r.items() if k not in {"timestamp", "track", "event"}},
                        ensure_ascii=False,
                    )[:80]
                    lines.append(f"- [{ts}][HUMAN|{event}] {note}")
            else:
                mood = r.get("market_mood") or r.get("summary") or ""
                recs = r.get("recommendations") or []
                rec_str = "；".join(
                    f"{x.get('symbol')}:{x.get('action')}" for x in recs[:4]
                )
                lines.append(f"- [{ts}][AGENT|{event}] {rec_str} {mood}".strip())
        return "\n".join(lines)
