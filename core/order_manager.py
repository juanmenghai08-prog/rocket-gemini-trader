"""Module 2.8: 线程安全的待执行军令与当日作战计划管理器 + 统一委托价计算。

核心职责：
1. 提供 `compute_recommended_limit_price()` 单一事实来源，保证飞书军令卡片展示的建议委托价
   与 `pending_orders.json` 复命入账参考价 100% 一致（修复低价 ETF 盘口对手价与 ±0.001 价差 Bug）；
2. 以 `threading.RLock()` + 线程唯一 `.tmp` 原子替换管理 `pending_orders.json` 与 `intraday_plan.json`；
3. 统一识别 `AUTO_TRAP` 与历史 `WAIT_LIMIT` 裁决，正确写入盘中作战计划并缓存止损/止盈供买入继承。
"""

from __future__ import annotations

import json
import os
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


def compute_recommended_limit_price(
    ref_price: float,
    is_buy: bool,
    quote: Optional[Dict[str, Any]] = None,
    slip_tick: float = 0.001,
) -> Tuple[float, str]:
    """统一计算建议委托价与说明标签（卡片展示与复命入账共用同一函数）。

    - 低价 ETF（< 1.000 元）：优先锚定五档盘口对手价（买取 ask1 / 卖取 bid1），避免微让 0.001 白送 0.15%~0.2% 滑点；
    - 常规 ETF（>= 1.000 元）：微让 `slip_tick`（默认 0.001 元）便于即时成交。
    """
    rp = float(ref_price or 0.0)
    if rp <= 0:
        return 0.0, ""
    q = quote or {}
    if rp < 1.0:
        opp_raw = q.get("ask1") if is_buy else q.get("bid1")
        try:
            opp_p = float(opp_raw) if opp_raw is not None else 0.0
        except (TypeError, ValueError):
            opp_p = 0.0
        limit_p = round(opp_p if opp_p > 0 else rp, 3)
        return limit_p, "盘口对手价"
    limit_p = round(rp + slip_tick, 3) if is_buy else round(max(0.001, rp - slip_tick), 3)
    return limit_p, "微让1跳"


class PendingOrderManager:
    """线程安全的待执行军令、当日作战计划及近期 AI 止损止盈缓存管理器。"""

    def __init__(self, config: Dict[str, Any], base_dir: Path) -> None:
        self.config = config
        self.base_dir = base_dir
        self._lock = threading.RLock()

        paths_cfg = config.get("system", {}).get("paths", {})
        self.slip_tick: float = float(config.get("risk_control", {}).get("price_slippage_tick", 0.001))
        self.ttl_min: int = max(1, int(config.get("monitor", {}).get("pending_order_ttl_minutes", 10)))
        self.ttl_sec: int = self.ttl_min * 60

        self.pending_orders_path: Path = base_dir / paths_cfg.get("pending_orders_file", "data/pending_orders.json")
        self.intraday_plan_path: Path = base_dir / paths_cfg.get("intraday_plan_file", "data/intraday_plan.json")
        self.pending_orders_path.parent.mkdir(parents=True, exist_ok=True)
        self.intraday_plan_path.parent.mkdir(parents=True, exist_ok=True)

        self._recent_ai_recs: Dict[str, Dict[str, Any]] = {}

    @staticmethod
    def _atomic_write_json(path: Path, data: Any) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f"{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
        tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, path)

    # ------------------------------------------------------------------
    # 待执行军令（10 分钟有效期，支持并发安全读写与批量复命）
    # ------------------------------------------------------------------
    def save_orders(self, recs: List[Dict[str, Any]], quotes: Dict[str, Dict[str, Any]]) -> List[Dict[str, Any]]:
        new_orders: List[Dict[str, Any]] = []
        now_ts = time.time()
        new_syms: set[str] = set()
        for r in recs or []:
            act = str(r.get("action", "")).upper()
            if act not in {"BUY", "ADD", "SELL", "REDUCE"}:
                continue
            sym = str(r.get("symbol", "")).zfill(6)
            is_buy = act in {"BUY", "ADD"}
            q_live = quotes.get(sym, {})
            ref_p = float(q_live.get("price") or r.get("ref_price") or 0.0)
            limit_p, slip_label = compute_recommended_limit_price(
                ref_p, is_buy=is_buy, quote=q_live, slip_tick=self.slip_tick
            )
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
                    "is_dip_add": bool(r.get("is_dip_add", False)),
                    "position_tier": r.get("position_tier", ""),
                    "quantity": qty,
                    "ref_price": limit_p,
                    "market_price": round(ref_p, 3),
                    "slip_label": slip_label,
                    "stop_loss": r.get("stop_loss"),
                    "take_profit": r.get("take_profit"),
                    "thesis": (r.get("deliberation_summary") or r.get("decision_reason") or "")[:95],
                }
            )
        if not new_orders:
            return []
        with self._lock:
            existing_active = [
                o for o in self.load_active() if str(o.get("symbol", "")).zfill(6) not in new_syms
            ]
            merged = new_orders + existing_active
            self.write_orders(merged)
        return new_orders

    def load_split(self) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        """返回 (有效期内军令, 刚超时 1 小时内已作废军令)。"""
        with self._lock:
            if not self.pending_orders_path.exists():
                return [], []
            try:
                data = json.loads(self.pending_orders_path.read_text(encoding="utf-8"))
                if not isinstance(data, list):
                    return [], []
                now_ts = time.time()
                active: List[Dict[str, Any]] = []
                recently_expired: List[Dict[str, Any]] = []
                for o in data:
                    if not isinstance(o, dict):
                        continue
                    age = now_ts - float(o.get("ts", 0.0))
                    if age <= self.ttl_sec:
                        active.append(o)
                    elif age <= 3600:
                        recently_expired.append(o)
                return active, recently_expired
            except Exception:
                return [], []

    def load_active(self) -> List[Dict[str, Any]]:
        active, _ = self.load_split()
        return active

    def write_orders(self, orders: List[Dict[str, Any]]) -> None:
        with self._lock:
            try:
                self._atomic_write_json(self.pending_orders_path, orders)
            except OSError:
                pass

    def remove_matching(self, symbol: str, is_buy: bool) -> None:
        sym_z = str(symbol).zfill(6)
        with self._lock:
            active = self.load_active()
            remaining = [
                o
                for o in active
                if not (str(o.get("symbol", "")).zfill(6) == sym_z and bool(o.get("is_buy")) == is_buy)
            ]
            if len(remaining) != len(active):
                self.write_orders(remaining)

    def format_context(self) -> str:
        active, expired = self.load_split()
        now_ts = time.time()
        lines: List[str] = []
        for idx, o in enumerate(active, start=1):
            rem = max(0, int(self.ttl_sec - (now_ts - float(o.get("ts", 0.0)))))
            if o.get("is_buy"):
                side = "低吸补仓" if o.get("is_dip_add") else "买入/加仓"
            else:
                side = "卖出/减仓"
            lines.append(
                f"- #{idx} [有效, 剩余{rem // 60}分{rem % 60:02d}秒] {side} {o.get('name', o['symbol'])}({o['symbol']}) "
                f"{o.get('quantity', 0)}份 委托参考价 {float(o.get('ref_price', 0)):.3f}"
            )
        for o in expired[:4]:
            side = "买入/加仓" if o.get("is_buy") else "卖出/减仓"
            lines.append(
                f"- [已超时作废 >{self.ttl_min}分钟, 禁止用已执行复命] {side} "
                f"{o.get('name', o['symbol'])}({o['symbol']}) {o.get('quantity', 0)}份 参考价 {float(o.get('ref_price', 0)):.3f}"
            )
        return "\n".join(lines)

    # ------------------------------------------------------------------
    # 当日作战计划持久化（连接 09:10 早报 -> 盘中巡检 -> CRO 潜伏线 -> 自由问答）
    # ------------------------------------------------------------------
    def load_plan(self) -> Dict[str, Any]:
        today = datetime.now().strftime("%Y-%m-%d")
        with self._lock:
            if self.intraday_plan_path.exists():
                try:
                    data = json.loads(self.intraday_plan_path.read_text(encoding="utf-8"))
                    if isinstance(data, dict) and data.get("date") == today:
                        return data
                except Exception:
                    pass
            return {"date": today, "premarket": "", "watch_notes": []}

    def save_plan(self, obj: Dict[str, Any]) -> None:
        with self._lock:
            try:
                self._atomic_write_json(self.intraday_plan_path, obj)
            except OSError:
                pass

    def update_from_premarket(self, briefing: Dict[str, Any]) -> None:
        with self._lock:
            obj = self.load_plan()
            parts: List[str] = [f"盘前定调: {briefing.get('overnight_overview', '-')}"]
            for o in (briefing.get("watch_opportunities") or [])[:4]:
                parts.append(f"关注 {o['name']}({o['symbol']}): {o.get('open_plan', '-')}")
            for w in (briefing.get("risk_warnings") or [])[:2]:
                parts.append(f"避雷 {w['name']}({w['symbol']}): {w.get('risk_reason', '-')}")
            obj["premarket"] = " | ".join(parts)[:600]
            self.save_plan(obj)

    def update_from_recs(self, recs: List[Dict[str, Any]]) -> None:
        """更新当日作战计划并缓存 2 小时内 AI 止损/止盈/逻辑（修复旧 WAIT_LIMIT 死代码，兼容 AUTO_TRAP）。"""
        now_ts = time.time()
        now_hm = datetime.now().strftime("%H:%M")
        with self._lock:
            obj = self.load_plan()
            notes: List[str] = list(obj.get("watch_notes") or [])
            for r in recs or []:
                sym = str(r.get("symbol", "")).zfill(6)
                act = str(r.get("action", "")).upper()
                delib_v = str(r.get("deliberation_verdict", "")).upper()
                is_trap = delib_v in {"AUTO_TRAP", "WAIT_LIMIT"}
                if act in {"BUY", "ADD"} or is_trap:
                    self._recent_ai_recs[sym] = {
                        "ts": now_ts,
                        "stop_loss": r.get("stop_loss"),
                        "take_profit": r.get("take_profit"),
                        "thesis": (r.get("watch_trigger") or r.get("deliberation_summary") or r.get("decision_reason") or "")[:90],
                    }
                if is_trap:
                    notes.append(f"[{now_hm}] {r['name']}({sym}) 自动潜伏等好价 {r.get('wait_limit_price')}")
                elif r.get("watch_trigger") and act in {"WATCH", "HOLD"}:
                    notes.append(f"[{now_hm}] {r['name']}({sym}): {r['watch_trigger'][:65]}")
            obj["watch_notes"] = notes[-8:]
            self.save_plan(obj)

    def get_recent_ai_rec(self, symbol: str, max_age_sec: int = 7200) -> Optional[Dict[str, Any]]:
        sym_z = str(symbol).zfill(6)
        with self._lock:
            cached = self._recent_ai_recs.get(sym_z)
            if cached and (time.time() - float(cached.get("ts", 0.0))) <= max_age_sec:
                return dict(cached)
            return None

    def format_plan(self, alerts: Optional[List[Dict[str, Any]]] = None) -> str:
        obj = self.load_plan()
        lines: List[str] = []
        if obj.get("premarket"):
            lines.append(f"- 09:10早报预案: {obj['premarket']}")
        if obj.get("watch_notes"):
            lines.append("- 盘中潜伏与关键观察位:")
            for n in obj["watch_notes"][-5:]:
                lines.append(f"  - {n}")
        if alerts:
            a_str = "；".join(
                f"{a['name']}({a['symbol']}) {a['op']}{float(a['target_price']):.3f}" for a in alerts[:6]
            )
            lines.append(f"- 当前生效潜伏/盯盘线: {a_str}")
        return "\n".join(lines) if lines else "- 今日暂无盘前/盘中作战计划记录"
