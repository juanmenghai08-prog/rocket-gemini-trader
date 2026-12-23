"""Module 1.5: 2 分钟高频盯盘异动检测引擎 (纯本地计算，零 Token 消耗，带状态持久化与同板块去重)。

职责：
1. 严格区分【已持仓 · 高优先级监控】与【未持仓 · 观察池监控】；
2. 持仓触发止盈/止损、急涨急跌、放量异动时立刻标高优先级（并显式标注 T+0 可卖 / T+1 冻结）；
3. 同板块观察池去重（优先选 is_primary 主代表进入深度分析，其余同板块折叠进板块共振行，提升卡片覆盖面）；
4. 持久化冷却时间戳与上轮价格至 data/runtime_state.json，盘中重启不丢失防刷屏状态。
"""

from __future__ import annotations

import json
import os
import threading
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional

from core.market_fetcher import count_trading_days_between


class SignalMonitor:
    """每 2 分钟执行一次的零成本盘中波段与异动筛选器（ATR 自适应 + 4类结构买点 + 自定义价格盯盘）。"""

    def __init__(self, config: Dict[str, Any], base_dir: Optional[Path] = None) -> None:
        m_cfg = config.get("monitor", {})
        r_cfg = config.get("risk_control", {})
        q_cfg = config.get("quant", {})
        paths_cfg = config.get("system", {}).get("paths", {})

        self.held_pct_alert: float = float(m_cfg.get("held_pct_alert", 3.0))
        self.held_surge_2m: float = float(m_cfg.get("held_surge_2m_pct", 1.5))
        self.held_surge_10m: float = float(m_cfg.get("held_surge_10m_pct", 1.6))
        self.held_pnl_profit: float = float(m_cfg.get("held_pnl_profit_alert", 6.0))
        self.held_pnl_loss: float = float(m_cfg.get("held_pnl_loss_alert", -3.5))
        self.held_vol_ratio: float = float(m_cfg.get("held_volume_ratio_alert", 2.0))
        self.market_crash_alert_pct: float = float(m_cfg.get("market_crash_alert_pct", -1.8))
        self.held_cooldown_sec: int = int(m_cfg.get("held_cooldown_minutes", 30)) * 60
        self.sl_tp_cooldown_sec: int = int(m_cfg.get("trigger_sl_tp_cooldown_minutes", 15)) * 60

        self.opening_calm_end: str = str(m_cfg.get("opening_calm_window_end", "09:45"))
        self.watch_pct_alert: float = float(m_cfg.get("watch_pct_alert", 3.5))
        self.watch_secondary_pct_alert: float = float(m_cfg.get("watch_secondary_pct_alert", 4.5))
        self.watch_surge_2m: float = float(m_cfg.get("watch_surge_2m_pct", 1.6))
        self.watch_surge_10m: float = float(m_cfg.get("watch_surge_10m_pct", 1.8))
        self.watch_alpha_alert: float = float(m_cfg.get("watch_alpha_alert_pct", 2.0))
        self.watch_secondary_alpha_alert: float = float(m_cfg.get("watch_secondary_alpha_alert_pct", 2.6))
        self.watch_vol_ratio: float = float(m_cfg.get("watch_volume_ratio_alert", 2.0))
        self.watch_rsi_oversold: float = float(m_cfg.get("watch_rsi_oversold", 34.0))
        self.watch_secondary_rsi_oversold: float = float(m_cfg.get("watch_secondary_rsi_oversold", 30.0))
        self.watch_rsi6_oversold: float = float(m_cfg.get("watch_rsi6_oversold", 25.0))
        self.watch_pos20d_low_zone: float = float(m_cfg.get("watch_pos20d_low_zone", 24.0))
        self.watch_high_sell_pos20d: float = float(m_cfg.get("watch_high_sell_pos20d", 88.0))
        self.watch_rsi_overbought: float = float(m_cfg.get("watch_rsi_overbought", 78.0))
        self.watch_cooldown_sec: int = int(m_cfg.get("watch_cooldown_minutes", 45)) * 60
        self.max_candidates: int = int(m_cfg.get("max_candidates_per_push", 5))
        self.max_ai_traps: int = int(m_cfg.get("max_ai_traps", 6))
        self.cross_border_max_prem: float = float(r_cfg.get("cross_border_max_premium_pct", 3.0))

        # v5.1 低买高卖：防追高乖离 + 计划内结构补仓参数
        self.anti_chase_ma5: float = float(r_cfg.get("anti_chase_max_ma5_dev_pct", 3.0))
        self.anti_chase_ma20: float = float(r_cfg.get("anti_chase_max_ma20_dev_pct", 7.5))
        self.allow_structured_dip_add: bool = bool(r_cfg.get("allow_structured_dip_add", True))
        self.max_dip_add_count: int = int(r_cfg.get("max_dip_add_count", 1))
        self.dip_add_min_dd: float = float(r_cfg.get("dip_add_min_drawdown_pct", -3.5))
        self.dip_add_max_dd: float = float(r_cfg.get("dip_add_max_drawdown_pct", -9.0))

        # v5.0/v5.1 两级止损防插针确认 + 时间止损/换仓带宽 + 量化动量门槛
        self.hard_crash_loss_pct: float = float(m_cfg.get("hard_crash_loss_pct", -9.5))
        self.hard_crash_atr_mult: float = float(m_cfg.get("hard_crash_atr_multiplier", 2.4))
        self.stop_confirm_cycles: int = max(1, int(m_cfg.get("stop_loss_confirm_cycles", 2)))
        self.eod_stop_confirm_time: str = str(m_cfg.get("eod_stop_confirm_time", "14:40"))
        self.time_stop_days: int = int(m_cfg.get("time_stop_holding_days", 5))
        self.time_stop_flat_band: float = float(m_cfg.get("time_stop_flat_band_pct", 1.5))
        self.hysteresis_top_rank: int = int(m_cfg.get("hysteresis_top_rank", 6))
        self.hysteresis_score_gap: float = float(m_cfg.get("hysteresis_score_gap", 15.0))
        self.mom_top_n: int = int(q_cfg.get("momentum_top_n", 8))
        self.mom_min_r2: float = float(q_cfg.get("momentum_min_r2", 0.35))
        self.mom_strong_r2: float = float(q_cfg.get("momentum_strong_r2", 0.45))

        self._alert_lock = threading.RLock()
        self.state_path: Optional[Path] = (
            base_dir / paths_cfg.get("runtime_state_file", "data/runtime_state.json")
            if base_dir is not None
            else None
        )
        self.price_alerts_path: Optional[Path] = (
            base_dir / paths_cfg.get("price_alerts_file", "data/price_alerts.json")
            if base_dir is not None
            else None
        )
        self.prev_prices: Dict[str, float] = {}
        self._last_alert_ts: Dict[str, float] = {}
        self._last_sl_tp_ts: Dict[str, float] = {}
        self._stop_breach_counts: Dict[str, int] = {}
        self._stop_breach_last_ts: Dict[str, float] = {}
        self._stop_breach_last_hm: Dict[str, str] = {}
        self._state_date: str = datetime.now().strftime("%Y-%m-%d")
        self._price_alerts: List[Dict[str, Any]] = []
        self._load_runtime_state()
        self._load_price_alerts()

    # ------------------------------------------------------------------
    # 自定义价格盯盘提醒管理（盯盘 589160 <= 0.985）
    # ------------------------------------------------------------------
    def _load_price_alerts(self) -> None:
        if not self.price_alerts_path or not self.price_alerts_path.exists():
            return
        try:
            with self.price_alerts_path.open("r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, list):
                self._price_alerts = [x for x in data if isinstance(x, dict) and x.get("symbol")]
        except Exception:
            pass

    def _save_price_alerts(self) -> None:
        if not self.price_alerts_path:
            return
        try:
            self.price_alerts_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.price_alerts_path.with_name(
                f"{self.price_alerts_path.name}.{os.getpid()}.{threading.get_ident()}.tmp"
            )
            with tmp.open("w", encoding="utf-8") as f:
                json.dump(self._price_alerts, f, ensure_ascii=False, indent=2)
            os.replace(tmp, self.price_alerts_path)
        except OSError:
            pass

    def add_price_alert(
        self,
        symbol: str,
        op: str,
        target_price: float,
        name: str = "",
        note: str = "",
        source: str = "user",
        ttl_days: int = 0,
    ) -> Dict[str, Any]:
        sym = str(symbol).zfill(6)
        norm_op = "<=" if op in {"<=", "<", "跌破", "低于", "低吸"} else ">="
        expires = (datetime.now() + timedelta(days=ttl_days)).strftime("%Y-%m-%d") if ttl_days > 0 else ""
        item = {
            "symbol": sym,
            "name": name or sym,
            "op": norm_op,
            "target_price": round(float(target_price), 3),
            "note": str(note or "").strip()[:60],
            "source": source,
            "expires_date": expires,
            "created_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
        }
        with self._alert_lock:
            # 同标的同方向覆盖更新，防重复堆积
            self._price_alerts = [
                a for a in self._price_alerts if not (a.get("symbol") == sym and a.get("op") == norm_op)
            ]
            self._price_alerts.append(item)
            self._save_price_alerts()
        return item

    def sync_ai_traps(
        self,
        traps: List[Dict[str, Any]],
        etf_meta: Dict[str, Dict[str, Any]],
        quotes: Optional[Dict[str, Dict[str, Any]]] = None,
    ) -> List[Dict[str, Any]]:
        """AI 自主布控潜伏狙击线（自动校验价格合理性、绝不覆盖用户手动线、自动清理过期线并限制上限）。"""
        if not traps:
            return []
        quotes = quotes or {}
        today_str = datetime.now().strftime("%Y-%m-%d")
        planted: List[Dict[str, Any]] = []
        with self._alert_lock:
            # 清理过期的旧 AI 狙击线
            self._price_alerts = [
                a
                for a in self._price_alerts
                if not (a.get("source") == "ai" and a.get("expires_date") and str(a["expires_date"]) < today_str)
            ]
            for raw in traps:
                if not isinstance(raw, dict):
                    continue
                sym = str(raw.get("symbol", "") or "").strip().zfill(6)
                if sym not in etf_meta:
                    continue
                try:
                    tgt = round(float(raw.get("target_price") or 0.0), 3)
                except (TypeError, ValueError):
                    continue
                if tgt <= 0:
                    continue
                op_raw = str(raw.get("op", "<=")).strip()
                norm_op = "<=" if op_raw in {"<=", "<", "跌破", "低于", "低吸"} else ">="
                # 合理性检查：距离当前价超过 ±15% 视为不切实际，跳过
                live_p = float(quotes.get(sym, {}).get("price") or 0.0)
                if live_p > 0 and abs(tgt - live_p) / live_p > 0.15:
                    continue
                # 不覆盖用户手动设置的同向提醒
                if any(a.get("source", "user") == "user" and a.get("symbol") == sym and a.get("op") == norm_op for a in self._price_alerts):
                    continue
                name = str(etf_meta[sym].get("name", sym))
                note = str(raw.get("note") or "AI自主潜伏狙击").strip()[:50]
                item = {
                    "symbol": sym,
                    "name": name,
                    "op": norm_op,
                    "target_price": tgt,
                    "note": note,
                    "source": "ai",
                    "expires_date": (datetime.now() + timedelta(days=2)).strftime("%Y-%m-%d"),
                    "created_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
                }
                self._price_alerts = [
                    a for a in self._price_alerts if not (a.get("source") == "ai" and a.get("symbol") == sym and a.get("op") == norm_op)
                ]
                self._price_alerts.append(item)
                planted.append(item)

            # 限制 AI 自主狙击线总数 <= max_ai_traps（保留最新）
            user_alerts = [a for a in self._price_alerts if a.get("source", "user") != "ai"]
            ai_alerts = [a for a in self._price_alerts if a.get("source") == "ai"][-self.max_ai_traps :]
            self._price_alerts = user_alerts + ai_alerts
            if planted:
                self._save_price_alerts()
        return planted

    def format_active_traps_summary(self) -> str:
        """格式化当前正在 2 分钟监控中的 AI 自主狙击线（用于战报/早报透明展示）。"""
        today_str = datetime.now().strftime("%Y-%m-%d")
        alerts = [
            a
            for a in self.list_price_alerts()
            if not (a.get("source") == "ai" and a.get("expires_date") and str(a["expires_date"]) < today_str)
        ]
        if not alerts:
            return ""
        parts = []
        for a in alerts[:6]:
            tag = "🎯" if a.get("source") == "ai" else "⏰"
            note_s = f"({a['note']})" if a.get("note") else ""
            parts.append(f"{tag}**{a['name']}**(`{a['symbol']}`) `{a['op']}{float(a['target_price']):.3f}`{note_s}")
        return "；".join(parts)

    def remove_price_alert(self, symbol: Optional[str] = None) -> int:
        with self._alert_lock:
            before = len(self._price_alerts)
            if symbol is None:
                self._price_alerts = []
            else:
                sym = str(symbol).zfill(6)
                self._price_alerts = [a for a in self._price_alerts if a.get("symbol") != sym]
            removed = before - len(self._price_alerts)
            if removed:
                self._save_price_alerts()
            return removed

    def list_price_alerts(self) -> List[Dict[str, Any]]:
        with self._alert_lock:
            return [dict(a) for a in self._price_alerts]

    def consume_triggered_alerts(self, hit_pairs: List[tuple[str, str]]) -> None:
        if not hit_pairs:
            return
        hit_set = set(hit_pairs)
        with self._alert_lock:
            before = len(self._price_alerts)
            self._price_alerts = [
                a for a in self._price_alerts if (str(a.get("symbol")), str(a.get("op"))) not in hit_set
            ]
            if len(self._price_alerts) != before:
                self._save_price_alerts()

    def _load_runtime_state(self) -> None:
        if not self.state_path or not self.state_path.exists():
            return
        try:
            with self.state_path.open("r", encoding="utf-8") as f:
                data = json.load(f)
            if not isinstance(data, dict):
                return
            today = datetime.now().strftime("%Y-%m-%d")
            now = time.time()
            # 冷却时间戳仅保留近 4 小时内的有效记录
            self._last_alert_ts = {
                str(k): float(v) for k, v in (data.get("last_alert_ts") or {}).items() if now - float(v) < 14400
            }
            self._last_sl_tp_ts = {
                str(k): float(v) for k, v in (data.get("last_sl_tp_ts") or {}).items() if now - float(v) < 14400
            }
            if data.get("date") == today:
                self.prev_prices = {str(k): float(v) for k, v in (data.get("prev_prices") or {}).items()}
                self._stop_breach_counts = {str(k): int(v) for k, v in (data.get("stop_breach_counts") or {}).items()}
                self._stop_breach_last_ts = {str(k): float(v) for k, v in (data.get("stop_breach_last_ts") or {}).items()}
                self._stop_breach_last_hm = {str(k): str(v) for k, v in (data.get("stop_breach_last_hm") or {}).items()}
            self._state_date = today
        except Exception:
            pass

    def _save_runtime_state(self) -> None:
        if not self.state_path:
            return
        try:
            with self._alert_lock:
                self.state_path.parent.mkdir(parents=True, exist_ok=True)
                payload = {
                    "date": datetime.now().strftime("%Y-%m-%d"),
                    "prev_prices": dict(self.prev_prices),
                    "last_alert_ts": dict(self._last_alert_ts),
                    "last_sl_tp_ts": dict(self._last_sl_tp_ts),
                    "stop_breach_counts": dict(self._stop_breach_counts),
                    "stop_breach_last_ts": dict(self._stop_breach_last_ts),
                    "stop_breach_last_hm": dict(self._stop_breach_last_hm),
                }
                tmp = self.state_path.with_name(
                    f"{self.state_path.name}.{os.getpid()}.{threading.get_ident()}.tmp"
                )
                with tmp.open("w", encoding="utf-8") as f:
                    json.dump(payload, f, ensure_ascii=False, indent=2)
                os.replace(tmp, self.state_path)
        except OSError:
            pass

    def update_prev_prices(self, quotes: Dict[str, Dict[str, Any]]) -> None:
        today = datetime.now().strftime("%Y-%m-%d")
        with self._alert_lock:
            if self._state_date != today:
                self.prev_prices = {}
                self._stop_breach_counts = {}
                self._stop_breach_last_ts = {}
                self._stop_breach_last_hm = {}
                self._state_date = today
            for sym, q in quotes.items():
                if q.get("price"):
                    self.prev_prices[sym] = float(q["price"])
        self._save_runtime_state()

    def _in_cooldown(self, symbol: str, urgent: bool, is_held: bool) -> bool:
        now = time.time()
        if urgent:
            return (now - self._last_sl_tp_ts.get(symbol, 0.0)) < self.sl_tp_cooldown_sec
        limit = self.held_cooldown_sec if is_held else self.watch_cooldown_sec
        return (now - self._last_alert_ts.get(symbol, 0.0)) < limit

    def mark_pushed(self, candidates: List[Dict[str, Any]]) -> None:
        now = time.time()
        for c in candidates:
            sym = c["symbol"]
            self._last_alert_ts[sym] = now
            if c.get("urgent"):
                self._last_sl_tp_ts[sym] = now
        self._save_runtime_state()

    @staticmethod
    def _pick_diversified_watch(entries: List[Dict[str, Any]], limit: int) -> List[Dict[str, Any]]:
        """观察池同板块去重筛选：首轮每板块最多取 1 只（优先 is_primary 主代表），余量再按优先级补齐。"""
        if limit <= 0 or not entries:
            return []
        # 排序时给 is_primary 一个轻微加权（+6.0），让同板块齐涨跌时优先派出主代表
        ordered = sorted(
            entries,
            key=lambda x: x["priority"] + (6.0 if x["quote"].get("is_primary") else 0.0),
            reverse=True,
        )
        picked: List[Dict[str, Any]] = []
        used_cats: set[str] = set()
        deferred: List[Dict[str, Any]] = []

        for item in ordered:
            cat = str(item["quote"].get("category", "其他"))
            if cat not in used_cats:
                picked.append(item)
                used_cats.add(cat)
                if len(picked) >= limit:
                    return picked
            else:
                deferred.append(item)

        for item in deferred:
            if len(picked) >= limit:
                break
            picked.append(item)
        return picked

    def evaluate(
        self,
        quotes: Dict[str, Dict[str, Any]],
        portfolio_state: Dict[str, Any],
        is_digest: bool = False,
        digest_label: str = "",
        indices: Optional[List[Dict[str, Any]]] = None,
        market_regime: Optional[Dict[str, Any]] = None,
        now_hm_override: Optional[str] = None,
        trade_dates: Optional[set[str]] = None,
    ) -> Dict[str, Any]:
        """评估本轮 2 分钟快照（v5.0：量化动量主线 + RSRS大盘状态机 + 两级防插针止损 + 时间止损）。"""
        positions: Dict[str, Dict[str, Any]] = portfolio_state.get("positions", {})
        triggered: List[Dict[str, Any]] = []
        all_scored: List[Dict[str, Any]] = []
        hit_custom_alerts: List[tuple[str, str]] = []

        # 开盘前 15 分钟冷静观察窗（09:30 <= HH:MM < opening_calm_end）：屏蔽未持仓噪音与非熔断级常规止损插针
        now_hm = now_hm_override or datetime.now().strftime("%H:%M")
        in_opening_calm = (not is_digest) and ("09:30" <= now_hm < self.opening_calm_end)
        in_eod_confirm = now_hm >= self.eod_stop_confirm_time
        regime_state = str((market_regime or {}).get("state", "RANGE")).upper()

        # 找出当前池中可买的最强动量领袖（用于时间止损/砍弱换强滞后带宽判定）
        best_leader_score: Optional[float] = None
        best_leader_label = ""
        for s_k, q_k in quotes.items():
            if s_k in positions and int(positions[s_k].get("total_qty", 0)) > 0:
                continue
            p_k = q_k.get("premium_pct")
            if q_k.get("is_cross_border") and (p_k is None or float(p_k) > self.cross_border_max_prem):
                continue
            rk = q_k.get("mom_rank")
            ms = q_k.get("mom_score")
            if rk is not None and rk <= self.hysteresis_top_rank and ms is not None:
                if best_leader_score is None or float(ms) > best_leader_score:
                    best_leader_score = float(ms)
                    best_leader_label = f"{q_k['name']}({s_k},#{rk})"

        # 检查大盘系统性急跌（沪深300 / 创业板指 <= market_crash_alert_pct）
        market_crash_note = ""
        for idx in indices or []:
            if idx.get("symbol") in {"000300", "399006"} and float(idx.get("pct_chg", 0.0)) <= self.market_crash_alert_pct:
                market_crash_note = f"{idx['name']}大跌{float(idx['pct_chg']):+.2f}%"
                break

        # 预处理 AI 自主狙击线 & 主人自定义价格提醒（自动过滤已过期 AI 狙击线）
        today_str = datetime.now().strftime("%Y-%m-%d")
        custom_alerts_by_sym: Dict[str, List[Dict[str, Any]]] = {}
        for a in self.list_price_alerts():
            if a.get("source") == "ai" and a.get("expires_date") and str(a["expires_date"]) < today_str:
                continue
            custom_alerts_by_sym.setdefault(str(a["symbol"]).zfill(6), []).append(a)

        for sym, q in quotes.items():
            pos = positions.get(sym)
            is_held = bool(pos and int(pos.get("total_qty", 0)) > 0)
            price = float(q["price"])
            pct = float(q["pct_chg"])
            surge = float(q["surge_2m_pct"])
            surge_10m = float(q.get("surge_10m_pct") or 0.0)
            alpha = float(q.get("alpha_vs_hs300_pct") or 0.0)
            vr = q.get("volume_ratio")
            rsi = q.get("rsi14")
            rsi6 = q.get("rsi6")
            pos_20d = q.get("pos_20d_pct")
            prem = q.get("premium_pct")
            atr = q.get("atr14_pct")
            ma5_dev = q.get("ma5_dev_pct")
            ma10_dev = q.get("ma10_dev_pct")
            ma20_dev = q.get("ma20_dev_pct")
            ma60_dev = q.get("ma60_dev_pct")
            vwap_dev = q.get("vwap_dev_pct")
            ob_ratio = q.get("order_book_ratio_pct")
            high_5d = q.get("high_5d")
            mom_rank = q.get("mom_rank")
            mom_total = int(q.get("mom_total") or 28)
            mom_score = q.get("mom_score")
            mom_r2 = q.get("mom_r2")
            flow_tag = str(q.get("share_flow_tag") or "-")
            fair_gap = q.get("fair_gap_pct")

            reasons: List[str] = []
            priority = 0.0
            urgent = False
            hard_stop_hit = False
            custom_hit = False
            ai_trap_hit = False

            # 0. 检查 AI 自主狙击线 & 主人自定义提醒
            for ca in custom_alerts_by_sym.get(sym, []):
                op = ca.get("op", "<=")
                tgt = float(ca.get("target_price", 0.0))
                matched = (op == "<=" and price <= tgt + 1e-6) or (op == ">=" and price >= tgt - 1e-6)
                if matched:
                    note_s = f"({ca['note']})" if ca.get("note") else ""
                    is_ai_src = ca.get("source") == "ai"
                    if is_ai_src:
                        reasons.append(f"🎯触达AI自主狙击线 {op}{tgt:.3f}{note_s}")
                        priority += 92.0
                        ai_trap_hit = True
                    else:
                        reasons.append(f"⏰触达主人自定义盯盘价 {op}{tgt:.3f}{note_s}")
                        priority += 105.0
                        urgent = True
                        custom_hit = True
                    hit_custom_alerts.append((sym, op))

            if is_held and pos is not None:
                avail = int(pos.get("available_qty", 0))
                locked = int(pos.get("locked_qty", 0))
                avg_cost = float(pos.get("avg_cost", price))
                pnl_pct = ((price - avg_cost) / avg_cost * 100.0) if avg_cost > 0 else 0.0
                sl = pos.get("stop_loss")
                tp = pos.get("take_profit")
                ts = pos.get("trailing_stop")
                t_hint = "T+0可卖" if q["is_t0"] else (f"T+1可卖{avail}" if avail > 0 else f"T+1今日冻结{locked}")
                holding_label = f"已持仓({t_hint})"

                eff_stop = max(float(sl or 0.0), float(ts or 0.0))
                stop_gap_pct = round(((price - eff_stop) / eff_stop) * 100.0, 2) if eff_stop > 0 else None
                is_trailing_active = bool(ts and float(ts) >= float(sl or 0.0))

                # === 两级止损防插针确认机制（按真实 ATR 放宽熔断线，避免高波科技正常起伏被扫损）===
                # 一级：极端崩盘熔断线（全时段包括开盘冷静窗立即强卖）
                crash_thr = (
                    max(-12.5, min(self.hard_crash_loss_pct, -(float(atr) * self.hard_crash_atr_mult)))
                    if (atr is not None and float(atr) > 0)
                    else self.hard_crash_loss_pct
                )
                deep_break = stop_gap_pct is not None and stop_gap_pct <= -3.0
                if pnl_pct <= crash_thr or deep_break:
                    reasons.append(f"🚨极端崩盘熔断硬止损(浮亏{pnl_pct:+.1f}%,{t_hint})")
                    priority += 110.0
                    urgent = True
                    hard_stop_hit = True
                    with self._alert_lock:
                        self._stop_breach_counts[sym] = self.stop_confirm_cycles
                        self._stop_breach_last_ts[sym] = time.time()
                        self._stop_breach_last_hm[sym] = now_hm
                elif eff_stop > 0 and price <= eff_stop:
                    stop_name = f"移动保本/吊灯线{eff_stop:.3f}" if is_trailing_active else f"止损线{eff_stop:.3f}"
                    if in_opening_calm:
                        # 早盘冷静窗屏蔽非熔断级插针扫损，仅观察不触发强卖
                        reasons.append(f"👀早盘触及{stop_name}(冷静窗防插针待09:45后确认)")
                        priority += 52.0
                    else:
                        with self._alert_lock:
                            cnt = int(self._stop_breach_counts.get(sym, 0))
                            if not is_digest:
                                now_ts_chk = time.time()
                                if now_hm_override is not None:
                                    should_inc = now_hm_override != self._stop_breach_last_hm.get(sym)
                                else:
                                    should_inc = (now_ts_chk - float(self._stop_breach_last_ts.get(sym, 0.0))) >= 90.0
                                if should_inc:
                                    cnt += 1
                                    self._stop_breach_counts[sym] = cnt
                                    self._stop_breach_last_ts[sym] = now_ts_chk
                                    self._stop_breach_last_hm[sym] = now_hm
                        if cnt >= self.stop_confirm_cycles or in_eod_confirm:
                            cfm_tag = "尾盘确认" if (in_eod_confirm and cnt < self.stop_confirm_cycles) else f"连续{cnt}周期确认"
                            icon = "🛡️" if is_trailing_active else "⚠️"
                            reasons.append(f"{icon}有效跌破{stop_name}({cfm_tag},{t_hint})")
                            priority += 100.0 if not is_trailing_active else 98.0
                            urgent = True
                            hard_stop_hit = True
                        else:
                            obs_cnt = max(cnt, 0)
                            reasons.append(f"👀首次触及{stop_name}({obs_cnt}/{self.stop_confirm_cycles}防插针观察)")
                            priority += 58.0
                else:
                    # 价格回到止损上方，清空连续跌破计数
                    with self._alert_lock:
                        self._stop_breach_counts.pop(sym, None)
                        self._stop_breach_last_ts.pop(sym, None)
                        self._stop_breach_last_hm.pop(sym, None)

                # 目标位改为参考提醒（不再标 urgent 锁死主升浪，配合吊灯移动止损让利润奔跑）
                if tp and price >= float(tp):
                    if flow_tag == "背离派发" or (rsi is not None and rsi >= self.watch_rsi_overbought):
                        reasons.append(f"🎯达到目标位{float(tp):.3f}且现超买/派发信号({t_hint})")
                        priority += 72.0
                    else:
                        reasons.append(f"🎯突破参考目标位{float(tp):.3f}(已交吊灯止损追踪,{t_hint})")
                        priority += 46.0

                # 时间止损 / 砍弱换强（按交易日计算持仓天数，避免把周末误算进滞涨天数）
                buy_day_s = str(pos.get("first_buy_date") or pos.get("last_buy_time") or "")[:10]
                hold_days = count_trading_days_between(buy_day_s, trade_dates=trade_dates)
                if (
                    hold_days >= self.time_stop_days
                    and -self.time_stop_flat_band <= pnl_pct <= self.time_stop_flat_band
                    and mom_rank is not None
                    and mom_rank > (mom_total / 2.0)
                    and mom_score is not None
                    and best_leader_score is not None
                    and (best_leader_score - float(mom_score)) >= self.hysteresis_score_gap
                ):
                    reasons.append(
                        f"⏳时间止损/滞涨换强(持{hold_days}交易日浮盈{pnl_pct:+.1f}%,动量#{mom_rank},主线{best_leader_label})"
                    )
                    priority += 54.0

                if flow_tag == "背离派发" and pnl_pct >= 2.0:
                    reasons.append("📉高位份额/主力背离派发警惕")
                    priority += 48.0

                # 大盘系统性大跌保护：触发 30 分钟冷却的持仓风控体检（不标 urgent，避免绕过静默过审与降级盲卖）
                if market_crash_note and pct <= -0.8:
                    reasons.append(f"🌧️大盘系统性风控({market_crash_note})")
                    priority += 70.0

                # 已持仓跨境 ETF 出现高溢价或外盘背离偏热套利窗口（近似代理提高阈值防误报）
                hot_gap_thr = 3.0 if q.get("fair_is_approx") else 2.2
                if q.get("is_cross_border") and prem is not None and prem >= (self.cross_border_max_prem + 1.5):
                    reasons.append(f"💰持仓高溢价止盈窗口({prem:+.2f}%)")
                    priority += 62.0
                elif q.get("is_cross_border") and fair_gap is not None and float(fair_gap) >= hot_gap_thr:
                    reasons.append(f"💰跨境盘面偏热于外盘(偏{float(fair_gap):+.1f}%)")
                    priority += 50.0

                # 高卖止盈窗口：持仓浮盈达标且处于高位高乖离/短线超买，提示高卖落袋或分批兑现
                if pnl_pct >= 5.0 and (
                    (ma5_dev is not None and float(ma5_dev) >= 3.5)
                    or (pos_20d is not None and float(pos_20d) >= self.watch_high_sell_pos20d and rsi6 is not None and float(rsi6) >= 78.0)
                ):
                    reasons.append(f"💰高位乖离偏大/高卖止盈窗口(浮盈{pnl_pct:+.1f}%,MA5偏{float(ma5_dev or 0):+.1f}%)")
                    priority += 68.0

                # 计划内结构低吸补仓观察：未破大结构止损、回撤到位且踩到支撑位（最多补 1 次）
                dip_adds = int(pos.get("dip_add_count", 0))
                in_dip_support = (
                    (pos_20d is not None and float(pos_20d) <= 28.0)
                    or (ma20_dev is not None and -2.5 <= float(ma20_dev) <= 1.5)
                    or (rsi6 is not None and float(rsi6) <= 28.0)
                )
                if (
                    self.allow_structured_dip_add
                    and (not hard_stop_hit)
                    and dip_adds < self.max_dip_add_count
                    and self.dip_add_max_dd <= pnl_pct <= self.dip_add_min_dd
                    and in_dip_support
                ):
                    reasons.append(f"🧲持仓回踩支撑(浮亏{pnl_pct:+.1f}%,可评估计划内1次低吸补仓)")
                    priority += 52.0

                # Hold-Through-Noise 抗洗盘：按 ATR 动态拉宽正常浮亏与日内波动告警线，正常起伏不催卖
                eff_pnl_loss = (
                    round(max(-9.0, min(-5.0, -(float(atr) * 1.5))), 2)
                    if (atr is not None and float(atr) > 0)
                    else self.held_pnl_loss
                )
                if pnl_pct <= eff_pnl_loss:
                    reasons.append(f"持仓较深浮亏{pnl_pct:+.1f}%")
                    priority += 60.0 + abs(pnl_pct)
                elif pnl_pct >= self.held_pnl_profit:
                    reasons.append(f"持仓浮盈{pnl_pct:+.1f}%")
                    priority += 55.0 + pnl_pct

                if abs(surge) >= self.held_surge_2m:
                    reasons.append(f"2分钟急{'拉' if surge > 0 else '跌'}{surge:+.2f}%")
                    priority += 50.0 + abs(surge) * 5
                if abs(surge_10m) >= self.held_surge_10m:
                    reasons.append(f"10分钟急{'拉' if surge_10m > 0 else '跌'}{surge_10m:+.2f}%")
                    priority += 48.0 + abs(surge_10m) * 4

                # ATR 自适应持仓日内波动阈值（高波科技正常 ±3%~4% 起伏不拉警报，避免频繁唤醒催卖）
                eff_held_pct = (
                    round(min(6.5, max(2.5, float(atr) * 1.35)), 2)
                    if (atr is not None and float(atr) > 0)
                    else self.held_pct_alert
                )
                if abs(pct) >= eff_held_pct:
                    reasons.append(f"日内{'大涨' if pct > 0 else '大跌'}{pct:+.2f}%")
                    priority += 45.0 + abs(pct) * 3
                if vr is not None and vr >= self.held_vol_ratio and abs(pct) >= 2.0:
                    reasons.append(f"放量异动(U量比{vr:.1f})")
                    priority += 40.0

                entry = {
                    "symbol": sym,
                    "quote": q,
                    "is_held": True,
                    "holding_label": holding_label,
                    "reasons": reasons,
                    "priority": priority + 20.0,
                    "urgent": urgent,
                    "hard_stop_hit": hard_stop_hit,
                    "effective_stop": round(eff_stop, 3) if eff_stop > 0 else None,
                    "stop_gap_pct": stop_gap_pct,
                    "custom_hit": custom_hit,
                    "ai_trap_hit": ai_trap_hit,
                }
                all_scored.append(entry)
                if reasons and (is_digest or custom_hit or ai_trap_hit or not self._in_cooldown(sym, urgent=urgent, is_held=True)):
                    triggered.append(entry)
            else:
                holding_label = "未持仓"
                is_prim = bool(q.get("is_primary", False))
                # 跨境未持仓若高溢价(>3%)或溢价缺失，跳过普通买点唤醒，避免白白消耗每日提醒与 Token
                cb_unbuyable = bool(
                    q.get("is_cross_border") and (prem is None or float(prem) > self.cross_border_max_prem)
                )
                # BEAR 防御态收窄未持仓扫描：仅允许 T+0 跨境 / 银行防御 / 黄金有色 / 极端超卖
                is_bear_defensive_ok = bool(
                    q.get("is_t0")
                    or q.get("category") in {"银行防御", "有色黄金", "跨境美股", "跨境能源"}
                    or (rsi is not None and rsi <= 26.0)
                )
                allow_watch_scan = (not cb_unbuyable) and (regime_state != "BEAR" or is_bear_defensive_ok)

                base_pct = self.watch_pct_alert if is_prim else self.watch_secondary_pct_alert
                eff_pct_thr = (
                    round(min(base_pct, max(1.8 if is_prim else 2.4, float(atr) * (1.45 if is_prim else 1.75))), 2)
                    if (atr is not None and float(atr) > 0)
                    else base_pct
                )
                eff_rsi_thr = self.watch_rsi_oversold if is_prim else self.watch_secondary_rsi_oversold
                eff_alpha_thr = self.watch_alpha_alert if is_prim else self.watch_secondary_alpha_alert

                in_mom_top = (
                    mom_rank is not None
                    and mom_rank <= self.mom_top_n
                    and mom_score is not None
                    and float(mom_score) > 0
                )
                r2_ok = mom_r2 is None or float(mom_r2) >= self.mom_min_r2
                r2_strong = mom_r2 is not None and float(mom_r2) >= self.mom_strong_r2
                mom_quality_pass = (mom_rank is None) or (mom_rank <= max(14, self.mom_top_n + 6) and r2_ok)

                # 乖离过大检测（防追高：已远离 MA5/MA20 的标的禁止用突破/急拉唤醒去接盘）
                is_overextended = bool(
                    (ma5_dev is not None and float(ma5_dev) > self.anti_chase_ma5)
                    or (ma20_dev is not None and float(ma20_dev) > self.anti_chase_ma20)
                )

                if allow_watch_scan:
                    # 1) 【v5.2 低买核心】动量主线缩量深蹲低吸（放宽至 Top12 且不卡高 R²，缓解回调期动量失真冲突）
                    dip_support_zone = (
                        (ma10_dev is not None and -2.5 <= float(ma10_dev) <= 0.8)
                        or (ma20_dev is not None and -2.5 <= float(ma20_dev) <= 1.5)
                    )
                    if (
                        (
                            in_mom_top
                            or (
                                mom_rank is not None
                                and mom_rank <= max(12, self.mom_top_n + 4)
                                and mom_score is not None
                                and float(mom_score) > 0
                            )
                        )
                        and (ma60_dev is None or float(ma60_dev) >= -2.0)
                        and dip_support_zone
                        and -4.5 <= pct <= 0.6
                        and (vr is None or float(vr) <= 1.30)
                    ):
                        reasons.append(
                            f"🧲动量主线#{mom_rank}缩量深蹲低吸(日{pct:+.1f}%,MA20偏{float(ma20_dev or 0):+.1f}%)"
                        )
                        priority += 58.0

                    # 2) 【v5.1 低买核心】箱体下沿 / 短周期超卖均值回归低吸（绿盘也能买便宜筹码！）
                    if (
                        pos_20d is not None
                        and float(pos_20d) <= self.watch_pos20d_low_zone
                        and (
                            (rsi6 is not None and float(rsi6) <= self.watch_rsi6_oversold)
                            or (rsi is not None and float(rsi) <= eff_rsi_thr)
                        )
                        and pct >= -4.8
                    ):
                        r6_s = f"{float(rsi6):.0f}" if rsi6 is not None else "-"
                        reasons.append(f"🧲箱体低位超卖低吸(20日位{float(pos_20d):.0f}%/RSI6={r6_s})")
                        priority += 52.0

                    # 3) 【v5核心】动量主线回踩企稳（Top8 平滑主线回踩 MA5/MA20 止跌翻红）
                    pullback_zone = (
                        (ma5_dev is not None and -1.8 <= float(ma5_dev) <= 1.0)
                        or (ma20_dev is not None and -1.5 <= float(ma20_dev) <= 1.2)
                    )
                    if (
                        not reasons
                        and in_mom_top
                        and r2_strong
                        and pullback_zone
                        and pct >= 0.15
                        and (vwap_dev is None or float(vwap_dev) >= -0.25)
                        and (ob_ratio is None or float(ob_ratio) >= -5.0)
                    ):
                        reasons.append(f"🏆动量主线#{mom_rank}回踩企稳(分{float(mom_score):+.0f}/R²={float(mom_r2):.2f})")
                        priority += 54.0

                    # 4) 【v5.2核心】跨境 ETF 相对外盘折价窗口（近似代理提高门槛至 -2.0% 防误报）
                    disc_gap_thr = -2.0 if q.get("fair_is_approx") else -1.2
                    if (
                        q.get("is_cross_border")
                        and fair_gap is not None
                        and float(fair_gap) <= disc_gap_thr
                        and pct >= -2.5
                    ):
                        reasons.append(f"💰跨境相对外盘折价窗口(偏{float(fair_gap):+.1f}%)")
                        priority += 44.0

                    # 5) 【v5核心】ETF 份额/主力吸筹共振（不追高乖离标的）
                    if (not is_overextended) and flow_tag in {"主力吸筹", "越跌越买", "低位吸筹"} and (mom_rank is None or mom_rank <= self.mom_top_n + 6):
                        reasons.append(f"🏦{flow_tag}共振(动量#{mom_rank or '-'})")
                        priority += 40.0

                    # 6) 经典结构买点：回踩 MA20 支撑（绿盘缩量或小阳均可，不再硬卡必须大红盘）
                    if (
                        not reasons
                        and mom_quality_pass
                        and ma20_dev is not None
                        and -2.0 <= float(ma20_dev) <= 1.0
                        and -2.5 <= pct <= 1.5
                        and (ma60_dev is None or float(ma60_dev) >= -8.0)
                    ):
                        reasons.append(f"回踩MA20支撑低吸观察(偏离{float(ma20_dev):+.1f}%)")
                        priority += 40.0

                    # 7) 右侧放量突破（严格防追高：仅在尚未高乖离、非 BEAR 态才放行）
                    if (
                        not is_overextended
                        and regime_state != "BEAR"
                        and in_mom_top
                        and r2_ok
                        and high_5d is not None
                        and price >= float(high_5d)
                        and 0.8 <= pct <= 3.2
                        and (vwap_dev is not None and float(vwap_dev) >= 0.20)
                        and (vr is not None and float(vr) >= 1.30)
                    ):
                        reasons.append(f"🚀动量主线#{mom_rank}初启放量突破(U量比{vr:.1f})")
                        priority += 48.0

                    # 8) 降噪后的超卖/超额触发（高乖离标的绝不再用急拉唤醒去追高！）
                    if (not is_overextended) and mom_quality_pass and alpha >= eff_alpha_thr and 0.5 <= pct <= 3.0 and (vr is None or float(vr) >= 1.15):
                        reasons.append(f"相对沪深300温和走强({alpha:+.1f}%)")
                        priority += 34.0 + alpha * 1.5
                    if rsi is not None and rsi <= eff_rsi_thr:
                        reasons.append(f"RSI超卖低吸({rsi:.1f})")
                        priority += 36.0
                    elif rsi6 is not None and float(rsi6) <= self.watch_rsi6_oversold - 3.0 and pct >= -4.5:
                        reasons.append(f"RSI6短线急跌超卖({float(rsi6):.0f})")
                        priority += 35.0

                # 排位加权：让高动量主线在定时简报与候选中自然靠前
                mom_bonus = max(0.0, (12 - mom_rank) * 1.5) if (mom_rank is not None and mom_rank <= 12) else 0.0
                entry = {
                    "symbol": sym,
                    "quote": q,
                    "is_held": False,
                    "holding_label": holding_label,
                    "reasons": reasons,
                    "priority": priority + abs(pct) + mom_bonus,
                    "urgent": urgent,
                    "hard_stop_hit": False,
                    "custom_hit": custom_hit,
                    "ai_trap_hit": ai_trap_hit,
                }
                all_scored.append(entry)
                if reasons and (
                    custom_hit
                    or (
                        (not in_opening_calm)
                        and (is_digest or ai_trap_hit or not self._in_cooldown(sym, urgent=False, is_held=False))
                    )
                ):
                    triggered.append(entry)

        # 决定最终推送候选集（持仓与自定义到价提醒全保，观察池按同板块去重优选）
        selected: List[Dict[str, Any]] = []
        if is_digest:
            held_entries = sorted([x for x in all_scored if x["is_held"]], key=lambda x: x["priority"], reverse=True)
            watch_entries = [x for x in all_scored if not x["is_held"]]
            selected = list(held_entries)
            remain = max(0, self.max_candidates - len(selected))
            if remain == 0 and len(selected) < self.max_candidates + 2:
                remain = 2
            for w in self._pick_diversified_watch(watch_entries, remain):
                if not w["reasons"]:
                    w["reasons"] = [f"日内活跃({w['quote']['pct_chg']:+.2f}%)"]
                selected.append(w)
            push_reason = digest_label or "定时盘面与持仓巡检战报"
            should_push = bool(selected)
        else:
            if not triggered:
                return {
                    "should_push": False,
                    "push_reason": "盘面平稳无异动",
                    "candidates": [],
                    "has_urgent": False,
                    "has_custom_alert": False,
                    "hit_custom_alerts": [],
                    "sector_resonance": [],
                }
            urgent_or_held = sorted(
                [x for x in triggered if x["is_held"] or x.get("custom_hit") or x.get("ai_trap_hit")],
                key=lambda x: (1 if x["urgent"] else 0, 1 if x.get("ai_trap_hit") else 0, x["priority"]),
                reverse=True,
            )
            watch_triggered = [
                x for x in triggered if (not x["is_held"]) and (not x.get("custom_hit")) and (not x.get("ai_trap_hit"))
            ]
            remain = max(0, self.max_candidates - len(urgent_or_held))
            selected = urgent_or_held + self._pick_diversified_watch(watch_triggered, remain)
            has_urgent = any(x.get("urgent") for x in selected)
            has_custom = any(x.get("custom_hit") for x in selected)
            has_ai_trap = any(x.get("ai_trap_hit") for x in selected)
            has_held = any(x["is_held"] for x in selected)
            if has_custom:
                push_reason = "⏰🐾 火箭喵喵·自定义盯盘价已触达！"
            elif has_urgent:
                push_reason = "🚨🐾 火箭喵喵紧急拉响风控警报！"
            elif has_ai_trap:
                push_reason = "🎯🐾 火箭喵喵·AI潜伏狙击价已到位！"
            elif has_held:
                push_reason = "🔔🐾 火箭喵喵·持仓异动速报"
            else:
                push_reason = "⚡🐾 火箭喵喵·自选波段狙击扫描"
            should_push = True

        # 同板块共振汇总（将所有触发同板块的 ETF 折叠呈现，既不刷屏又不丢信息）
        cat_groups: Dict[str, List[str]] = {}
        for item in triggered if triggered else all_scored:
            if not triggered and abs(float(item["quote"]["pct_chg"])) < 1.8:
                continue
            cat = item["quote"]["category"]
            cat_groups.setdefault(cat, []).append(f"{item['quote']['name']}({item['quote']['pct_chg']:+.2f}%)")
        sector_resonance = [
            f"{cat}板块共振: " + "、".join(names[:4])
            for cat, names in cat_groups.items()
            if len(names) >= 2
        ]

        return {
            "should_push": should_push,
            "push_reason": push_reason,
            "candidates": selected,
            "has_urgent": any(x.get("urgent") for x in selected),
            "has_custom_alert": any(x.get("custom_hit") for x in selected),
            "has_ai_trap_hit": any(x.get("ai_trap_hit") for x in selected),
            "hit_custom_alerts": hit_custom_alerts,
            "sector_resonance": sector_resonance,
        }
