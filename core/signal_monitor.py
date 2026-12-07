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


class SignalMonitor:
    """每 2 分钟执行一次的零成本盘中波段与异动筛选器（ATR 自适应 + 4类结构买点 + 自定义价格盯盘）。"""

    def __init__(self, config: Dict[str, Any], base_dir: Optional[Path] = None) -> None:
        m_cfg = config.get("monitor", {})
        r_cfg = config.get("risk_control", {})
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
        self.watch_rsi_oversold: float = float(m_cfg.get("watch_rsi_oversold", 30.0))
        self.watch_secondary_rsi_oversold: float = float(m_cfg.get("watch_secondary_rsi_oversold", 26.0))
        self.watch_rsi_overbought: float = float(m_cfg.get("watch_rsi_overbought", 78.0))
        self.watch_cooldown_sec: int = int(m_cfg.get("watch_cooldown_minutes", 45)) * 60
        self.max_candidates: int = int(m_cfg.get("max_candidates_per_push", 5))
        self.max_ai_traps: int = int(m_cfg.get("max_ai_traps", 6))
        self.cross_border_max_prem: float = float(r_cfg.get("cross_border_max_premium_pct", 3.0))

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
            tmp = self.price_alerts_path.with_suffix(".json.tmp")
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
            self._state_date = today
        except Exception:
            pass

    def _save_runtime_state(self) -> None:
        if not self.state_path:
            return
        try:
            self.state_path.parent.mkdir(parents=True, exist_ok=True)
            payload = {
                "date": datetime.now().strftime("%Y-%m-%d"),
                "prev_prices": self.prev_prices,
                "last_alert_ts": self._last_alert_ts,
                "last_sl_tp_ts": self._last_sl_tp_ts,
            }
            tmp = self.state_path.with_suffix(".json.tmp")
            with tmp.open("w", encoding="utf-8") as f:
                json.dump(payload, f, ensure_ascii=False, indent=2)
            os.replace(tmp, self.state_path)
        except OSError:
            pass

    def update_prev_prices(self, quotes: Dict[str, Dict[str, Any]]) -> None:
        today = datetime.now().strftime("%Y-%m-%d")
        if self._state_date != today:
            self.prev_prices = {}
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
    ) -> Dict[str, Any]:
        """评估本轮 2 分钟快照是否需要唤醒新闻抓取与 AI 分析推送（含 ATR 自适应、波段结构买点、大盘风控与自定义到价提醒）。"""
        positions: Dict[str, Dict[str, Any]] = portfolio_state.get("positions", {})
        triggered: List[Dict[str, Any]] = []
        all_scored: List[Dict[str, Any]] = []
        hit_custom_alerts: List[tuple[str, str]] = []

        # 开盘前 15 分钟冷静观察窗（09:30 <= HH:MM < opening_calm_end）：屏蔽未持仓买点噪音，仅保已持仓紧急风控与主人自定义到价提醒
        now_hm = datetime.now().strftime("%H:%M")
        in_opening_calm = (not is_digest) and ("09:30" <= now_hm < self.opening_calm_end)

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
            prem = q.get("premium_pct")
            atr = q.get("atr14_pct")
            ma20_dev = q.get("ma20_dev_pct")
            ma60_dev = q.get("ma60_dev_pct")
            vwap_dev = q.get("vwap_dev_pct")
            ob_ratio = q.get("order_book_ratio_pct")
            high_5d = q.get("high_5d")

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

                if sl and price <= float(sl):
                    reasons.append(f"⚠️触及止损{float(sl):.3f}({t_hint})")
                    priority += 100.0
                    urgent = True
                    hard_stop_hit = True
                elif ts and price <= float(ts):
                    reasons.append(f"🛡️触及移动止盈/保本线{float(ts):.3f}({t_hint})")
                    priority += 98.0
                    urgent = True
                    hard_stop_hit = True
                elif tp and price >= float(tp):
                    reasons.append(f"🎯触及止盈{float(tp):.3f}({t_hint})")
                    priority += 95.0
                    urgent = True

                # 大盘系统性大跌保护：触发 30 分钟冷却的持仓风控体检（不标 urgent，避免绕过静默过审与降级盲卖）
                if market_crash_note and pct <= -0.8:
                    reasons.append(f"🌧️大盘系统性风控({market_crash_note})")
                    priority += 70.0

                eff_stop = max(float(sl or 0.0), float(ts or 0.0))
                stop_gap_pct = round(((price - eff_stop) / eff_stop) * 100.0, 2) if eff_stop > 0 else None

                # 已持仓跨境 ETF 出现高溢价套利窗口（未持仓绝不触发，避免刷屏）
                if q.get("is_cross_border") and prem is not None and prem >= (self.cross_border_max_prem + 1.5):
                    reasons.append(f"💰持仓高溢价止盈窗口({prem:+.2f}%)")
                    priority += 62.0

                if pnl_pct <= self.held_pnl_loss:
                    reasons.append(f"持仓浮亏{pnl_pct:+.1f}%")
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

                # ATR 自适应持仓日内波动阈值（低波持仓同样灵敏）
                eff_held_pct = (
                    round(min(self.held_pct_alert, max(1.6, float(atr) * 1.35)), 2)
                    if (atr is not None and float(atr) > 0)
                    else self.held_pct_alert
                )
                if abs(pct) >= eff_held_pct:
                    reasons.append(f"日内{'大涨' if pct > 0 else '大跌'}{pct:+.2f}%")
                    priority += 45.0 + abs(pct) * 3
                if vr is not None and vr >= self.held_vol_ratio and abs(pct) >= 1.5:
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

                base_pct = self.watch_pct_alert if is_prim else self.watch_secondary_pct_alert
                eff_pct_thr = (
                    round(min(base_pct, max(1.8 if is_prim else 2.4, float(atr) * (1.45 if is_prim else 1.75))), 2)
                    if (atr is not None and float(atr) > 0)
                    else base_pct
                )
                eff_rsi_thr = self.watch_rsi_oversold if is_prim else self.watch_secondary_rsi_oversold
                eff_alpha_thr = self.watch_alpha_alert if is_prim else self.watch_secondary_alpha_alert

                if not cb_unbuyable:
                    # 1) 结构买点 A：回踩 MA20 支撑企稳（低频波段黄金低吸位）
                    if (
                        ma20_dev is not None
                        and -1.5 <= float(ma20_dev) <= 1.0
                        and pct >= 0.25
                        and (vwap_dev is None or float(vwap_dev) >= -0.25)
                        and (ob_ratio is None or float(ob_ratio) >= -5.0)
                        and (ma60_dev is None or float(ma60_dev) >= -8.0)
                    ):
                        reasons.append(f"回踩MA20企稳(偏离{float(ma20_dev):+.1f}%)")
                        priority += 42.0

                    # 2) 结构买点 B：放量突破近 5 日高点并站稳分时均线 VWAP
                    if (
                        high_5d is not None
                        and price >= float(high_5d)
                        and pct >= 1.2
                        and (vwap_dev is not None and float(vwap_dev) >= 0.25)
                        and (vr is not None and float(vr) >= 1.35)
                    ):
                        reasons.append(f"放量突破5日高点(U量比{vr:.1f})")
                        priority += 44.0

                    # 3) 结构买点 C：相对沪深300逆势超额走强（主线资金抱团信号）
                    if alpha >= eff_alpha_thr and pct >= 0.8 and (vr is None or float(vr) >= 1.15):
                        reasons.append(f"相对沪深300强势领涨({alpha:+.1f}%)")
                        priority += 36.0 + alpha * 2.0

                    # 4) 10 分钟趋势加速（捕捉温和连拉，不再只看 2 分钟噪点）
                    if abs(surge_10m) >= self.watch_surge_10m:
                        reasons.append(f"10分钟趋势{'推升' if surge_10m > 0 else '急跌'}{surge_10m:+.2f}%")
                        priority += 36.0 + abs(surge_10m) * 3.5

                    # 5) 2 分钟异动 / ATR 自适应日内大波动 / 放量 / RSI 极端超卖
                    if abs(surge) >= self.watch_surge_2m:
                        reasons.append(f"2分钟异动{surge:+.2f}%")
                        priority += 34.0 + abs(surge) * 4
                    if abs(pct) >= eff_pct_thr:
                        reasons.append(f"日内{'强势' if pct > 0 else '大跌'}{pct:+.2f}%")
                        priority += 30.0 + abs(pct) * 2.5
                    if vr is not None and vr >= self.watch_vol_ratio and abs(pct) >= (1.8 if is_prim else 2.6):
                        reasons.append(f"放量(U量比{vr:.1f})")
                        priority += 28.0
                    if rsi is not None and rsi <= eff_rsi_thr:
                        reasons.append(f"RSI超卖({rsi:.1f})")
                        priority += 32.0
                    elif rsi is not None and rsi >= self.watch_rsi_overbought and pct > 0:
                        reasons.append(f"RSI超买({rsi:.1f})")
                        priority += 18.0

                entry = {
                    "symbol": sym,
                    "quote": q,
                    "is_held": False,
                    "holding_label": holding_label,
                    "reasons": reasons,
                    "priority": priority + abs(pct),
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
