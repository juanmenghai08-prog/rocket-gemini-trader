"""Comprehensive unit tests for Rocket-Meow v5.2 bug fixes and upgrades (zero network / zero LLM)."""

from __future__ import annotations

import json
import sys
import tempfile
import threading
import time
import unittest
from datetime import datetime, timedelta
from pathlib import Path
from unittest.mock import patch

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

import yaml

from backtest import format_backtest_report, run_backtest
from core.command_router import FeishuCommandRouter
from core.feishu_bot import FeishuBot
from core.llm_brain import LLMBrain
from core.market_fetcher import MarketFetcher, count_trading_days_between
from core.order_manager import PendingOrderManager, compute_recommended_limit_price
from core.portfolio_manager import PortfolioManager
from core.quant_engine import QuantEngine
from core.signal_monitor import SignalMonitor


def _load_cfg() -> dict:
    return yaml.safe_load((BASE_DIR / "config" / "settings.yaml").read_text(encoding="utf-8"))


class TestV52DataAndConcurrencyFixes(unittest.TestCase):
    def test_hist_cache_failure_preserves_old_date(self) -> None:
        cfg = _load_cfg()
        with tempfile.TemporaryDirectory() as tmp:
            mf = MarketFetcher(cfg, Path(tmp))
            old_date = "2020-01-02"
            mf._hist_cache = {
                "date": old_date,
                "symbols": {"589160": {"closes": [1.0] * 30, "highs": [1.0] * 30, "lows": [1.0] * 30, "recent_bars": [{}]}},
                "indices": {},
            }
            with patch.object(mf, "_fetch_single_history_tencent", side_effect=RuntimeError("offline")), \
                 patch.object(mf, "_fetch_single_history_akshare", return_value=None):
                ok = mf.refresh_history_cache(force=True)
            self.assertEqual(ok, 0)
            self.assertEqual(mf._hist_cache["date"], old_date)

    def test_multithreaded_atomic_writes(self) -> None:
        cfg = _load_cfg()
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            mf = MarketFetcher(cfg, tmp_p)
            om = PendingOrderManager(cfg, tmp_p)
            errors = []

            def _worker(tid: int) -> None:
                try:
                    for i in range(15):
                        mf.mark_news_seen([f"fp_{tid}_{i}"])
                        om.save_orders(
                            [{"symbol": "589160", "name": "科创芯片ETF广发", "action": "BUY", "suggested_qty": 100, "ref_price": 1.0 + i * 0.001}],
                            {"589160": {"price": 1.0 + i * 0.001}},
                        )
                        _ = om.load_active()
                except Exception as exc:
                    errors.append(exc)

            threads = [threading.Thread(target=_worker, args=(k,)) for k in range(5)]
            for th in threads:
                th.start()
            for th in threads:
                th.join()

            self.assertEqual(errors, [])
            self.assertTrue(mf.seen_news_path.exists())
            parsed_seen = json.loads(mf.seen_news_path.read_text(encoding="utf-8"))
            self.assertEqual(len(parsed_seen), 75)
            self.assertIsInstance(om.load_active(), list)

    def test_share_flow_requires_full_window(self) -> None:
        cfg = _load_cfg()
        with tempfile.TemporaryDirectory() as tmp:
            mf = MarketFetcher(cfg, Path(tmp))
            # Only 2 days of history -> chg_3d_pct and chg_5d_pct MUST stay None
            mf._share_history = {"589160": {"2026-12-08": 1000.0, "2026-12-09": 1200.0}}

            class _Resp:
                def raise_for_status(self):
                    pass

                def json(self):
                    return {"data": {"diff": [{"f12": "589160", "f38": 1300.0, "f62": 5000000.0, "f184": 8.5}]}}

            with patch.object(mf._get_session(), "get", return_value=_Resp()):
                with patch.object(mf, "_get_session", return_value=type("S", (), {"get": lambda *a, **kw: _Resp()})()):
                    res = mf._fetch_etf_share_flows(force=True)
            self.assertIsNone(res["589160"]["chg_3d_pct"])
            self.assertIsNone(res["589160"]["chg_5d_pct"])
            self.assertEqual(res["589160"]["main_inflow_pct"], 8.5)


class TestV52StrategyAndRiskFixes(unittest.TestCase):
    def test_rsrs_excludes_intraday_bar_early(self) -> None:
        cfg = _load_cfg()
        qe = QuantEngine(cfg)
        highs = [3500.0 + i * 1.5 + (30.0 + (i % 5) * 4.0) for i in range(100)]
        lows = [3500.0 + i * 1.5 - (30.0 + (i % 7) * 3.0) for i in range(100)]
        closes = [3500.0 + i * 1.5 for i in range(100)]
        idx_hist = {"000300": {"closes": closes, "highs": highs, "lows": lows}}
        # Extreme narrow morning wick high==low should NOT shift RSRS early in the session
        live_narrow = [{"symbol": "000300", "name": "沪深300", "price": closes[-1] + 5, "high": closes[-1] + 5, "low": closes[-1] + 5, "pct_chg": 0.1}]
        r_early = qe.evaluate_market_regime(idx_hist, live_narrow, elapsed_minutes=30)
        r_late = qe.evaluate_market_regime(idx_hist, live_narrow, elapsed_minutes=200)
        self.assertIsNotNone(r_early["hs300_rsrs"])
        # Early regime matches pure historical baseline (excluding live bar)
        r_hist_only = qe.evaluate_market_regime(idx_hist, [], elapsed_minutes=30)
        self.assertEqual(r_early["hs300_rsrs"], r_hist_only["hs300_rsrs"])
        self.assertNotEqual(r_late["hs300_rsrs"], r_hist_only["hs300_rsrs"])

    def test_reduce_one_lot_does_not_liquidate_silently(self) -> None:
        cfg = _load_cfg()
        brain = LLMBrain(cfg, BASE_DIR)
        ps = {"cash_available": 500.0, "positions": {"589160": {"total_qty": 100, "available_qty": 100, "avg_cost": 1.0}}}
        val = {"total_assets": 600.0, "market_value": 100.0, "cash_available": 500.0}
        q = {"589160": {"symbol": "589160", "name": "科创芯片ETF广发", "price": 1.0, "is_t0": False, "is_cross_border": False, "risk_cluster": "泛科技成长"}}
        c = [{"symbol": "589160", "quote": q["589160"], "holding_label": "已持仓", "urgent": False, "hard_stop_hit": False, "reasons": []}]
        out = brain._validate_and_normalize_recommendations(
            [{"symbol": "589160", "action": "REDUCE", "suggested_qty": 100}],
            c, ps, val, lambda a: 0.1, quotes=q,
        )
        self.assertEqual(out[0]["action"], "HOLD")
        self.assertEqual(out[0]["suggested_qty"], 0)
        self.assertIn("无法分批减仓", out[0]["risk_note"])

    def test_anti_chase_blocks_extended_add(self) -> None:
        cfg = _load_cfg()
        brain = LLMBrain(cfg, BASE_DIR)
        ps = {"cash_available": 900.0, "positions": {"589160": {"total_qty": 100, "available_qty": 100, "avg_cost": 0.90, "dip_add_count": 0}}}
        val = {"total_assets": 1000.0, "market_value": 100.0, "cash_available": 900.0}
        q = {"589160": {"symbol": "589160", "name": "科创芯片ETF广发", "price": 1.05, "ma5": 1.00, "ma10": 0.98, "ma5_dev_pct": 5.0, "ma20_dev_pct": 8.0, "ret_5d_pct": 10.0, "atr14_pct": 3.0, "is_t0": False, "is_cross_border": False, "risk_cluster": "泛科技成长"}}
        c = [{"symbol": "589160", "quote": q["589160"], "holding_label": "已持仓", "urgent": False, "hard_stop_hit": False, "reasons": []}]
        out = brain._validate_and_normalize_recommendations(
            [{"symbol": "589160", "action": "ADD", "position_tier": "C_PROBE", "suggested_qty": 100}],
            c, ps, val, lambda a: 0.1,
            market_regime={"state": "BULL", "max_portfolio_ratio": 0.90, "max_allowed_tier": "A_SNIPER"},
            quotes=q,
        )
        self.assertEqual(out[0]["action"], "HOLD")
        self.assertEqual(out[0]["suggested_qty"], 0)
        self.assertIsNotNone(out[0]["anti_chase_trap"])

    def test_cro_upgrade_respects_cluster_cap(self) -> None:
        cfg = _load_cfg()
        brain = LLMBrain(cfg, BASE_DIR)
        # Existing 500 RMB in 泛科技成长 -> cluster room is only 100 RMB (60% of 1000)
        ps = {"cash_available": 500.0, "positions": {"589160": {"total_qty": 500, "available_qty": 500, "avg_cost": 1.0}}}
        quotes = {
            "589160": {"symbol": "589160", "price": 1.0, "risk_cluster": "泛科技成长"},
            "159381": {"symbol": "159381", "price": 1.0, "risk_cluster": "泛科技成长"},
        }
        recs = [
            {"symbol": "159381", "name": "创业板人工智能ETF", "holding_status": "未持仓", "t_rule": "T+1",
             "action": "BUY", "position_tier": "C_PROBE", "ref_price": 1.0, "suggested_qty": 100,
             "stop_loss": 0.94, "take_profit": 1.12, "hard_stop_hit": False}
        ]
        fake_cro = {"overall_thought": "upgrade", "verdicts": [{"symbol": "159381", "verdict": "APPROVE", "final_tier": "A_SNIPER", "thinking_summary": "go"}]}
        with patch.object(brain, "_call_deepseek_json", return_value=fake_cro):
            updated, _, _ = brain.deliberate_actions(
                validated_recs=recs, trade_pace_info="-", indices_markdown="-",
                portfolio_summary="-", kline_and_tape="-", fresh_news_markdown="-",
                total_assets=1000.0, cash_available=500.0,
                market_regime={"state": "BULL", "max_portfolio_ratio": 0.90, "max_allowed_tier": "A_SNIPER"},
                current_market_value=500.0, portfolio_state=ps, quotes=quotes,
                estimate_commission_fn=lambda amt: 0.1,
            )
        # MUST be capped at 100 lots (100 RMB), NOT 500 lots!
        self.assertEqual(updated[0]["suggested_qty"], 100)

    def test_trading_days_dip_count_and_signal_review(self) -> None:
        # Fri 2026-12-04 -> Mon 2026-12-07 is 1 trading day (not 3 calendar days)
        self.assertEqual(count_trading_days_between("2026-12-04", end_date=datetime(2026, 12, 7)), 1)

        cfg = _load_cfg()
        with tempfile.TemporaryDirectory() as tmp:
            pm = PortfolioManager(cfg, Path(tmp))
            pm.record_manual_buy("589160", 100, 1.000, stop_loss=0.92, take_profit=1.14)
            # Shallow dip (-2.0%) MUST NOT consume dip_add_count (threshold is -3.5%)
            pm.record_manual_buy("589160", 100, 0.980, stop_loss=0.92, take_profit=1.14)
            self.assertEqual(pm.state["positions"]["589160"]["dip_add_count"], 0)
            # Real dip (<= -3.5%) consumes dip_add_count
            pm.record_manual_buy("589160", 100, 0.940, stop_loss=0.92, take_profit=1.14)
            self.assertEqual(pm.state["positions"]["589160"]["dip_add_count"], 1)

            # Signal review: deduplicates same day/sym/side, deducts friction, excludes today from mature rolling_stats
            today_s = datetime.now().strftime("%Y-%m-%d")
            yest_s = (datetime.now() - timedelta(days=3)).strftime("%Y-%m-%d")
            pm.agent_journal_path.write_text(
                "\n".join([
                    json.dumps({"timestamp": f"{today_s} 10:00:00", "event": "ALERT_PUSH", "recommendations": [{"symbol": "589160", "action": "BUY", "price": 1.000}]}),
                    json.dumps({"timestamp": f"{today_s} 11:00:00", "event": "ALERT_PUSH", "recommendations": [{"symbol": "589160", "action": "BUY", "price": 1.010}]}),
                    json.dumps({"timestamp": f"{yest_s} 10:00:00", "event": "ALERT_PUSH", "recommendations": [{"symbol": "159695", "action": "BUY", "price": 0.600}]}),
                ]) + "\n",
                encoding="utf-8",
            )
            rev = pm.evaluate_signal_review({"589160": {"price": 1.005}, "159695": {"price": 0.630}}, days=7)
            self.assertEqual(rev["today_stats"]["count"], 1)  # deduped!
            self.assertEqual(rev["rolling_stats"]["count"], 1)  # only mature signal from yest_s!
            self.assertLess(rev["today_signals"][0]["effective_ret_pct"], 0.5)  # friction deducted

    def test_digest_does_not_increment_stop_breach_count(self) -> None:
        cfg = _load_cfg()
        with tempfile.TemporaryDirectory() as tmp:
            mon = SignalMonitor(cfg, Path(tmp))
            pf = {"positions": {"589160": {"name": "科创芯片", "total_qty": 100, "available_qty": 100, "avg_cost": 1.0, "stop_loss": 0.96, "first_buy_date": "2026-12-01"}}}
            q = {"589160": {"symbol": "589160", "name": "科创芯片", "category": "芯片半导体", "is_t0": False, "is_cross_border": False, "price": 0.955, "pct_chg": -1.0, "surge_2m_pct": 0.0, "atr14_pct": 2.5}}
            r_dig = mon.evaluate(q, pf, is_digest=True, now_hm_override="10:30")
            self.assertFalse(r_dig["candidates"][0]["hard_stop_hit"])
            r_dig2 = mon.evaluate(q, pf, is_digest=True, now_hm_override="10:31")
            self.assertFalse(r_dig2["candidates"][0]["hard_stop_hit"])


class TestV52OrdersRouterAndFeishuFixes(unittest.TestCase):
    def test_low_price_etf_limit_price_matches_card_and_order_manager(self) -> None:
        cfg = _load_cfg()
        with tempfile.TemporaryDirectory() as tmp:
            om = PendingOrderManager(cfg, Path(tmp))
            quotes = {"159695": {"price": 0.650, "ask1": 0.652, "bid1": 0.649}}
            expected_p, label = compute_recommended_limit_price(0.650, is_buy=True, quote=quotes["159695"], slip_tick=0.001)
            self.assertEqual(expected_p, 0.652)
            self.assertEqual(label, "盘口对手价")
            saved = om.save_orders(
                [{"symbol": "159695", "name": "通信ETF嘉实", "action": "BUY", "suggested_qty": 100, "ref_price": 0.650}],
                quotes,
            )
            self.assertEqual(saved[0]["ref_price"], expected_p)

    def test_auto_trap_updates_intraday_plan(self) -> None:
        cfg = _load_cfg()
        with tempfile.TemporaryDirectory() as tmp:
            om = PendingOrderManager(cfg, Path(tmp))
            om.update_from_recs([
                {"symbol": "589160", "name": "科创芯片ETF广发", "action": "WATCH", "deliberation_verdict": "AUTO_TRAP",
                 "wait_limit_price": 0.992, "stop_loss": 0.94, "take_profit": 1.12, "deliberation_summary": "回踩低吸"}
            ])
            plan_txt = om.format_plan()
            self.assertIn("0.992", plan_txt)
            cached = om.get_recent_ai_rec("589160")
            self.assertIsNotNone(cached)
            self.assertEqual(cached["stop_loss"], 0.94)

    def test_compound_trade_message_routes_and_casual_chat_skips_router(self) -> None:
        # Compound report with question mark MUST route
        should_r, is_q = FeishuCommandRouter._classify_message_routing("通信0.65卖了，下一步怎么看？", has_active_pending=False)
        self.assertTrue(should_r)
        self.assertTrue(is_q)
        # Casual chat mentioning "成本" MUST NOT trigger router
        should_r2, _ = FeishuCommandRouter._classify_message_routing("通信成本有点高", has_active_pending=False)
        self.assertFalse(should_r2)

    def test_card_action_buttons_and_callback(self) -> None:
        cfg = _load_cfg()
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            bot = FeishuBot(cfg, tmp_p)
            card = bot._build_card(
                "军令", "内容", template="green",
                action_buttons=[{"tag": "button", "text": {"tag": "plain_text", "content": "复命"}, "value": {"cmd": "ack_all"}}],
            )
            self.assertEqual(len(card["elements"]), 2)
            self.assertEqual(card["elements"][1]["tag"], "action")

            # Dummy app for router callback test
            pf = PortfolioManager(cfg, tmp_p)
            om = PendingOrderManager(cfg, tmp_p)
            om.save_orders(
                [{"symbol": "589160", "name": "科创芯片ETF广发", "action": "BUY", "suggested_qty": 100, "ref_price": 1.0}],
                {"589160": {"price": 1.0}},
            )

            class _FakeApp:
                def __init__(self):
                    self.orders = om
                    self.portfolio = pf
                    self.feishu = bot

                def _get_fresh_snapshot(self, **kw):
                    return {"quotes": {"589160": {"price": 1.0}}}

                def _execute_feishu_trade(self, **kw):
                    return ("✅🐾 买入记账确认", "ok", "green")

            router = FeishuCommandRouter(_FakeApp())
            t_type, t_msg = router.handle_card_action({"cmd": "cancel_all"}, "oc_test")
            self.assertEqual(t_type, "info")
            self.assertIn("作废", t_msg)
            self.assertEqual(om.load_active(), [])

    def test_offline_backtest_runs_on_local_cache(self) -> None:
        cfg = _load_cfg()
        cache_path = BASE_DIR / "data" / "hist_cache.json"
        if cache_path.exists():
            rep = run_backtest(cfg, BASE_DIR, initial_capital=1000.0)
        else:
            # Self-contained synthetic cache for clean clones / CI without runtime data
            import math as _m

            syms = {}
            for k, item in enumerate(cfg["etf_pool"][:6]):
                s = str(item["symbol"]).zfill(6)
                closes = [round(1.0 * (1.0 + 0.004 * i + 0.02 * _m.sin(i / 3.0 + k)), 3) for i in range(60)]
                syms[s] = {"closes": closes, "highs": [round(c * 1.015, 3) for c in closes], "lows": [round(c * 0.985, 3) for c in closes]}
            idx_c = [round(3500.0 + i * 2.0 + 25.0 * _m.sin(i / 4.0), 2) for i in range(100)]
            idx_data = {"closes": idx_c, "highs": [round(c + 30.0 + (i % 5) * 3.0, 2) for i, c in enumerate(idx_c)], "lows": [round(c - 30.0 - (i % 7) * 2.0, 2) for i, c in enumerate(idx_c)]}
            with tempfile.TemporaryDirectory() as tmp:
                tp = Path(tmp)
                (tp / "data").mkdir(parents=True, exist_ok=True)
                (tp / "data" / "hist_cache.json").write_text(
                    json.dumps({"date": "2026-12-10", "symbols": syms, "indices": {"000300": idx_data, "399006": idx_data, "000852": idx_data}}),
                    encoding="utf-8",
                )
                rep = run_backtest(cfg, tp, initial_capital=1000.0)
        self.assertTrue(rep["ok"], msg=str(rep))
        self.assertGreater(rep["test_days"], 10)
        txt = format_backtest_report(rep)
        self.assertIn("确定性量化回测报告", txt)


if __name__ == "__main__":
    unittest.main(verbosity=2)
