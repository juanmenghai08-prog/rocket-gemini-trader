"""Unit tests for Rocket-Meow v5.0 Quant-Overlay strategy engine and bug fixes (zero network / zero LLM)."""

from __future__ import annotations

import math
import sys
import tempfile
import unittest
from datetime import datetime, timedelta
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

import yaml

from core.llm_brain import LLMBrain, _extract_json_object
from core.portfolio_manager import PortfolioManager
from core.quant_engine import QuantEngine, calc_momentum_quality, calc_rsrs_right_skewed
from core.signal_monitor import SignalMonitor


def _load_test_config() -> dict:
    with (BASE_DIR / "config" / "settings.yaml").open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


class TestQuantEngine(unittest.TestCase):
    def setUp(self) -> None:
        self.cfg = _load_test_config()
        self.qe = QuantEngine(self.cfg)

    def test_smooth_uptrend_beats_choppy_uptrend(self) -> None:
        # Both rise ~15% over 20 bars, but smooth has R^2 ~ 1.0 while choppy swings wildly
        smooth = [1.0 * (1.007 ** i) for i in range(25)]
        choppy = [1.0 * (1.007 ** i) * (1.06 if i % 2 == 0 else 0.94) for i in range(25)]
        downtrend = [1.2 * (0.992 ** i) for i in range(25)]

        m_smooth = calc_momentum_quality(smooth, window=20)
        m_choppy = calc_momentum_quality(choppy, window=20)
        m_down = calc_momentum_quality(downtrend, window=20)

        self.assertIsNotNone(m_smooth)
        self.assertIsNotNone(m_choppy)
        self.assertIsNotNone(m_down)
        self.assertGreater(m_smooth["mom_r2"], 0.98)
        self.assertLess(m_choppy["mom_r2"], 0.65)
        self.assertGreater(m_smooth["mom_score"], m_choppy["mom_score"])
        self.assertLess(m_down["mom_score"], 0.0)

    def test_rsrs_and_market_regime_states(self) -> None:
        # Build 280 bars where in the last 18 bars highs expand steeply with lows (beta > 1.3 -> strong positive RSRS)
        highs, lows, closes = [], [], []
        for i in range(280):
            base = 3500.0 + i * 2.0 + math.sin(i / 5.0) * 40.0
            spread = 30.0 + (i % 5) * 3.0
            lo = base - spread
            if i >= 262:
                # Exact steep relationship high = 1.45 * low + const -> OLS recovers beta=1.45, R^2~1.0
                hi = base + spread + (lo - (3500.0 + 262 * 2.0 - 30.0)) * 0.45
            else:
                hi = base + spread
            lows.append(lo)
            highs.append(hi)
            closes.append((lo + hi) / 2.0)

        rsrs = calc_rsrs_right_skewed(highs, lows, n=18, m=250)
        self.assertIsNotNone(rsrs)
        self.assertGreater(rsrs["rsrs_score"], 0.5)

        idx_hist = {"000300": {"closes": closes, "highs": highs, "lows": lows}}
        live_bull = [{"symbol": "000300", "name": "沪深300", "price": closes[-1] + 20, "high": highs[-1] + 40, "low": lows[-1], "pct_chg": 0.9}]
        regime_bull = self.qe.evaluate_market_regime(idx_hist, live_bull, {"up_ratio_pct": 68.0})
        self.assertEqual(regime_bull["state"], "BULL")
        self.assertAlmostEqual(regime_bull["max_portfolio_ratio"], 0.90)
        self.assertEqual(regime_bull["max_allowed_tier"], "A_SNIPER")

        # Bear scenario: closes drop well below MA20 & MA60 + weak breadth
        bear_closes = [4000.0 - i * 3.0 for i in range(100)]
        bear_highs = [c + 20.0 for c in bear_closes]
        bear_lows = [c - 20.0 for c in bear_closes]
        idx_bear = {"000300": {"closes": bear_closes, "highs": bear_highs, "lows": bear_lows}}
        live_bear = [{"symbol": "000300", "name": "沪深300", "price": bear_closes[-1] - 30, "high": bear_closes[-1], "low": bear_closes[-1] - 40, "pct_chg": -1.2}]
        regime_bear = self.qe.evaluate_market_regime(idx_bear, live_bear, {"up_ratio_pct": 25.0})
        self.assertEqual(regime_bear["state"], "BEAR")
        self.assertAlmostEqual(regime_bear["max_portfolio_ratio"], 0.25)
        self.assertEqual(regime_bear["max_allowed_tier"], "C_PROBE")

    def test_cross_border_fair_gap_and_share_flow(self) -> None:
        quotes = {
            "513300": {"symbol": "513300", "name": "纳斯达克ETF华夏", "category": "跨境美股", "is_cross_border": True, "price": 1.500, "pct_chg": -0.5},
            "589160": {"symbol": "589160", "name": "科创芯片ETF广发", "category": "芯片半导体", "is_cross_border": False, "price": 1.200, "pct_chg": 2.0},
        }
        hist = {
            "513300": {"closes": [1.40 + 0.004 * i for i in range(25)]},
            "589160": {"closes": [1.00 + 0.008 * i for i in range(25)]},
        }
        global_markets = {
            "items": [
                {"code": "usIXIC", "pct_chg": 1.5},
                {"code": "hf_NQ", "pct_chg": 1.5},
                {"code": "fx_susdcnh", "pct_chg": 0.2},
            ]
        }
        share_flows = {
            "589160": {"chg_3d_pct": 2.5, "chg_5d_pct": 5.2, "main_inflow_pct": 8.0},
        }
        ranked = self.qe.enrich_quotes_with_quant(quotes, hist, global_markets, share_flows)
        self.assertEqual(len(ranked), 2)
        self.assertEqual(quotes["589160"]["mom_rank"], 1)
        self.assertEqual(quotes["589160"]["share_flow_tag"], "主力吸筹")
        # 513300 compound fair est = ((1.015 * 1.015) - 1) * 100 + 0.2 = +3.22%, actual = -0.5% -> fair_gap = -3.72%
        self.assertAlmostEqual(quotes["513300"]["fair_est_pct"], 3.22, places=1)
        self.assertAlmostEqual(quotes["513300"]["fair_gap_pct"], -3.72, places=1)


class TestPortfolioTrailingStopFix(unittest.TestCase):
    def test_first_day_buy_ignores_prebuy_intraday_high(self) -> None:
        cfg = _load_test_config()
        with tempfile.TemporaryDirectory() as tmp:
            pm = PortfolioManager(cfg, Path(tmp))
            pm.record_manual_buy("589160", 100, 1.000, stop_loss=0.960, take_profit=1.080)
            # Same day: stock had morning spike high=1.100 (+10%), current price=1.005
            events = pm.update_position_peaks({"589160": {"price": 1.005, "high": 1.100, "atr14_pct": 2.5}})
            pos = pm.state["positions"]["589160"]
            self.assertEqual(events, [])
            self.assertAlmostEqual(pos["peak_price"], 1.005, places=3)
            self.assertIsNone(pos["trailing_stop"])

            # Next day (simulate yesterday buy): high=1.060 (+6%) activates stage-1 breakeven (+0.5%)
            yesterday = (datetime.now() - timedelta(days=1)).strftime("%Y-%m-%d")
            pos["first_buy_date"] = yesterday
            pos["last_buy_time"] = f"{yesterday} 10:00:00"
            events2 = pm.update_position_peaks({"589160": {"price": 1.055, "high": 1.060, "atr14_pct": 2.0}})
            self.assertEqual(len(events2), 1)
            self.assertAlmostEqual(pos["peak_price"], 1.060, places=3)
            self.assertAlmostEqual(pos["trailing_stop"], round(pos["avg_cost"] * 1.005, 3), places=3)

            # Rally to +12% -> activates Chandelier ATR trailing stop (> +3% floor)
            events3 = pm.update_position_peaks({"589160": {"price": 1.120, "high": 1.120, "atr14_pct": 2.0}})
            self.assertEqual(len(events3), 1)
            # 1.6 * 2.0% = 3.2% pullback from 1.120 -> 1.084
            self.assertAlmostEqual(pos["trailing_stop"], round(1.120 * (1 - 0.032), 3), places=3)


class TestSignalMonitorV5(unittest.TestCase):
    def setUp(self) -> None:
        self.cfg = _load_test_config()
        self.tmpdir = tempfile.TemporaryDirectory()
        self.mon = SignalMonitor(self.cfg, Path(self.tmpdir.name))

    def tearDown(self) -> None:
        self.tmpdir.cleanup()

    def _base_quote(self, sym: str = "589160", price: float = 0.955, **overrides) -> dict:
        q = {
            "symbol": sym,
            "name": "科创芯片ETF广发",
            "category": "芯片半导体",
            "risk_cluster": "泛科技成长",
            "is_primary": True,
            "is_t0": False,
            "is_cross_border": False,
            "price": price,
            "pct_chg": -1.0,
            "surge_2m_pct": 0.0,
            "surge_10m_pct": 0.0,
            "alpha_vs_hs300_pct": 0.0,
            "volume_ratio": 1.0,
            "rsi14": 48.0,
            "atr14_pct": 2.2,
            "ma5_dev_pct": 0.0,
            "ma20_dev_pct": 0.0,
            "ma60_dev_pct": 2.0,
            "vwap_dev_pct": 0.0,
            "order_book_ratio_pct": 0.0,
            "high_5d": 1.05,
            "mom_rank": 5,
            "mom_total": 28,
            "mom_score": 25.0,
            "mom_r2": 0.65,
            "share_flow_tag": "平稳",
            "fair_gap_pct": None,
        }
        q.update(overrides)
        return q

    def test_two_tier_stop_loss_and_opening_calm_anti_wick(self) -> None:
        portfolio = {
            "positions": {
                "589160": {
                    "name": "科创芯片ETF广发",
                    "total_qty": 100,
                    "available_qty": 100,
                    "locked_qty": 0,
                    "avg_cost": 1.000,
                    "stop_loss": 0.960,
                    "take_profit": 1.080,
                    "trailing_stop": None,
                    "first_buy_date": "2026-12-01",
                }
            }
        }
        q_breach = {"589160": self._base_quote(price=0.955)}  # -4.5%, just below 0.960 (not crash)

        # 1) During opening calm 09:35 -> must NOT confirm hard_stop_hit
        res_open = self.mon.evaluate(q_breach, portfolio, now_hm_override="09:35")
        self.assertFalse(res_open["candidates"][0]["hard_stop_hit"])

        # 2) At 10:15, 1st tick below stop -> observation only (1/2)
        res_1 = self.mon.evaluate(q_breach, portfolio, now_hm_override="10:15")
        self.assertFalse(res_1["candidates"][0]["hard_stop_hit"])

        # 3) At 10:17, 2nd consecutive tick below stop -> confirmed hard_stop_hit=True!
        res_2 = self.mon.evaluate(q_breach, portfolio, now_hm_override="10:17")
        self.assertTrue(res_2["candidates"][0]["hard_stop_hit"])
        self.assertTrue(res_2["has_urgent"])

        # 4) Extreme crash (-11.0%) during opening calm 09:35 -> immediate hard_stop_hit=True!
        q_crash = {"589160": self._base_quote(price=0.890)}
        res_crash = self.mon.evaluate(q_crash, portfolio, now_hm_override="09:35")
        self.assertTrue(res_crash["candidates"][0]["hard_stop_hit"])

    def test_buy_low_dip_triggers_and_hold_through_noise(self) -> None:
        # 1) Held high-vol tech ETF (ATR=5.5%) dipping -3.5% inside wide stop -> silent (Hold-Through-Noise!)
        portfolio = {
            "positions": {
                "588230": {
                    "name": "科创200ETF华泰",
                    "total_qty": 100,
                    "available_qty": 100,
                    "locked_qty": 0,
                    "avg_cost": 1.372,
                    "stop_loss": 1.221,
                    "take_profit": 1.619,
                    "dip_add_count": 0,
                    "first_buy_date": datetime.now().strftime("%Y-%m-%d"),
                }
            }
        }
        q_noise = {
            "588230": self._base_quote(
                sym="588230", name="科创200ETF华泰", price=1.325, pct_chg=-3.0, atr14_pct=5.5,
                pos_20d_pct=55.0, ma20_dev_pct=3.5, rsi6=45.0,
            )
        }
        res_noise = self.mon.evaluate(q_noise, portfolio, now_hm_override="10:30")
        self.assertFalse(res_noise["should_push"])

        # 2) Green-day dip on top momentum leader (shrinking vol pullback to MA20) + oversold bottom + extended chaser suppressed
        quotes = {
            "589160": self._base_quote(
                sym="589160", price=1.000, pct_chg=-2.2, volume_ratio=0.82,
                ma10_dev_pct=-0.8, ma20_dev_pct=0.5, mom_rank=2, mom_score=80.0, mom_r2=0.60,
            ),
            "516090": self._base_quote(
                sym="516090", name="新能源ETF易方达", category="新能源", price=0.360, pct_chg=-1.8,
                pos_20d_pct=15.0, rsi6=21.0, rsi14=32.0, mom_rank=20, mom_score=-5.0, mom_r2=0.20,
            ),
            "159558": self._base_quote(
                sym="159558", name="半导体设备ETF", price=1.100, pct_chg=2.8, volume_ratio=1.8,
                high_5d=1.080, vwap_dev_pct=0.8, ma5_dev_pct=4.5, ma20_dev_pct=9.0, mom_rank=1, mom_score=150.0, mom_r2=0.75,
            ),
        }
        res_watch = self.mon.evaluate(quotes, {"positions": {}}, now_hm_override="10:30", market_regime={"state": "BULL"})
        by_sym = {c["symbol"]: c for c in res_watch["candidates"]}
        self.assertIn("589160", by_sym)
        self.assertTrue(any("缩量深蹲低吸" in r for r in by_sym["589160"]["reasons"]))
        self.assertIn("516090", by_sym)
        self.assertTrue(any("箱体低位超卖低吸" in r for r in by_sym["516090"]["reasons"]))
        # Overextended chaser 159558 (MA5 +4.5%, MA20 +9.0%) must be suppressed!
        self.assertNotIn("159558", by_sym)

    def test_time_stop_and_laggard_noise_suppression(self) -> None:
        old_date = (datetime.now() - timedelta(days=7)).strftime("%Y-%m-%d")
        portfolio = {
            "positions": {
                "589160": {
                    "name": "科创芯片ETF广发",
                    "total_qty": 100,
                    "available_qty": 100,
                    "locked_qty": 0,
                    "avg_cost": 1.000,
                    "stop_loss": 0.950,
                    "take_profit": 1.100,
                    "first_buy_date": old_date,
                }
            }
        }
        quotes = {
            "589160": self._base_quote(sym="589160", price=1.005, mom_rank=22, mom_score=-5.0, mom_r2=0.2),
            "159381": self._base_quote(sym="159381", name="创业板人工智能ETF", price=1.050, pct_chg=0.5, mom_rank=2, mom_score=40.0, mom_r2=0.78, ma5_dev_pct=-0.3),
            # Bottom-tier choppy laggard with a 10m dead-cat spike -> should be suppressed!
            "512980": self._base_quote(sym="512980", name="传媒ETF广发", category="传媒游戏", is_primary=False, price=0.800, pct_chg=1.2, surge_10m_pct=2.2, mom_rank=26, mom_score=-20.0, mom_r2=0.15),
        }
        res = self.mon.evaluate(quotes, portfolio, now_hm_override="10:30", market_regime={"state": "RANGE"})
        by_sym = {c["symbol"]: c for c in res["candidates"]}
        self.assertIn("589160", by_sym)
        self.assertTrue(any("时间止损" in r for r in by_sym["589160"]["reasons"]))
        self.assertIn("159381", by_sym)
        self.assertTrue(any("动量主线" in r for r in by_sym["159381"]["reasons"]))
        self.assertNotIn("512980", by_sym)


class TestLLMBrainRiskFirewallV5(unittest.TestCase):
    def test_regime_cap_and_cluster_cap_enforced(self) -> None:
        cfg = _load_test_config()
        brain = LLMBrain(cfg, BASE_DIR)
        # Existing 500 RMB in 泛科技成长 (50% of 1000 assets), cash=500
        portfolio_state = {
            "cash_available": 500.0,
            "positions": {
                "589160": {"total_qty": 500, "available_qty": 500, "avg_cost": 1.000},
            },
        }
        valuation = {"total_assets": 1000.0, "market_value": 500.0, "cash_available": 500.0}
        quotes = {
            "589160": {"symbol": "589160", "name": "科创芯片ETF广发", "price": 1.000, "is_t0": False, "is_cross_border": False, "risk_cluster": "泛科技成长"},
            "159381": {"symbol": "159381", "name": "创业板人工智能ETF", "price": 1.000, "is_t0": False, "is_cross_border": False, "risk_cluster": "泛科技成长", "atr14_pct": 2.5},
        }
        candidates = [
            {"symbol": "159381", "quote": quotes["159381"], "holding_label": "未持仓", "urgent": False, "hard_stop_hit": False, "reasons": ["动量主线"]},
        ]
        raw_recs = [{"symbol": "159381", "action": "BUY", "position_tier": "A_SNIPER", "suggested_qty": 400, "stop_loss": 0.96, "take_profit": 1.10}]

        # 1) Under BULL (90% total cap), cluster cap 60% allows only 100 RMB = 100 lots (existing tech=500 -> room=100)
        res_bull = brain._validate_and_normalize_recommendations(
            raw_recs, candidates, portfolio_state, valuation, lambda amt: 0.1,
            market_regime={"state": "BULL", "max_portfolio_ratio": 0.90, "max_allowed_tier": "A_SNIPER"},
            quotes=quotes,
        )
        self.assertEqual(res_bull[0]["action"], "BUY")
        self.assertEqual(res_bull[0]["suggested_qty"], 100)
        self.assertIn("泛科技成长", res_bull[0]["risk_note"])

        # 2) Under BEAR (25% total cap), existing mv=500 > 250 -> must block new BUY!
        res_bear = brain._validate_and_normalize_recommendations(
            raw_recs, candidates, portfolio_state, valuation, lambda amt: 0.1,
            market_regime={"state": "BEAR", "max_portfolio_ratio": 0.25, "max_allowed_tier": "C_PROBE"},
            quotes=quotes,
        )
        self.assertEqual(res_bear[0]["action"], "WATCH")
        self.assertEqual(res_bear[0]["suggested_qty"], 0)
        self.assertIn("BEAR", res_bear[0]["risk_note"])

    def test_prompt_templates_render_cleanly(self) -> None:
        cfg = _load_test_config()
        brain = LLMBrain(cfg, BASE_DIR)
        rendered = brain._build_analysis_prompt(
            current_time="2026-12-10 10:30:00",
            push_reason="test",
            indices_markdown="- 沪深300",
            global_markets="- 纳指",
            watchlist_breadth="- 28只",
            intraday_plan="- 无",
            portfolio_summary="- 空仓",
            candidate_table="|table|",
            kline_and_tape="- kline",
            fresh_news_markdown="- news",
            missing_sources_summary="- 无",
            recent_journal="- 无",
            trade_pace_info="- 0笔",
            model_memory="- 记忆",
            quant_board="- **大盘状态机**: BULL",
        )
        self.assertNotIn("{{quant_board}}", rendered)
        self.assertIn("大盘状态机", rendered)

    def test_anti_chasing_guard_and_structured_dip_add(self) -> None:
        cfg = _load_test_config()
        brain = LLMBrain(cfg, BASE_DIR)
        valuation = {"total_assets": 1000.0, "market_value": 100.0, "cash_available": 900.0}

        # 1) Overextended BUY (MA5 +4.2%) -> forcibly blocked & converted to anti_chase_trap!
        q_chase = {
            "589160": {
                "symbol": "589160", "name": "科创芯片ETF广发", "price": 1.050, "ma5": 1.008, "ma10": 0.990,
                "ma5_dev_pct": 4.2, "ma20_dev_pct": 8.1, "ret_5d_pct": 9.0, "atr14_pct": 3.5,
                "is_t0": False, "is_cross_border": False, "risk_cluster": "泛科技成长",
            }
        }
        c_chase = [{"symbol": "589160", "quote": q_chase["589160"], "holding_label": "未持仓", "urgent": False, "hard_stop_hit": False, "reasons": []}]
        r_chase = [{"symbol": "589160", "action": "BUY", "position_tier": "B_STANDARD", "suggested_qty": 200, "stop_loss": 0.97, "take_profit": 1.18}]
        out_chase = brain._validate_and_normalize_recommendations(
            r_chase, c_chase, {"cash_available": 900.0, "positions": {}}, valuation, lambda amt: 0.1,
            market_regime={"state": "BULL", "max_portfolio_ratio": 0.90, "max_allowed_tier": "A_SNIPER"},
            quotes=q_chase,
        )
        self.assertEqual(out_chase[0]["action"], "WATCH")
        self.assertEqual(out_chase[0]["suggested_qty"], 0)
        self.assertIsNotNone(out_chase[0]["anti_chase_trap"])
        self.assertAlmostEqual(out_chase[0]["anti_chase_trap"]["target_price"], 1.008, places=3)

        # 2) Structured dip-add: allowed once at -5.5% drawdown, blocked if already added once or too shallow (-1.5%)
        q_dip = {"159695": {"symbol": "159695", "name": "通信ETF嘉实", "price": 0.945, "atr14_pct": 4.5, "is_t0": False, "is_cross_border": False, "risk_cluster": "泛科技成长"}}
        c_dip = [{"symbol": "159695", "quote": q_dip["159695"], "holding_label": "已持仓", "urgent": False, "hard_stop_hit": False, "reasons": []}]
        r_dip = [{"symbol": "159695", "action": "ADD", "position_tier": "C_PROBE", "suggested_qty": 100, "stop_loss": 0.86, "take_profit": 1.10}]

        # Eligible first dip-add (-5.5%)
        ps_ok = {"cash_available": 900.0, "positions": {"159695": {"total_qty": 100, "available_qty": 100, "avg_cost": 1.000, "dip_add_count": 0}}}
        out_ok = brain._validate_and_normalize_recommendations(
            r_dip, c_dip, ps_ok, valuation, lambda amt: 0.1,
            market_regime={"state": "RANGE", "max_portfolio_ratio": 0.60, "max_allowed_tier": "B_STANDARD"},
            quotes=q_dip,
        )
        self.assertEqual(out_ok[0]["action"], "ADD")
        self.assertEqual(out_ok[0]["suggested_qty"], 100)

        # Blocked when dip_add_count == 1
        ps_used = {"cash_available": 900.0, "positions": {"159695": {"total_qty": 200, "available_qty": 200, "avg_cost": 1.000, "dip_add_count": 1}}}
        out_used = brain._validate_and_normalize_recommendations(
            r_dip, c_dip, ps_used, valuation, lambda amt: 0.1,
            market_regime={"state": "RANGE", "max_portfolio_ratio": 0.60, "max_allowed_tier": "B_STANDARD"},
            quotes=q_dip,
        )
        self.assertEqual(out_used[0]["action"], "HOLD")
        self.assertEqual(out_used[0]["suggested_qty"], 0)

    def test_latency_json_repair_and_hard_stop_cro_bypass(self) -> None:
        # 1) Fault-tolerant JSON extraction handles <think>, raw newlines, and trailing commas without wasting LLM retries
        messy = '<think>reasoning here...</think>\n```json\n{"market_mood": "震荡\n偏弱", "recommendations": [],}\n```'
        parsed = _extract_json_object(messy)
        self.assertIn("震荡", parsed["market_mood"])
        self.assertEqual(parsed["recommendations"], [])

        # 2) Pure confirmed hard_stop_hit SELL bypasses CRO LLM completely (0ms, no API call)
        cfg = _load_test_config()
        brain = LLMBrain(cfg, BASE_DIR)
        brain.api_key = ""  # Would fail if it tried to call API!
        recs = [
            {"symbol": "589160", "name": "科创芯片ETF广发", "action": "SELL", "hard_stop_hit": True, "suggested_qty": 100, "ref_price": 0.90}
        ]
        updated, overall, traps = brain.deliberate_actions(
            validated_recs=recs,
            trade_pace_info="-",
            indices_markdown="-",
            portfolio_summary="-",
            kline_and_tape="-",
            fresh_news_markdown="-",
        )
        self.assertEqual(updated[0]["deliberation_verdict"], "APPROVE")
        self.assertIn("极速直通", overall)
        self.assertEqual(traps, [])

    def test_multi_model_auto_failover_and_cooldown(self) -> None:
        cfg = _load_test_config()
        brain = LLMBrain(cfg, BASE_DIR)
        brain.api_key = "test-key"
        brain.model = "primary-model"
        brain.fast_model = "primary-model"
        brain.fallback_models = ["qwen-plus", "qwen3.5-flash"]
        brain.fallback_base_url = ""
        brain.model_cooldown_seconds = 180.0

        called_models = []

        class _FakeMsg:
            def __init__(self, content: str) -> None:
                self.content = content

        class _FakeChoice:
            def __init__(self, content: str) -> None:
                self.message = _FakeMsg(content)

        class _FakeResp:
            def __init__(self, content: str) -> None:
                self.choices = [_FakeChoice(content)]

        class _FakeCompletions:
            def create(self, **kwargs):
                m = kwargs["model"]
                called_models.append(m)
                if m == "primary-model":
                    raise RuntimeError("503 Service Unavailable: primary timeout")
                return _FakeResp('{"ok": true, "used": "' + m + '"}')

        class _FakeClient:
            def __init__(self) -> None:
                self.chat = type("Chat", (), {"completions": _FakeCompletions()})()

        brain._client = _FakeClient()

        # 1) First JSON call: primary fails with 503 -> immediately switches to qwen-plus!
        res1 = brain._call_deepseek_json("sys", "hello", tag="test1")
        self.assertTrue(res1["ok"])
        self.assertEqual(brain.last_used_model, "qwen-plus")
        self.assertEqual(called_models, ["primary-model", "qwen-plus"])

        # 2) Second call while primary is in cooldown -> skips primary (0s wait) and calls qwen-plus directly!
        called_models.clear()
        res2 = brain._call_deepseek_json("sys", "hello2", tag="test2")
        self.assertTrue(res2["ok"])
        self.assertEqual(called_models, ["qwen-plus"])

        # 3) Chat failover also respects cooldown and returns text cleanly
        called_models.clear()
        reply = brain.chat_with_user(
            user_message="hi", indices_markdown="-", portfolio_summary="-",
            mentioned_kline_details="", last_report_summary="", quota_stats={}, chat_history=[],
        )
        self.assertIn("qwen-plus", reply)
        self.assertEqual(called_models, ["qwen-plus"])

    def test_qwen38_primary_fallback_and_time_budget_reservation(self) -> None:
        import time as _time

        cfg = _load_test_config()
        brain = LLMBrain(cfg, BASE_DIR)
        # 1) First fallback model from settings.yaml is qwen3.8-flash
        self.assertGreaterEqual(len(brain.fallback_models), 2)
        self.assertEqual(brain.fallback_models[0], "qwen3.8-flash")
        # 2) Budget reservation guarantees primary never eats fallback's reserved time
        now = _time.time()
        t_primary = brain._calc_attempt_timeout(deadline=now + 30.0, is_fallback=False, has_next_fallback=True, primary_cap=28.0)
        self.assertIsNotNone(t_primary)
        self.assertLessEqual(t_primary, 17.0)  # reserves ~13.5s (45% of 30s) for fallback
        t_exhausted = brain._calc_attempt_timeout(deadline=now + 1.0, is_fallback=True, has_next_fallback=False, primary_cap=22.0)
        self.assertIsNone(t_exhausted)
        # 3) ConnectionReset 10054 is recognized as model unavailable for immediate failover
        self.assertTrue(brain._is_model_unavailable_error(RuntimeError("ConnectionResetError(10054, '远程主机强迫关闭了一个现有的连接')")))

    def test_automatic_model_failover_and_cooldown(self) -> None:
        cfg = _load_test_config()
        brain = LLMBrain(cfg, BASE_DIR)
        brain.api_key = "sk-test-dummy"
        brain.model = "deepseek-v4.1-flash-1017"
        brain.fast_model = "deepseek-v4.1-flash-1017"
        brain.fallback_models = ["qwen4-35b-a3b", "qwen-flash-2025-07-28"]

        called_models = []

        class _FakeMsg:
            def __init__(self, text: str) -> None:
                self.content = text

        class _FakeChoice:
            def __init__(self, text: str) -> None:
                self.message = _FakeMsg(text)

        class _FakeResp:
            def __init__(self, text: str) -> None:
                self.choices = [_FakeChoice(text)]

        class _FakeCompletions:
            def create(self, **kwargs):
                m = kwargs["model"]
                called_models.append(m)
                if m == "deepseek-v4.1-flash-1017":
                    raise TimeoutError("503 Service Unavailable")
                return _FakeResp('{"ok": true, "used": "' + m + '"}')

        class _FakeChat:
            completions = _FakeCompletions()

        class _FakeClient:
            chat = _FakeChat()

        brain._client = _FakeClient()

        # 1st call: primary fails -> immediately fails over to qwen4-35b-a3b
        res1 = brain._call_deepseek_json("sys", "hi", tag="test")
        self.assertEqual(res1["used"], "qwen4-35b-a3b")
        self.assertEqual(brain.last_used_model, "qwen4-35b-a3b")
        self.assertEqual(called_models, ["deepseek-v4.1-flash-1017", "qwen4-35b-a3b"])

        # 2nd call during cooldown: skips primary completely and hits qwen4-35b-a3b directly!
        called_models.clear()
        res2 = brain._call_deepseek_json("sys", "hi2", tag="test2")
        self.assertEqual(res2["used"], "qwen4-35b-a3b")
        self.assertEqual(called_models, ["qwen4-35b-a3b"])

        # Chat call also seamlessly uses healthy backup model
        called_models.clear()
        reply = brain.chat_with_user("你好", "-", "-", "", "", {}, [])
        self.assertIn("qwen4-35b-a3b", reply)
        self.assertEqual(called_models, ["qwen4-35b-a3b"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
