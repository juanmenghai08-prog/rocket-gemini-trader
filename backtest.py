"""Project Rocket-Meow v5.2 — 离线/在线历史回测引擎 (Zero-LLM Determinism Backtester).

默认直接读取本地 `data/hist_cache.json`（零网络秒跑），完整复现以下核心规则：
1. RSRS + MA20/MA60 程序化大盘状态机 (`QuantEngine.evaluate_market_regime`)
2. 20 日 OLS 斜率 × R² 横截面动量排位 (`QuantEngine.enrich_quotes_with_quant`)
3. A 股真实约束：100 份整数手、免五佣金（万一、最低 0.10 元）、单边滑点 0.001、T+0 / T+1 冻结
4. 防追高乖离拦截、单一风险簇 60% 上限、单只 60% 上限、小资金 1 手适配
5. 2.0×ATR 宽止损 + +5% 阶梯保本 + +8% ATR 吊灯止损 + 计划内 1 次结构低吸补仓 + 交易日时间止损

用法：
    python backtest.py                         # 使用本地 data/hist_cache.json 零网络回测（默认1000元）
    python backtest.py --capital 10000         # 对比 1 万元本金与 1000 元本金差异
    python backtest.py --fetch-days 500        # 在线拉取近 500 根日线（约 2 年牛熊周期）进行回测
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import yaml

BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from core.market_fetcher import MarketFetcher, _calc_atr14_pct, _calc_rsi
from core.quant_engine import QuantEngine, get_risk_cluster


def _commission(amount: float, rate: float, min_fee: float) -> float:
    if amount <= 0:
        return 0.0
    return round(max(amount * rate, min_fee), 2)


def _load_dataset(
    config: Dict[str, Any],
    base_dir: Path,
    fetch_days: int = 0,
) -> Tuple[Dict[str, Dict[str, List[float]]], Dict[str, Dict[str, List[float]]]]:
    """加载 ETF 与宽基指数日线序列；fetch_days > 0 时尝试在线拉取更长历史。"""
    if fetch_days and fetch_days > 0:
        fetcher = MarketFetcher(config, base_dir)
        etf_data: Dict[str, Dict[str, List[float]]] = {}
        idx_data: Dict[str, Dict[str, List[float]]] = {}
        for item in config.get("etf_pool", []):
            sym = str(item["symbol"]).zfill(6)
            ex = fetcher._exchange_prefix(sym, item)
            try:
                raw = fetcher._fetch_single_history_tencent(f"{ex}{sym}", limit=fetch_days, keep_tail=fetch_days)
                if raw and raw.get("closes"):
                    etf_data[sym] = raw
            except Exception:
                pass
        for fc, isym in (("sh000300", "000300"), ("sz399006", "399006"), ("sh000852", "000852")):
            try:
                raw = fetcher._fetch_single_history_tencent(fc, limit=max(fetch_days, 300), keep_tail=max(fetch_days, 300))
                if raw and raw.get("closes"):
                    idx_data[isym] = raw
            except Exception:
                pass
        if etf_data and idx_data.get("000300"):
            return etf_data, idx_data

    cache_rel = config.get("system", {}).get("paths", {}).get("hist_cache_file", "data/hist_cache.json")
    cache_path = base_dir / cache_rel
    if not cache_path.exists():
        raise FileNotFoundError(f"未找到历史缓存文件: {cache_path}（请先运行 --scan-test 或使用 --fetch-days）")
    raw_cache = json.loads(cache_path.read_text(encoding="utf-8"))
    return raw_cache.get("symbols", {}), raw_cache.get("indices", {})


def run_backtest(
    config: Dict[str, Any],
    base_dir: Path,
    initial_capital: Optional[float] = None,
    fetch_days: int = 0,
    warmup_bars: int = 25,
) -> Dict[str, Any]:
    """执行逐日滚动前推回测，返回完整绩效字典。"""
    etf_hist, idx_hist = _load_dataset(config, base_dir, fetch_days=fetch_days)
    if not etf_hist:
        return {"ok": False, "error": "ETF 历史数据为空，无法回测"}

    r_cfg = config.get("risk_control", {})
    m_cfg = config.get("monitor", {})
    q_cfg = config.get("quant", {})
    etf_meta = {str(x["symbol"]).zfill(6): x for x in config.get("etf_pool", [])}

    cap = float(initial_capital if initial_capital is not None else r_cfg.get("initial_capital", 1000.0))
    lot_size = int(r_cfg.get("min_lot_size", 100))
    comm_rate = float(r_cfg.get("commission_rate", 0.0001))
    min_comm = float(r_cfg.get("min_commission", 0.10))
    slip = float(r_cfg.get("price_slippage_tick", 0.001))
    min_cash_buf = float(r_cfg.get("min_cash_buffer", 10.0))
    max_single_ratio = float(r_cfg.get("max_single_position_ratio", 0.50))
    max_total_sym_ratio = float(r_cfg.get("max_total_single_symbol_ratio", 0.60))
    max_cluster_ratio = float(q_cfg.get("max_risk_cluster_ratio", 0.60))
    custom_clusters = dict(q_cfg.get("risk_clusters") or {})
    anti_chase_ma5 = float(r_cfg.get("anti_chase_max_ma5_dev_pct", 3.0))
    anti_chase_ma20 = float(r_cfg.get("anti_chase_max_ma20_dev_pct", 7.5))
    allow_dip_add = bool(r_cfg.get("allow_structured_dip_add", True))
    max_dip_adds = int(r_cfg.get("max_dip_add_count", 1))
    dip_min_dd = float(r_cfg.get("dip_add_min_drawdown_pct", -3.5))
    dip_max_dd = float(r_cfg.get("dip_add_max_drawdown_pct", -9.0))
    atr_sl_mult = float(r_cfg.get("atr_stop_loss_multiplier", 2.0))
    min_sl_pct = float(r_cfg.get("min_stop_loss_pct", 4.0)) / 100.0
    max_sl_pct = float(r_cfg.get("max_stop_loss_pct", 11.0)) / 100.0
    be_pct = float(m_cfg.get("trailing_breakeven_activate_pct", 5.0))
    ch_pct = float(m_cfg.get("trailing_stop_activate_pct", 8.0))
    ch_atr_mult = float(m_cfg.get("trailing_atr_multiplier", 1.6))
    time_stop_days = int(m_cfg.get("time_stop_holding_days", 5))
    time_stop_band = float(m_cfg.get("time_stop_flat_band_pct", 1.5))
    hyst_score_gap = float(m_cfg.get("hysteresis_score_gap", 15.0))
    mom_top_n = int(q_cfg.get("momentum_top_n", 8))

    # 对齐所有 ETF 的末尾交易日长度
    valid_syms = [s for s, h in etf_hist.items() if s in etf_meta and len(h.get("closes", [])) > warmup_bars + 5]
    if not valid_syms:
        return {"ok": False, "error": f"可用 ETF 日线长度不足 {warmup_bars + 6} 根"}
    n_bars = min(len(etf_hist[s]["closes"]) for s in valid_syms)
    if n_bars <= warmup_bars + 2:
        return {"ok": False, "error": f"对齐后日线仅 {n_bars} 根，不足以回测"}

    # 从末尾对齐切片
    aligned: Dict[str, Dict[str, List[float]]] = {}
    for s in valid_syms:
        h = etf_hist[s]
        closes = [float(x) for x in h["closes"][-n_bars:]]
        highs = [float(x) for x in (h.get("highs") or closes)[-n_bars:]]
        lows = [float(x) for x in (h.get("lows") or closes)[-n_bars:]]
        aligned[s] = {"closes": closes, "highs": highs, "lows": lows}

    aligned_idx: Dict[str, Dict[str, List[float]]] = {}
    for isym, ih in idx_hist.items():
        if ih and len(ih.get("closes", [])) >= n_bars:
            c_all = [float(x) for x in ih["closes"]]
            h_all = [float(x) for x in (ih.get("highs") or c_all)]
            l_all = [float(x) for x in (ih.get("lows") or c_all)]
            aligned_idx[isym] = {"closes": c_all, "highs": h_all, "lows": l_all}

    qe = QuantEngine(config)
    cash = cap
    positions: Dict[str, Dict[str, Any]] = {}
    equity_curve: List[float] = []
    closed_trades: List[Dict[str, Any]] = []
    total_commission = 0.0
    total_buy_count = 0
    blocked_unaffordable = 0
    blocked_anti_chase = 0
    blocked_cluster_cap = 0
    blocked_regime_cap = 0
    regime_days = {"BULL": 0, "RANGE": 0, "BEAR": 0}

    hs300_ref = aligned_idx.get("000300", {}).get("closes", [])
    idx_total_len = len(hs300_ref)
    idx_offset = idx_total_len - n_bars if idx_total_len >= n_bars else 0

    for t in range(warmup_bars, n_bars):
        # 1) 日切解冻昨日买入的 T+1 份额
        for pos in positions.values():
            if pos["locked_qty"] > 0:
                pos["avail_qty"] += pos["locked_qty"]
                pos["locked_qty"] = 0

        # 2) 构建当日无未来函数的历史视图与实时快照
        sub_idx_hist: Dict[str, Any] = {}
        live_indices: List[Dict[str, Any]] = []
        for isym, idata in aligned_idx.items():
            end_i = min(len(idata["closes"]), idx_offset + t)
            if end_i < 25:
                continue
            sub_idx_hist[isym] = {
                "closes": idata["closes"][:end_i],
                "highs": idata["highs"][:end_i],
                "lows": idata["lows"][:end_i],
            }
            cur_p = idata["closes"][min(len(idata["closes"]) - 1, end_i)]
            prev_p = idata["closes"][end_i - 1]
            pct = (cur_p - prev_p) / prev_p * 100.0 if prev_p > 0 else 0.0
            live_indices.append(
                {
                    "symbol": isym,
                    "name": isym,
                    "price": cur_p,
                    "high": idata["highs"][min(len(idata["highs"]) - 1, end_i)],
                    "low": idata["lows"][min(len(idata["lows"]) - 1, end_i)],
                    "pct_chg": pct,
                }
            )
        regime = qe.evaluate_market_regime(sub_idx_hist, live_indices, elapsed_minutes=240)
        r_state = regime["state"]
        regime_days[r_state] = regime_days.get(r_state, 0) + 1

        quotes_today: Dict[str, Dict[str, Any]] = {}
        sub_etf_hist: Dict[str, Any] = {}
        for s in valid_syms:
            meta = etf_meta[s]
            c_seq = aligned[s]["closes"][: t + 1]
            h_seq = aligned[s]["highs"][: t + 1]
            l_seq = aligned[s]["lows"][: t + 1]
            p = c_seq[-1]
            prev_p = c_seq[-2]
            pct = (p - prev_p) / prev_p * 100.0 if prev_p > 0 else 0.0
            ma5 = sum(c_seq[-5:]) / 5.0
            ma10 = sum(c_seq[-10:]) / 10.0
            ma20 = sum(c_seq[-20:]) / 20.0
            ma60 = sum(c_seq[-60:]) / 60.0 if len(c_seq) >= 60 else None
            atr = _calc_atr14_pct(h_seq, l_seq, c_seq)
            rsi6 = _calc_rsi(c_seq, 6)
            rsi14 = _calc_rsi(c_seq, 14)
            h20 = max(h_seq[-20:])
            l20 = min(l_seq[-20:])
            pos20 = (p - l20) / (h20 - l20) * 100.0 if h20 > l20 else 50.0
            sub_etf_hist[s] = {"closes": c_seq[:-1], "highs": h_seq[:-1], "lows": l_seq[:-1]}
            quotes_today[s] = {
                "symbol": s,
                "name": meta.get("name", s),
                "category": meta.get("category", "其他"),
                "is_t0": bool(meta.get("is_t0", False)),
                "is_cross_border": bool(meta.get("is_cross_border", False)),
                "price": p,
                "high": h_seq[-1],
                "low": l_seq[-1],
                "pct_chg": round(pct, 2),
                "ma5": ma5,
                "ma10": ma10,
                "ma20": ma20,
                "ma5_dev_pct": (p - ma5) / ma5 * 100.0 if ma5 > 0 else 0.0,
                "ma10_dev_pct": (p - ma10) / ma10 * 100.0 if ma10 > 0 else 0.0,
                "ma20_dev_pct": (p - ma20) / ma20 * 100.0 if ma20 > 0 else 0.0,
                "ma60_dev_pct": ((p - ma60) / ma60 * 100.0) if (ma60 and ma60 > 0) else None,
                "atr14_pct": atr,
                "rsi6": rsi6,
                "rsi14": rsi14,
                "pos_20d_pct": pos20,
            }

        ranked = qe.enrich_quotes_with_quant(
            quotes_today, sub_etf_hist, hs300_closes=regime.get("hs300_closes")
        )
        best_leader_score = max(
            (float(x["mom_score"]) for x in ranked[:6] if x["symbol"] not in positions),
            default=None,
        )

        # 3) 刷新持仓移动保本 / 吊灯线 & 执行止损/时间止损卖出
        for s in list(positions.keys()):
            pos = positions[s]
            q = quotes_today[s]
            p = float(q["price"])
            avg_c = pos["avg_cost"]
            pnl_pct = (p - avg_c) / avg_c * 100.0 if avg_c > 0 else 0.0

            # 仅在买入次日及之后使用当日 high 刷新 peak_price（杜绝首日假高点）
            if t > pos["buy_bar"]:
                if q["high"] > pos["peak_price"]:
                    pos["peak_price"] = q["high"]
            elif p > pos["peak_price"]:
                pos["peak_price"] = p

            peak_gain = (pos["peak_price"] - avg_c) / avg_c * 100.0 if avg_c > 0 else 0.0
            if peak_gain >= be_pct:
                if peak_gain >= ch_pct:
                    atr = q.get("atr14_pct")
                    pb = min(0.075, max(0.025, float(atr) / 100.0 * ch_atr_mult)) if atr else 0.03
                    new_ts = max(avg_c * 1.03, pos["peak_price"] * (1.0 - pb))
                else:
                    new_ts = avg_c * 1.005
                if new_ts > float(pos.get("trailing_stop") or 0.0):
                    pos["trailing_stop"] = new_ts

            eff_stop = max(float(pos.get("stop_loss") or 0.0), float(pos.get("trailing_stop") or 0.0))
            hold_bars = t - pos["first_buy_bar"]
            hit_stop = eff_stop > 0 and p <= eff_stop
            hit_time_stop = (
                hold_bars >= time_stop_days
                and -time_stop_band <= pnl_pct <= time_stop_band
                and q.get("mom_rank") is not None
                and q["mom_rank"] > len(ranked) / 2.0
                and best_leader_score is not None
                and q.get("mom_score") is not None
                and (best_leader_score - float(q["mom_score"])) >= hyst_score_gap
            )
            hit_high_sell = pnl_pct >= 6.0 and q.get("ma5_dev_pct", 0.0) >= 4.0 and (q.get("rsi6") or 50.0) >= 78.0

            if (hit_stop or hit_time_stop or hit_high_sell) and pos["avail_qty"] > 0:
                sell_qty = pos["avail_qty"]
                fill_p = max(0.001, p - slip)
                amt = fill_p * sell_qty
                fee = _commission(amt, comm_rate, min_comm)
                pnl = (fill_p - avg_c) * sell_qty - fee
                cash += amt - fee
                total_commission += fee
                reason = "STOP/TRAIL" if hit_stop else ("TIME_STOP" if hit_time_stop else "HIGH_SELL")
                closed_trades.append({"symbol": s, "qty": sell_qty, "pnl": pnl, "ret_pct": pnl_pct, "hold_days": hold_bars, "reason": reason})
                pos["avail_qty"] -= sell_qty
                pos["total_qty"] -= sell_qty
                if pos["total_qty"] <= 0:
                    positions.pop(s, None)

        # 4) 扫描低吸补仓与新开仓候选
        cur_mv = sum(pos["total_qty"] * quotes_today[s]["price"] for s, pos in positions.items())
        total_assets = cash + cur_mv
        cluster_mv: Dict[str, float] = {}
        for s, pos in positions.items():
            cl = get_risk_cluster(etf_meta[s].get("category", ""), custom_clusters)
            cluster_mv[cl] = cluster_mv.get(cl, 0.0) + pos["total_qty"] * quotes_today[s]["price"]

        # 4a) 计划内 1 次结构低吸补仓
        if allow_dip_add:
            for s, pos in list(positions.items()):
                q = quotes_today[s]
                p = float(q["price"])
                pnl_pct = (p - pos["avg_cost"]) / pos["avg_cost"] * 100.0 if pos["avg_cost"] > 0 else 0.0
                in_sup = (q["pos_20d_pct"] <= 28.0) or (-2.5 <= q["ma20_dev_pct"] <= 1.5) or ((q.get("rsi6") or 50.0) <= 28.0)
                if pos["dip_adds"] < max_dip_adds and dip_max_dd <= pnl_pct <= dip_min_dd and in_sup:
                    cl = get_risk_cluster(etf_meta[s].get("category", ""), custom_clusters)
                    reg_room = max(0.0, total_assets * regime["max_portfolio_ratio"] - cur_mv)
                    cl_room = max(0.0, total_assets * max_cluster_ratio - cluster_mv.get(cl, 0.0))
                    sym_room = max(0.0, total_assets * max_total_sym_ratio - pos["total_qty"] * p)
                    fill_p = p + slip
                    one_lot = fill_p * lot_size
                    budget = min(total_assets * float(r_cfg.get("tier_c_probe_ratio", 0.25)), reg_room, cl_room, sym_room, max(0.0, cash - min_cash_buf))
                    if budget < one_lot and total_assets <= 1500.0 and r_state != "BEAR" and one_lot <= min(total_assets * max_single_ratio, reg_room, cl_room, sym_room) and (cash - one_lot - _commission(one_lot, comm_rate, min_comm)) >= min_cash_buf:
                        budget = one_lot
                    qty = int((budget // one_lot) * lot_size)
                    if qty >= lot_size:
                        amt = fill_p * qty
                        fee = _commission(amt, comm_rate, min_comm)
                        if cash - amt - fee >= min_cash_buf:
                            new_qty = pos["total_qty"] + qty
                            pos["avg_cost"] = (pos["total_qty"] * pos["avg_cost"] + amt + fee) / new_qty
                            pos["total_qty"] = new_qty
                            if etf_meta[s].get("is_t0"):
                                pos["avail_qty"] += qty
                            else:
                                pos["locked_qty"] += qty
                            pos["dip_adds"] += 1
                            pos["buy_bar"] = t
                            cash -= amt + fee
                            cur_mv += amt
                            cluster_mv[cl] = cluster_mv.get(cl, 0.0) + amt
                            total_commission += fee
                            total_buy_count += 1

        # 4b) 新开仓（动量主线缩量深蹲低吸 / 箱体低位超卖低吸）
        for r in ranked:
            s = r["symbol"]
            if s in positions:
                continue
            q = quotes_today[s]
            p = float(q["price"])
            if r_state == "BEAR" and not (q["is_t0"] or q["category"] in {"银行防御", "有色黄金", "跨境美股", "跨境能源"}):
                continue

            is_dip_leader = (
                r["rank"] <= max(12, mom_top_n + 4)
                and float(r["mom_score"]) > 0
                and (q["ma60_dev_pct"] is None or q["ma60_dev_pct"] >= -2.0)
                and ((-2.5 <= q["ma10_dev_pct"] <= 0.8) or (-2.5 <= q["ma20_dev_pct"] <= 1.5))
                and -4.5 <= q["pct_chg"] <= 0.6
            )
            is_oversold_box = (
                q["pos_20d_pct"] <= 24.0
                and (((q.get("rsi6") or 50.0) <= 25.0) or ((q.get("rsi14") or 50.0) <= 32.0))
                and q["pct_chg"] >= -4.8
            )
            if not (is_dip_leader or is_oversold_box):
                continue
            if q["ma5_dev_pct"] > anti_chase_ma5 or q["ma20_dev_pct"] > anti_chase_ma20:
                blocked_anti_chase += 1
                continue

            cl = get_risk_cluster(etf_meta[s].get("category", ""), custom_clusters)
            reg_room = max(0.0, total_assets * regime["max_portfolio_ratio"] - cur_mv)
            cl_room = max(0.0, total_assets * max_cluster_ratio - cluster_mv.get(cl, 0.0))
            tier_ratio = float(r_cfg.get("tier_b_standard_ratio", 0.40)) if (r_state != "BEAR" and is_dip_leader) else float(r_cfg.get("tier_c_probe_ratio", 0.25))
            fill_p = p + slip
            one_lot = fill_p * lot_size
            cash_room = max(0.0, cash - min_cash_buf)
            budget = min(total_assets * min(max_single_ratio, tier_ratio), reg_room, cl_room, cash_room)
            if budget < one_lot and total_assets <= 1500.0 and r_state != "BEAR" and one_lot <= min(total_assets * max_single_ratio, reg_room, cl_room) and (cash - one_lot - _commission(one_lot, comm_rate, min_comm)) >= min_cash_buf:
                budget = one_lot
            qty = int((budget // one_lot) * lot_size)
            if qty < lot_size:
                if reg_room < one_lot:
                    blocked_regime_cap += 1
                elif cl_room < one_lot:
                    blocked_cluster_cap += 1
                else:
                    blocked_unaffordable += 1
                continue

            amt = fill_p * qty
            fee = _commission(amt, comm_rate, min_comm)
            if cash - amt - fee < min_cash_buf:
                blocked_unaffordable += 1
                continue

            atr_v = q.get("atr14_pct")
            sl_frac = min(max_sl_pct, max(min_sl_pct, float(atr_v) / 100.0 * atr_sl_mult)) if atr_v else 0.08
            positions[s] = {
                "total_qty": qty,
                "avail_qty": qty if etf_meta[s].get("is_t0") else 0,
                "locked_qty": 0 if etf_meta[s].get("is_t0") else qty,
                "avg_cost": (amt + fee) / qty,
                "peak_price": fill_p,
                "trailing_stop": None,
                "stop_loss": fill_p * (1.0 - sl_frac),
                "dip_adds": 0,
                "first_buy_bar": t,
                "buy_bar": t,
            }
            cash -= amt + fee
            cur_mv += amt
            cluster_mv[cl] = cluster_mv.get(cl, 0.0) + amt
            total_commission += fee
            total_buy_count += 1

        eq_end = cash + sum(pos["total_qty"] * quotes_today[s]["price"] for s, pos in positions.items())
        equity_curve.append(eq_end)

    # 计算绩效指标
    test_days = len(equity_curve)
    final_eq = equity_curve[-1] if equity_curve else cap
    total_ret_pct = (final_eq - cap) / cap * 100.0
    ann_ret_pct = ((final_eq / cap) ** (250.0 / max(1, test_days)) - 1.0) * 100.0 if final_eq > 0 else -100.0

    peak = cap
    max_dd_pct = 0.0
    daily_rets: List[float] = []
    prev_eq = cap
    for eq in equity_curve:
        if eq > peak:
            peak = eq
        dd = (eq - peak) / peak * 100.0 if peak > 0 else 0.0
        if dd < max_dd_pct:
            max_dd_pct = dd
        daily_rets.append((eq - prev_eq) / prev_eq if prev_eq > 0 else 0.0)
        prev_eq = eq

    mean_r = sum(daily_rets) / len(daily_rets) if daily_rets else 0.0
    var_r = sum((r - mean_r) ** 2 for r in daily_rets) / max(1, len(daily_rets) - 1)
    std_r = math.sqrt(var_r)
    sharpe = (mean_r / std_r * math.sqrt(250.0)) if std_r > 1e-9 else 0.0

    wins = [x for x in closed_trades if x["pnl"] > 0]
    losses = [x for x in closed_trades if x["pnl"] <= 0]
    win_rate = len(wins) / len(closed_trades) * 100.0 if closed_trades else 0.0
    avg_win = sum(x["pnl"] for x in wins) / len(wins) if wins else 0.0
    avg_loss = abs(sum(x["pnl"] for x in losses) / len(losses)) if losses else 0.0
    pf = (avg_win / avg_loss) if avg_loss > 1e-9 else (float("inf") if avg_win > 0 else 0.0)

    # 同期沪深 300 基准收益
    bm_ret_pct: Optional[float] = None
    if len(hs300_ref) >= idx_offset + n_bars and n_bars > warmup_bars:
        bm_start = hs300_ref[idx_offset + warmup_bars]
        bm_end = hs300_ref[idx_offset + n_bars - 1]
        if bm_start > 0:
            bm_ret_pct = (bm_end - bm_start) / bm_start * 100.0

    return {
        "ok": True,
        "initial_capital": round(cap, 2),
        "final_equity": round(final_eq, 2),
        "test_days": test_days,
        "symbols_count": len(valid_syms),
        "total_ret_pct": round(total_ret_pct, 2),
        "ann_ret_pct": round(ann_ret_pct, 2),
        "benchmark_hs300_pct": round(bm_ret_pct, 2) if bm_ret_pct is not None else None,
        "max_drawdown_pct": round(max_dd_pct, 2),
        "sharpe": round(sharpe, 2),
        "total_buys": total_buy_count,
        "closed_trades": len(closed_trades),
        "open_positions": len(positions),
        "win_rate_pct": round(win_rate, 1),
        "profit_loss_ratio": round(pf, 2) if math.isfinite(pf) else None,
        "total_commission": round(total_commission, 2),
        "commission_pct_of_cap": round(total_commission / cap * 100.0, 2),
        "blocked_unaffordable": blocked_unaffordable,
        "blocked_anti_chase": blocked_anti_chase,
        "blocked_cluster_cap": blocked_cluster_cap,
        "blocked_regime_cap": blocked_regime_cap,
        "regime_days": regime_days,
    }


def format_backtest_report(rep: Dict[str, Any]) -> str:
    if not rep.get("ok"):
        return f"[回测失败] {rep.get('error', '未知错误')}"
    bm_s = f"{rep['benchmark_hs300_pct']:+.2f}%" if rep.get("benchmark_hs300_pct") is not None else "N/A"
    alpha_s = (
        f"{rep['total_ret_pct'] - rep['benchmark_hs300_pct']:+.2f}%"
        if rep.get("benchmark_hs300_pct") is not None
        else "N/A"
    )
    pf_s = f"{rep['profit_loss_ratio']:.2f}" if rep.get("profit_loss_ratio") is not None else "∞"
    rd = rep["regime_days"]
    lines = [
        "============================================================",
        "  📊 Project Rocket-Meow v5.2 确定性量化回测报告",
        "============================================================",
        f"  样本规模: {rep['symbols_count']} 只 ETF | 回测区间: {rep['test_days']} 个交易日",
        f"  初始本金: {rep['initial_capital']:.2f} RMB → 期末净值: {rep['final_equity']:.2f} RMB",
        f"  总收益率: {rep['total_ret_pct']:+.2f}% | 年化(折算): {rep['ann_ret_pct']:+.2f}%",
        f"  沪深300基准: {bm_s} | 相对超额 Alpha: {alpha_s}",
        f"  最大回撤: {rep['max_drawdown_pct']:.2f}% | 夏普比率: {rep['sharpe']:.2f}",
        "------------------------------------------------------------",
        f"  买入次数: {rep['total_buys']} | 已平仓: {rep['closed_trades']} 笔 | 期末持仓: {rep['open_positions']} 只",
        f"  平仓胜率: {rep['win_rate_pct']:.1f}% | 盈亏比: {pf_s}",
        f"  累计佣金: {rep['total_commission']:.2f} RMB (占本金 {rep['commission_pct_of_cap']:.2f}%)",
        "------------------------------------------------------------",
        f"  风控拦截统计: 买不起1手={rep['blocked_unaffordable']} 次 | 防追高={rep['blocked_anti_chase']} 次 | "
        f"风险簇上限={rep['blocked_cluster_cap']} 次 | 大盘仓位帽={rep['blocked_regime_cap']} 次",
        f"  大盘状态分布: BULL={rd.get('BULL', 0)}天 | RANGE={rd.get('RANGE', 0)}天 | BEAR={rd.get('BEAR', 0)}天",
        "------------------------------------------------------------",
    ]
    # 诊断提示
    if rep["test_days"] < 120:
        lines.append("  💡 诊断: 当前样本不足半年，统计显著性有限；建议联网执行 `python backtest.py --fetch-days 500` 检验完整牛熊周期。")
    if rep["blocked_unaffordable"] > 5:
        lines.append(f"  💡 诊断: 存在 {rep['blocked_unaffordable']} 次因 1 手门槛被拦截，小资金环境下可重点关注单价 ≤ 1.0 元的低价核心 ETF。")
    lines.append("============================================================")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Rocket-Meow v5.2 Backtester")
    parser.add_argument("--config", type=str, default=str(BASE_DIR / "config" / "settings.yaml"))
    parser.add_argument("--capital", type=float, default=None, help="初始本金（默认取 settings.yaml）")
    parser.add_argument("--fetch-days", type=int, default=0, help="在线拉取日线天数（0=仅离线缓存）")
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    rep = run_backtest(cfg, BASE_DIR, initial_capital=args.capital, fetch_days=args.fetch_days)
    print(format_backtest_report(rep))


if __name__ == "__main__":
    main()
