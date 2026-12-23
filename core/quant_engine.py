"""Module 1.2: 量化核心引擎 v5.0 (横截面动量质量评分 + RSRS 大盘状态机 + 风险簇与跨境公允估值).

纯确定性数学计算（零外部依赖、零 Token 消耗、可单元测试）：
1. 横截面动量质量评分：对 28 只自选 ETF 近 20 日对数收盘价做 OLS 回归，计算 `年化斜率 × R²`，
   过滤锯齿假突破，输出全池 1~28 实时排位与相对沪深300超额强度；
2. 程序化大盘状态机（Market Regime Filter）：基于沪深300/创业板指历史日线计算右偏 RSRS 标准分 +
   MA20/MA60 均线趋势 + 两市广度，确定性输出 BULL(进攻) / RANGE(震荡) / BEAR(防御) 与总仓位硬上限；
3. 跨境 ETF 公允估值偏差：结合隔夜/实时外盘与离岸人民币汇率估算理论涨跌幅及盘面折溢价窗口；
4. 宏观风险簇映射：将 28 只 ETF 归入 5 大风险簇，供风控铁闸强制限制单一板块暴露。
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple


DEFAULT_CATEGORY_CLUSTERS: Dict[str, str] = {
    "芯片半导体": "泛科技成长",
    "人工智能": "泛科技成长",
    "机器人": "泛科技成长",
    "通信算力": "泛科技成长",
    "消费电子": "泛科技成长",
    "商业航天": "泛科技成长",
    "传媒游戏": "泛科技成长",
    "新能源": "新能源制造",
    "电力电网": "新能源制造",
    "港股医药": "医药消费",
    "医药创新药": "医药消费",
    "跨境科技": "跨境资源外盘",
    "跨境美股": "跨境资源外盘",
    "跨境能源": "跨境资源外盘",
    "有色黄金": "跨境资源外盘",
    "银行防御": "红利防御",
    "宽基指数": "宽基综合",
}

# 跨境 ETF 公允估值代理模型（精确区分复利叠加/加权/近似降级，降低错配误报）
# 结构: sym -> {"mode": "compound"|"weighted"|"prefer", "proxies": [(code, weight)], "fx_mult": float, "label": str, "is_approx": bool}
CROSS_BORDER_PROXIES: Dict[str, Dict[str, Any]] = {
    "513300": {"mode": "compound", "proxies": [("usIXIC", 1.0), ("hf_NQ", 1.0)], "fx_mult": 1.0, "label": "纳指复利+汇率", "is_approx": False},
    "513350": {"mode": "weighted", "proxies": [("hf_CL", 0.65), ("usINX", 0.35)], "fx_mult": 1.0, "label": "原油/标普+汇率", "is_approx": False},
    "513050": {"mode": "weighted", "proxies": [("hkHSTECH", 1.0)], "fx_mult": 0.0, "label": "恒生科技", "is_approx": False},
    "159015": {"mode": "weighted", "proxies": [("hkHSTECH", 1.0)], "fx_mult": 0.0, "label": "恒生科技", "is_approx": False},
    "159366": {"mode": "prefer", "proxies": [("hkHSHCI", 1.0), ("hkHSI", 1.0)], "fx_mult": 0.0, "label": "恒生医疗/恒指", "is_approx": False},
    "513700": {"mode": "prefer", "proxies": [("hkHSHCI", 1.0), ("hkHSI", 1.0)], "fx_mult": 0.0, "label": "恒生医疗/恒指", "is_approx": False},
    "513310": {"mode": "weighted", "proxies": [("usIXIC", 0.5), ("hkHSTECH", 0.5)], "fx_mult": 0.5, "label": "美港科技近似", "is_approx": True},
}


def get_risk_cluster(category: str, custom_map: Optional[Dict[str, str]] = None) -> str:
    """将 ETF 细分类目映射到宏观风险簇。"""
    cat = str(category or "其他").strip()
    if custom_map and cat in custom_map:
        return str(custom_map[cat])
    return DEFAULT_CATEGORY_CLUSTERS.get(cat, "其他")


def _ols_slope_r2(xs: List[float], ys: List[float]) -> Optional[Tuple[float, float]]:
    """纯 Python OLS 一元线性回归，返回 (slope, r2)。"""
    n = len(xs)
    if n < 3 or n != len(ys):
        return None
    mean_x = sum(xs) / n
    mean_y = sum(ys) / n
    sxx = 0.0
    syy = 0.0
    sxy = 0.0
    for x, y in zip(xs, ys):
        dx = x - mean_x
        dy = y - mean_y
        sxx += dx * dx
        syy += dy * dy
        sxy += dx * dy
    if sxx <= 1e-12:
        return None
    slope = sxy / sxx
    if syy <= 1e-12:
        return slope, 0.0
    r2 = (sxy * sxy) / (sxx * syy)
    r2 = max(0.0, min(1.0, r2))
    return slope, r2


def calc_momentum_quality(
    closes: List[float],
    window: int = 20,
    benchmark_closes: Optional[List[float]] = None,
) -> Optional[Dict[str, Any]]:
    """计算单只 ETF 的 OLS 动量质量分 = 年化斜率(%) × R²，以及 5/20 日收益率与相对强弱。"""
    clean = [float(c) for c in closes if c is not None and float(c) > 0]
    if len(clean) < max(10, window // 2):
        return None
    seg = clean[-window:] if len(clean) >= window else clean
    xs = [float(i) for i in range(len(seg))]
    ys = [math.log(p) for p in seg]
    ols = _ols_slope_r2(xs, ys)
    if ols is None:
        return None
    slope, r2 = ols
    # 限制极端指数爆炸，年化按 250 交易日折算
    ann_exp = max(-4.0, min(2.0, slope * 250.0))
    ann_ret_pct = (math.exp(ann_exp) - 1.0) * 100.0
    ann_ret_pct = max(-98.0, min(400.0, ann_ret_pct))
    score = ann_ret_pct * r2

    ret_5d = ((clean[-1] - clean[-6]) / clean[-6] * 100.0) if len(clean) >= 6 else 0.0
    ret_20d = ((clean[-1] - clean[-min(len(clean), window + 1)]) / clean[-min(len(clean), window + 1)] * 100.0)

    rs_20d: Optional[float] = None
    if benchmark_closes:
        b_clean = [float(c) for c in benchmark_closes if c is not None and float(c) > 0]
        if len(b_clean) >= min(len(clean), window + 1):
            b_idx = min(len(b_clean), window + 1)
            b_ret_20d = (b_clean[-1] - b_clean[-b_idx]) / b_clean[-b_idx] * 100.0
            rs_20d = round(ret_20d - b_ret_20d, 2)

    return {
        "mom_score": round(score, 2),
        "mom_r2": round(r2, 3),
        "mom_ann_pct": round(ann_ret_pct, 1),
        "ret_5d_pct": round(ret_5d, 2),
        "ret_20d_pct": round(ret_20d, 2),
        "rs_20d_pct": rs_20d,
    }


def calc_rsrs_right_skewed(
    highs: List[float],
    lows: List[float],
    n: int = 18,
    m: int = 250,
) -> Optional[Dict[str, Any]]:
    """计算光大证券经典右偏 RSRS 标准分：rolling_n(high~low) -> Z-Score(m) × R² × beta。"""
    length = min(len(highs), len(lows))
    if length < n + 20:
        return None
    h_seq = [float(x) for x in highs[-length:]]
    l_seq = [float(x) for x in lows[-length:]]

    start_idx = max(n, length - m)
    betas: List[float] = []
    r2s: List[float] = []
    for end in range(start_idx, length + 1):
        sub_l = l_seq[end - n : end]
        sub_h = h_seq[end - n : end]
        res = _ols_slope_r2(sub_l, sub_h)
        if res is not None:
            betas.append(res[0])
            r2s.append(res[1])

    if len(betas) < 20:
        return None

    mean_b = sum(betas) / len(betas)
    var_b = sum((b - mean_b) ** 2 for b in betas) / max(1, len(betas) - 1)
    std_b = math.sqrt(var_b)
    if std_b <= 1e-8:
        return None

    last_beta = betas[-1]
    last_r2 = r2s[-1]
    z_score = (last_beta - mean_b) / std_b
    clamped_beta = max(0.3, min(2.0, last_beta))
    right_skewed = z_score * last_r2 * clamped_beta

    return {
        "rsrs_score": round(right_skewed, 3),
        "rsrs_z": round(z_score, 3),
        "rsrs_r2": round(last_r2, 3),
        "rsrs_beta": round(last_beta, 3),
        "samples": len(betas),
    }


def _calc_index_trend(
    hist_entry: Optional[Dict[str, Any]],
    live_price: Optional[float] = None,
    live_high: Optional[float] = None,
    live_low: Optional[float] = None,
    rsrs_n: int = 18,
    rsrs_m: int = 250,
    include_live_in_rsrs: bool = False,
) -> Dict[str, Any]:
    """合成单个大盘指数的实时 MA20/MA60 偏离度、MA20 方向与 RSRS。
    为防止早盘残缺 K 线（振幅极窄）拉偏 RSRS 斜率，默认仅用已收盘完整日线算 RSRS，
    仅当 include_live_in_rsrs=True（如 14:00 尾盘区间已成型）时才追加当日实时高低价。
    """
    if not hist_entry or not hist_entry.get("closes"):
        return {}
    closes = [float(x) for x in hist_entry["closes"] if x is not None and float(x) > 0]
    highs = [float(x) for x in hist_entry.get("highs", []) if x is not None and float(x) > 0]
    lows = [float(x) for x in hist_entry.get("lows", []) if x is not None and float(x) > 0]
    if live_price and live_price > 0:
        closes.append(float(live_price))
        if include_live_in_rsrs and highs and lows and len(highs) == len(lows):
            highs.append(float(live_high or live_price))
            lows.append(float(live_low or live_price))

    if len(closes) < 20:
        return {}
    cur = closes[-1]
    ma20 = sum(closes[-20:]) / 20.0
    ma20_prev = sum(closes[-25:-5]) / 20.0 if len(closes) >= 25 else ma20
    ma60 = (sum(closes[-60:]) / 60.0) if len(closes) >= 60 else None
    ma20_dev = round((cur - ma20) / ma20 * 100.0, 2) if ma20 > 0 else None
    ma60_dev = round((cur - ma60) / ma60 * 100.0, 2) if (ma60 and ma60 > 0) else None
    rsrs = calc_rsrs_right_skewed(highs, lows, n=rsrs_n, m=rsrs_m) if (len(highs) == len(lows) and len(highs) >= rsrs_n + 20) else None
    return {
        "price": round(cur, 2),
        "ma20": round(ma20, 2),
        "ma60": round(ma60, 2) if ma60 else None,
        "ma20_dev_pct": ma20_dev,
        "ma60_dev_pct": ma60_dev,
        "above_ma20": cur >= ma20,
        "above_ma60": (cur >= ma60) if ma60 else None,
        "ma20_slope_up": ma20 >= ma20_prev,
        "rsrs": rsrs,
        "closes": closes,
    }


class QuantEngine:
    """Rocket-Meow v5.0 量化内核：横截面动量排位 + 大盘状态机 + 跨境公允估值 + 风险簇控制。"""

    def __init__(self, config: Dict[str, Any]) -> None:
        self.config = config
        q_cfg = config.get("quant", {})
        self.mom_window: int = int(q_cfg.get("momentum_window_days", 20))
        self.rsrs_n: int = int(q_cfg.get("rsrs_window_n", 18))
        self.rsrs_m: int = int(q_cfg.get("rsrs_norm_window_m", 250))
        self.bull_rsrs_thr: float = float(q_cfg.get("bull_rsrs_threshold", 0.5))
        self.bear_rsrs_thr: float = float(q_cfg.get("bear_rsrs_threshold", -0.5))

        caps = q_cfg.get("regime_max_exposure", {})
        self.regime_caps: Dict[str, float] = {
            "BULL": float(caps.get("BULL", 0.90)),
            "RANGE": float(caps.get("RANGE", 0.60)),
            "BEAR": float(caps.get("BEAR", 0.25)),
        }
        self.max_cluster_ratio: float = float(q_cfg.get("max_risk_cluster_ratio", 0.60))
        self.custom_clusters: Dict[str, str] = dict(q_cfg.get("risk_clusters") or {})

    def evaluate_market_regime(
        self,
        index_hist: Dict[str, Any],
        live_indices: List[Dict[str, Any]],
        market_breadth: Optional[Dict[str, Any]] = None,
        elapsed_minutes: int = 240,
    ) -> Dict[str, Any]:
        """程序化大盘三态状态机：BULL(进攻) / RANGE(震荡) / BEAR(防御)。"""
        live_map = {str(i.get("symbol", "")): i for i in (live_indices or [])}
        # 仅在尾盘（已开盘 >= 180 分钟，即约 14:00 后）将当日高低价纳入 RSRS，避开早盘残缺 K 线污染
        include_live_rsrs = int(elapsed_minutes) >= 180

        def _live_p(sym: str) -> Tuple[Optional[float], Optional[float], Optional[float]]:
            item = live_map.get(sym)
            if not item:
                return None, None, None
            p = item.get("price")
            return (
                float(p) if p else None,
                float(item.get("high") or p) if p else None,
                float(item.get("low") or p) if p else None,
            )

        hs300_t = _calc_index_trend(
            index_hist.get("000300"), *_live_p("000300"),
            rsrs_n=self.rsrs_n, rsrs_m=self.rsrs_m, include_live_in_rsrs=include_live_rsrs,
        )
        cyb_t = _calc_index_trend(
            index_hist.get("399006"), *_live_p("399006"),
            rsrs_n=self.rsrs_n, rsrs_m=self.rsrs_m, include_live_in_rsrs=include_live_rsrs,
        )
        zz1000_t = _calc_index_trend(
            index_hist.get("000852"), *_live_p("000852"),
            rsrs_n=self.rsrs_n, rsrs_m=self.rsrs_m, include_live_in_rsrs=include_live_rsrs,
        )

        hs300_rsrs = (hs300_t.get("rsrs") or {}).get("rsrs_score")
        cyb_rsrs = (cyb_t.get("rsrs") or {}).get("rsrs_score")
        above_ma20 = hs300_t.get("above_ma20")
        above_ma60 = hs300_t.get("above_ma60")
        ma20_up = bool(hs300_t.get("ma20_slope_up", False))
        breadth_up = (market_breadth or {}).get("up_ratio_pct")
        breadth_val = float(breadth_up) if breadth_up is not None else None

        crash_idx = [
            f"{i['name']}{float(i.get('pct_chg', 0.0)):+.2f}%"
            for i in (live_indices or [])
            if i.get("symbol") in {"000300", "399006", "000852"} and float(i.get("pct_chg", 0.0)) <= -1.8
        ]

        reasons: List[str] = []
        state = "RANGE"

        # 1) 防御态（BEAR）判定：RSRS 跌破下阈且失守 MA20 / 双均线空头 / 系统性冰点大跌
        is_bear_rsrs = hs300_rsrs is not None and hs300_rsrs < self.bear_rsrs_thr and (above_ma20 is False)
        is_bear_ma = (above_ma20 is False) and (above_ma60 is False) and (hs300_rsrs is None or hs300_rsrs < 0.05)
        is_bear_crash = bool(crash_idx) and (breadth_val is not None and breadth_val < 22.0)

        # 2) 进攻态（BULL）判定：RSRS 突破上阈且站稳 MA20，或均线多头且广度健康
        is_bull_rsrs = hs300_rsrs is not None and hs300_rsrs > self.bull_rsrs_thr and (above_ma20 is True)
        is_bull_ma = (
            (above_ma20 is True)
            and (above_ma60 is True)
            and ma20_up
            and (hs300_rsrs is None or hs300_rsrs >= 0.15)
            and (breadth_val is None or breadth_val >= 45.0)
            and not crash_idx
        )

        if is_bear_rsrs or is_bear_ma or is_bear_crash:
            state = "BEAR"
            if is_bear_rsrs:
                reasons.append(f"沪深300 RSRS={hs300_rsrs:+.2f}<{self.bear_rsrs_thr:+.1f}且失守MA20")
            if is_bear_ma:
                reasons.append("沪深300位于MA20/MA60双均线下方")
            if is_bear_crash:
                reasons.append(f"盘中急挫({','.join(crash_idx)})且两市上涨占比仅{breadth_val:.0f}%")
        elif is_bull_rsrs or is_bull_ma:
            state = "BULL"
            if is_bull_rsrs:
                reasons.append(f"沪深300 RSRS={hs300_rsrs:+.2f}>{self.bull_rsrs_thr:+.1f}且站稳MA20")
            elif is_bull_ma:
                reasons.append("沪深300站稳MA20/MA60且趋势向上")
            if cyb_t.get("above_ma20"):
                reasons.append("创业板指同步站上MA20")
        else:
            state = "RANGE"
            if hs300_rsrs is not None:
                reasons.append(f"沪深300 RSRS={hs300_rsrs:+.2f}处于震荡区间")
            elif above_ma20 is not None:
                reasons.append("沪深300均线交织震荡")
            else:
                reasons.append("大盘历史缓存尚在积累，默认按震荡市审慎风控")
            if crash_idx:
                reasons.append(f"盘中波动加大({','.join(crash_idx)})")

        meta_map = {
            "BULL": ("🟢进攻(BULL)", "A_SNIPER", "允许右侧突破与动量主线轮动"),
            "RANGE": ("🟡震荡(RANGE)", "B_STANDARD", "偏重回踩支撑低吸与高R²主线，忌追高"),
            "BEAR": ("🔴防御(BEAR)", "C_PROBE", "严控A股新开仓，仅允许强势T+0跨境/防御标的轻仓试探"),
        }
        label, max_tier, policy = meta_map[state]
        max_exp = self.regime_caps.get(state, 0.60)

        rsrs_s = f"{hs300_rsrs:+.2f}" if hs300_rsrs is not None else "N/A"
        cyb_rsrs_s = f"{cyb_rsrs:+.2f}" if cyb_rsrs is not None else "N/A"
        m20_s = f"{hs300_t['ma20_dev_pct']:+.2f}%" if hs300_t.get("ma20_dev_pct") is not None else "N/A"
        m60_s = f"{hs300_t['ma60_dev_pct']:+.2f}%" if hs300_t.get("ma60_dev_pct") is not None else "N/A"
        zz_m20_s = f"{zz1000_t['ma20_dev_pct']:+.2f}%" if zz1000_t.get("ma20_dev_pct") is not None else "N/A"
        reason_s = "；".join(reasons)

        md = (
            f"- **大盘状态机**: `{label}` | 总仓位硬上限 `{int(max_exp * 100)}%` | 最高单笔档位 `{max_tier}`\n"
            f"- **量化择时指标**: 沪深300 RSRS=`{rsrs_s}` (MA20偏`{m20_s}`, MA60偏`{m60_s}`) | "
            f"创业板RSRS=`{cyb_rsrs_s}` | 中证1000 MA20偏`{zz_m20_s}`\n"
            f"- **状态定调**: {reason_s} → {policy}"
        )

        return {
            "state": state,
            "label": label,
            "max_portfolio_ratio": max_exp,
            "max_allowed_tier": max_tier,
            "policy": policy,
            "reason": reason_s,
            "hs300_rsrs": hs300_rsrs,
            "cyb_rsrs": cyb_rsrs,
            "hs300_ma20_dev_pct": hs300_t.get("ma20_dev_pct"),
            "hs300_ma60_dev_pct": hs300_t.get("ma60_dev_pct"),
            "hs300_closes": hs300_t.get("closes", []),
            "breadth_up_ratio_pct": breadth_val,
            "markdown": md,
        }

    def enrich_quotes_with_quant(
        self,
        quotes: Dict[str, Dict[str, Any]],
        hist_symbols: Dict[str, Any],
        global_markets: Optional[Dict[str, Any]] = None,
        share_flows: Optional[Dict[str, Dict[str, Any]]] = None,
        hs300_closes: Optional[List[float]] = None,
    ) -> List[Dict[str, Any]]:
        """为全部 28 只 ETF 实时快照注入：OLS动量质量分、横截面排位、风险簇、份额资金流与跨境公允估值偏差。"""
        share_flows = share_flows or {}
        global_map: Dict[str, float] = {}
        for item in (global_markets or {}).get("items", []):
            code = str(item.get("code", ""))
            pct = item.get("pct_chg")
            if code and pct is not None:
                global_map[code] = float(pct)

        fx_pct = global_map.get("fx_susdcnh", 0.0)
        scored_items: List[Tuple[str, float]] = []

        for sym, q in quotes.items():
            q["risk_cluster"] = get_risk_cluster(q.get("category", ""), self.custom_clusters)
            q["lot_cost_yuan"] = round(float(q.get("price") or 0.0) * 100.0, 2)

            # 1. 横截面 OLS 动量质量评分
            h = hist_symbols.get(sym)
            mom = None
            if h and h.get("closes") and q.get("price"):
                series = list(h["closes"]) + [float(q["price"])]
                mom = calc_momentum_quality(series, window=self.mom_window, benchmark_closes=hs300_closes)

            if mom:
                q["mom_score"] = mom["mom_score"]
                q["mom_r2"] = mom["mom_r2"]
                q["mom_ann_pct"] = mom["mom_ann_pct"]
                q["ret_5d_pct"] = mom["ret_5d_pct"]
                q["ret_20d_pct"] = mom["ret_20d_pct"]
                q["rs_20d_pct"] = mom["rs_20d_pct"]
                scored_items.append((sym, float(mom["mom_score"])))
            else:
                q["mom_score"] = None
                q["mom_r2"] = None
                q["mom_ann_pct"] = None
                q["ret_5d_pct"] = None
                q["ret_20d_pct"] = None
                q["rs_20d_pct"] = None

            # 2. ETF 份额资金流因子（优先多日份额变化，首日未满时用东财主力净流入占比兜底标注）
            sf = share_flows.get(sym)
            q["main_inflow_pct"] = sf.get("main_inflow_pct") if sf else None
            q["main_inflow_wan"] = sf.get("main_inflow_wan") if sf else None
            if sf and sf.get("chg_5d_pct") is not None:
                chg_3d = sf.get("chg_3d_pct")
                chg_5d = float(sf["chg_5d_pct"])
                ret5 = q.get("ret_5d_pct")
                flow_tag = "平稳"
                if chg_5d >= 3.0 and (ret5 is None or ret5 >= 0.5):
                    flow_tag = "主力吸筹"
                elif chg_5d >= 3.0 and (ret5 is not None and ret5 <= -1.0):
                    flow_tag = "越跌越买"
                elif chg_5d <= -3.0 and (ret5 is not None and ret5 >= 1.5):
                    flow_tag = "背离派发"
                elif chg_5d <= -3.0:
                    flow_tag = "资金流出"
                q["share_chg_3d_pct"] = round(float(chg_3d), 2) if chg_3d is not None else None
                q["share_chg_5d_pct"] = round(chg_5d, 2)
                q["share_flow_tag"] = flow_tag
            elif sf and sf.get("main_inflow_pct") is not None:
                mp = float(sf["main_inflow_pct"])
                pct_now = float(q.get("pct_chg", 0.0))
                flow_tag = "平稳"
                if mp >= 6.0 and pct_now >= 0.0:
                    flow_tag = "主力流入"
                elif mp >= 6.0 and pct_now < 0.0:
                    flow_tag = "低位吸筹"
                elif mp <= -6.0 and pct_now >= 0.8:
                    flow_tag = "背离派发"
                elif mp <= -6.0:
                    flow_tag = "主力流出"
                q["share_chg_3d_pct"] = None
                q["share_chg_5d_pct"] = None
                q["share_flow_tag"] = flow_tag
            else:
                q["share_chg_3d_pct"] = None
                q["share_chg_5d_pct"] = None
                q["share_flow_tag"] = "-"

            # 3. 跨境 ETF 隔夜/实时公允估值偏差（区分复利叠加/首选降级/加权近似）
            q["fair_est_pct"] = None
            q["fair_gap_pct"] = None
            q["fair_proxy_label"] = ""
            q["fair_is_approx"] = False
            if q.get("is_cross_border") and sym in CROSS_BORDER_PROXIES:
                spec = CROSS_BORDER_PROXIES[sym]
                mode = str(spec.get("mode", "weighted"))
                proxy_weights: List[Tuple[str, float]] = list(spec.get("proxies", []))
                fx_mult = float(spec.get("fx_mult", 0.0))
                proxy_label = str(spec.get("label", ""))
                is_approx = bool(spec.get("is_approx", False))

                fair_base: Optional[float] = None
                if mode == "compound":
                    # 跨时区复利叠加（如隔夜美股现货 × 今日亚盘期货），不再误用 0.7/0.3 丢掉 30% 隔夜涨跌
                    prod = 1.0
                    hits = 0
                    for gcode, _ in proxy_weights:
                        if gcode in global_map:
                            prod *= 1.0 + global_map[gcode] / 100.0
                            hits += 1
                    if hits > 0:
                        fair_base = (prod - 1.0) * 100.0
                elif mode == "prefer":
                    for i_p, (gcode, _) in enumerate(proxy_weights):
                        if gcode in global_map:
                            fair_base = global_map[gcode]
                            if i_p > 0:
                                is_approx = True
                                proxy_label = f"{gcode}近似"
                            break
                else:
                    w_sum = 0.0
                    est = 0.0
                    for gcode, w in proxy_weights:
                        if gcode in global_map:
                            est += global_map[gcode] * w
                            w_sum += w
                    if w_sum > 0:
                        fair_base = est / w_sum

                if fair_base is not None:
                    fair_pct = fair_base + fx_pct * fx_mult
                    actual_pct = float(q.get("pct_chg", 0.0))
                    gap = actual_pct - fair_pct
                    q["fair_est_pct"] = round(fair_pct, 2)
                    q["fair_gap_pct"] = round(gap, 2)
                    q["fair_proxy_label"] = proxy_label
                    q["fair_is_approx"] = is_approx

        # 4. 写入全池横截面排位 (1 = 最强)
        scored_items.sort(key=lambda x: x[1], reverse=True)
        total_ranked = len(scored_items)
        ranked_list: List[Dict[str, Any]] = []
        for idx, (sym, score) in enumerate(scored_items, start=1):
            q = quotes[sym]
            q["mom_rank"] = idx
            q["mom_total"] = total_ranked
            ranked_list.append(
                {
                    "rank": idx,
                    "symbol": sym,
                    "name": q["name"],
                    "category": q["category"],
                    "risk_cluster": q["risk_cluster"],
                    "mom_score": score,
                    "mom_r2": q["mom_r2"],
                    "ret_20d_pct": q["ret_20d_pct"],
                    "pct_chg": q["pct_chg"],
                    "share_flow_tag": q["share_flow_tag"],
                    "share_chg_5d_pct": q["share_chg_5d_pct"],
                }
            )
        for sym, q in quotes.items():
            if "mom_rank" not in q:
                q["mom_rank"] = None
                q["mom_total"] = total_ranked

        return ranked_list

    @staticmethod
    def format_quant_board(
        regime: Dict[str, Any],
        ranked_list: List[Dict[str, Any]],
        quotes: Dict[str, Dict[str, Any]],
    ) -> str:
        """格式化量化大盘状态机 + 28只ETF动量排位 Top6 / Bot4 + 份额与跨境偏差亮点（供 Prompt 与战报使用）。"""
        lines = [regime.get("markdown", "- 大盘状态机: N/A")]
        if ranked_list:
            top6 = "、".join(
                f"#{x['rank']}{x['name']}({x['symbol']},分{x['mom_score']:+.0f}/R²={x['mom_r2']:.2f})"
                for x in ranked_list[:6]
            )
            bot4 = "、".join(
                f"#{x['rank']}{x['name']}({x['mom_score']:+.0f})"
                for x in ranked_list[-4:][::-1]
            )
            lines.append(f"- **20日动量质量 Top6 (斜率×R²)**: {top6}")
            lines.append(f"- **20日动量末位 Bot4 (弱势避雷)**: {bot4}")

        flow_notes = []
        for q in quotes.values():
            tag = q.get("share_flow_tag")
            chg5 = q.get("share_chg_5d_pct")
            mp = q.get("main_inflow_pct")
            if tag in {"主力吸筹", "越跌越买", "背离派发"} and chg5 is not None:
                flow_notes.append(f"{q['name']}({tag},5日份额{chg5:+.1f}%)")
            elif tag in {"主力流入", "低位吸筹", "背离派发", "主力流出"} and mp is not None:
                flow_notes.append(f"{q['name']}({tag},主力占比{mp:+.1f}%)")
        if flow_notes:
            lines.append(f"- **ETF 份额/主力资金流异动**: {'、'.join(flow_notes[:6])}")

        cb_notes = []
        for q in quotes.values():
            gap = q.get("fair_gap_pct")
            est = q.get("fair_est_pct")
            min_gap = 2.0 if q.get("fair_is_approx") else 1.0
            if gap is not None and est is not None and abs(gap) >= min_gap:
                hint = "偏热防回落" if gap > 0 else "相对折价关注"
                approx_s = "·近似" if q.get("fair_is_approx") else ""
                cb_notes.append(
                    f"{q['name']}(估{est:+.1f}% vs 实{q['pct_chg']:+.1f}%, 偏{gap:+.1f}%·{hint}{approx_s})"
                )
        if cb_notes:
            lines.append(f"- **跨境公允估值偏差**: {'、'.join(cb_notes[:4])}")

        return "\n".join(lines)
