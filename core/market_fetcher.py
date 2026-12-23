"""Module 1: 快慢分离双源行情引擎 + 大盘温度计 + 增量新闻抓取器 (v3.0)。

核心设计：
1. 高频轻量实时行情（供 2 分钟循环使用）：
   - 主源：腾讯财经批量实时接口 (qt.gtimg.cn)，单次 HTTP 请求拉取 4 大指数 + 全部 28 只自选 ETF，毫秒级响应、几乎无限流；
   - 兜底：新浪财经批量实时接口 (hq.sinajs.cn)。
2. 每日盘前历史 K 线缓存 (data/hist_cache.json)：
   - 主源：腾讯前复权日 K 接口 (web.ifzq.gtimg.cn)；兜底：AKShare fund_etf_hist_em；
   - 盘中每 2 分钟用最新实时价动态合成 MA5/MA20 偏离度、RSI(14)、20 日区间位置、实时量比与 2 分钟短时涨速。
3. 跨境 T+0 ETF 实时 IOPV 溢价率（带缓存与显式 MISSING 标注，防止盲猜）。
4. 增量新闻引擎 (data/seen_news.json)：
   - 仅在准备推送前抓取财联社实时电报 + 东方财富标的资讯，按每只 ETF 的行业关键词匹配并严格去重，
     确保每次只分析“新发生”的相关新闻。
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import requests

try:
    import akshare as ak
except ImportError:  # pragma: no cover
    ak = None  # type: ignore[assignment]

from core.quant_engine import QuantEngine

logger = logging.getLogger(__name__)

MAJOR_INDICES: List[Tuple[str, str, str]] = [
    ("sh000001", "000001", "上证指数"),
    ("sz399001", "399001", "深证成指"),
    ("sz399006", "399006", "创业板指"),
    ("sh000300", "000300", "沪深300"),
    ("sh000688", "000688", "科创50"),
    ("sh000852", "000852", "中证1000"),
]

REGIME_INDICES: List[Tuple[str, str, str]] = [
    ("sh000300", "000300", "沪深300"),
    ("sz399006", "399006", "创业板指"),
    ("sh000852", "000852", "中证1000"),
]


def _match_keyword(keyword: str, raw_lower: str) -> bool:
    """精确关键词匹配：中文按子串，短 ASCII 英文词（如 ai/cpo/fda/lpr）强制词边界，防止 daily/gain 误中 ai。"""
    kw = (keyword or "").strip().lower()
    if not kw:
        return False
    text_l = (raw_lower or "").lower()
    if kw.isascii():
        return re.search(rf"(?<![a-z0-9]){re.escape(kw)}(?![a-z0-9])", text_l) is not None
    return kw in text_l


def _news_matches_etf(sym: str, meta: Dict[str, Any], raw_lower: str) -> bool:
    """结合正向关键词与负向排除词匹配新闻，降低「苹果期货/海外央行」等误匹配噪音。"""
    name_l = str(meta.get("name", sym)).lower()
    if sym in raw_lower or (name_l and name_l in raw_lower):
        return True
    category = str(meta.get("category", ""))
    if category == "消费电子" and any(neg in raw_lower for neg in ("苹果期货", "苹果主力", "苹果现货", "红枣", "生猪")):
        return False
    if (
        category == "银行防御"
        and any(neg in raw_lower for neg in ("欧洲央行", "日本央行", "美联储降息", "英国央行", "澳联储"))
        and not any(pos in raw_lower for pos in ("中国央行", "人民银行", "lpr", "降准", "五大行", "国有行"))
    ):
        return False
    keywords = [str(k).lower() for k in meta.get("keywords", []) if k]
    return any(_match_keyword(kw, raw_lower) for kw in keywords)


def count_trading_days_between(
    start_date_str: str,
    end_date: Optional[datetime] = None,
    trade_dates: Optional[set[str]] = None,
) -> int:
    """计算 (start_date, end_date] 之间的交易日数；优先使用缓存交易日历，否则跳过周末。"""
    if not start_date_str:
        return 0
    try:
        start_d = datetime.strptime(str(start_date_str)[:10], "%Y-%m-%d").date()
    except ValueError:
        return 0
    end_d = (end_date or datetime.now()).date()
    if end_d <= start_d:
        return 0
    use_cal = False
    if trade_dates:
        s_str = start_d.strftime("%Y-%m-%d")
        e_str = end_d.strftime("%Y-%m-%d")
        cal_min = min(trade_dates)
        cal_max = max(trade_dates)
        if cal_min <= s_str and e_str <= cal_max:
            use_cal = True
    count = 0
    cur = start_d + timedelta(days=1)
    while cur <= end_d:
        if use_cal and trade_dates is not None:
            if cur.strftime("%Y-%m-%d") in trade_dates:
                count += 1
        elif cur.weekday() < 5:
            count += 1
        cur += timedelta(days=1)
    return count


def _calc_ema(values: List[float], period: int) -> List[float]:
    if not values:
        return []
    k = 2.0 / (period + 1.0)
    ema_vals = [values[0]]
    for v in values[1:]:
        ema_vals.append(v * k + ema_vals[-1] * (1.0 - k))
    return ema_vals


def _calc_macd(closes: List[float]) -> Optional[Dict[str, Any]]:
    if len(closes) < 28:
        return None
    ema12 = _calc_ema(closes, 12)
    ema26 = _calc_ema(closes, 26)
    dif_series = [a - b for a, b in zip(ema12, ema26)]
    dea_series = _calc_ema(dif_series, 9)
    hist_series = [(d - e) * 2.0 for d, e in zip(dif_series, dea_series)]
    dif, dea, hist = dif_series[-1], dea_series[-1], hist_series[-1]
    prev_hist = hist_series[-2] if len(hist_series) >= 2 else hist
    if dif > dea and (len(dif_series) >= 2 and dif_series[-2] <= dea_series[-2]):
        state = "金叉"
    elif dif < dea and (len(dif_series) >= 2 and dif_series[-2] >= dea_series[-2]):
        state = "死叉"
    elif hist >= 0:
        state = "红柱放大" if hist > prev_hist else "红柱缩短"
    else:
        state = "绿柱缩短" if hist > prev_hist else "绿柱放大"
    return {"dif": round(dif, 4), "dea": round(dea, 4), "hist": round(hist, 4), "state": state}


def _calc_atr14_pct(highs: List[float], lows: List[float], closes: List[float]) -> Optional[float]:
    if len(closes) < 15 or len(highs) != len(closes) or len(lows) != len(closes):
        return None
    trs: List[float] = []
    for i in range(1, len(closes)):
        tr = max(
            highs[i] - lows[i],
            abs(highs[i] - closes[i - 1]),
            abs(lows[i] - closes[i - 1]),
        )
        trs.append(tr)
    if len(trs) < 14 or closes[-1] <= 0:
        return None
    atr = sum(trs[:14]) / 14.0
    for tr in trs[14:]:
        atr = (atr * 13.0 + tr) / 14.0
    return round(atr / closes[-1] * 100.0, 2)


def _expected_u_volume_fraction(elapsed_min: int) -> float:
    """A 股 U 型盘中累计成交量经验分布曲线（修正早盘线性折算导致量比虚高 2~3 倍的问题）。"""
    m = max(1, min(240, int(elapsed_min)))
    # 分段节点: (累计交易分钟, 经验累计成交占比)
    # 0-15m: 16%, 15-30m: +10% (26%), 30-60m: +14% (40%), 60-120m: +18% (58%),
    # 120-180m: +16% (74%), 180-210m: +10% (84%), 210-240m: +16% (100%)
    knots = [(0, 0.0), (15, 0.16), (30, 0.26), (60, 0.40), (120, 0.58), (180, 0.74), (210, 0.84), (240, 1.0)]
    for i in range(1, len(knots)):
        x0, y0 = knots[i - 1]
        x1, y1 = knots[i]
        if m <= x1:
            return max(0.015, y0 + (y1 - y0) * ((m - x0) / float(x1 - x0)))
    return 1.0


def _safe_float(value: Any, default: Optional[float] = None) -> Optional[float]:
    if value is None:
        return default
    if isinstance(value, (int, float)):
        if value != value:  # NaN
            return default
        return float(value)
    text = str(value).strip().replace("%", "").replace(",", "")
    if not text or text in {"-", "--", "nan", "None", "null"}:
        return default
    try:
        return float(text)
    except ValueError:
        return default


def _clean_text(text: str, max_chars: int = 72) -> str:
    cleaned = re.sub(r"<[^>]+>", "", str(text or ""))
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    if len(cleaned) > max_chars:
        cleaned = cleaned[: max_chars - 1].rstrip() + "…"
    return cleaned


def _news_fingerprint(title: str) -> str:
    norm = re.sub(r"[\s\W_]+", "", str(title or "").lower())
    return hashlib.sha1(norm.encode("utf-8")).hexdigest()[:16]


def _calc_rsi(closes: List[float], period: int = 14) -> Optional[float]:
    if len(closes) < period + 1:
        return None
    gains: List[float] = []
    losses: List[float] = []
    for i in range(1, len(closes)):
        diff = closes[i] - closes[i - 1]
        gains.append(max(diff, 0.0))
        losses.append(max(-diff, 0.0))
    # Wilder smoothing
    avg_gain = sum(gains[:period]) / float(period)
    avg_loss = sum(losses[:period]) / float(period)
    for i in range(period, len(gains)):
        avg_gain = (avg_gain * (period - 1) + gains[i]) / float(period)
        avg_loss = (avg_loss * (period - 1) + losses[i]) / float(period)
    if avg_loss == 0:
        return 100.0
    rs = avg_gain / avg_loss
    return round(100.0 - (100.0 / (1.0 + rs)), 1)


def _calc_rsi14(closes: List[float]) -> Optional[float]:
    return _calc_rsi(closes, 14)


class MarketFetcher:
    """快慢分离双源 ETF 行情、大盘指数、技术指标与增量新闻采集器。"""

    def __init__(self, config: Dict[str, Any], base_dir: Path) -> None:
        self.config = config
        self.base_dir = base_dir
        self.etf_pool: List[Dict[str, Any]] = config.get("etf_pool", [])
        self.etf_meta: Dict[str, Dict[str, Any]] = {
            str(item["symbol"]).zfill(6): item for item in self.etf_pool
        }

        md_cfg = config.get("market_data", {})
        paths_cfg = config.get("system", {}).get("paths", {})
        self.history_lookback_days: int = int(md_cfg.get("history_lookback_days", 60))
        self.news_limit_per_symbol: int = int(md_cfg.get("news_limit_per_symbol", 4))
        self.macro_news_limit: int = int(md_cfg.get("macro_news_limit", 5))
        self.overnight_news_scan_limit: int = int(md_cfg.get("overnight_news_scan_limit", 200))
        self.overnight_macro_limit: int = int(md_cfg.get("overnight_macro_limit", 10))
        self.news_title_max_chars: int = int(md_cfg.get("news_title_max_chars", 72))
        self.seen_news_ttl_days: int = int(md_cfg.get("seen_news_ttl_days", 7))
        self.max_retries: int = int(md_cfg.get("max_retries", 3))
        self.retry_backoff: float = float(md_cfg.get("retry_backoff_seconds", 1.5))

        self.hist_cache_path: Path = base_dir / paths_cfg.get("hist_cache_file", "data/hist_cache.json")
        self.seen_news_path: Path = base_dir / paths_cfg.get("seen_news_file", "data/seen_news.json")
        self.intraday_tape_path: Path = base_dir / paths_cfg.get("intraday_tape_file", "data/intraday_tape.json")
        self.share_history_path: Path = base_dir / paths_cfg.get("share_history_file", "data/etf_shares_history.json")
        self.trade_cal_path: Path = base_dir / paths_cfg.get("trade_calendar_file", "data/trade_calendar_cache.json")
        self.hist_cache_path.parent.mkdir(parents=True, exist_ok=True)
        self.seen_news_path.parent.mkdir(parents=True, exist_ok=True)
        self.intraday_tape_path.parent.mkdir(parents=True, exist_ok=True)
        self.share_history_path.parent.mkdir(parents=True, exist_ok=True)
        self.trade_cal_path.parent.mkdir(parents=True, exist_ok=True)
        self.quant = QuantEngine(config)

        # 线程安全锁 + 每线程独立 requests.Session（杜绝多线程并发读写竞态）
        self._lock = threading.RLock()
        self._tls = threading.local()
        self._default_headers: Dict[str, str] = {
            "User-Agent": (
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
            )
        }

        # 交易日历内存缓存 + 本地持久化缓存（避免断网时误把节假日当交易日）
        self._trade_day_cache: Dict[str, bool] = {}
        cal_obj = self._load_json(self.trade_cal_path, {})
        self._trade_cal_dates: set[str] = set(cal_obj.get("dates") or []) if isinstance(cal_obj, dict) else set()
        self._trade_cal_fetched_date: str = str(cal_obj.get("fetched_date") or "") if isinstance(cal_obj, dict) else ""
        # 跨境溢价率短期缓存（每 5 分钟刷新一次，避免高频请求东财）
        self._premium_cache: Dict[str, Optional[float]] = {}
        self._premium_cache_ts: float = 0.0
        # 实时外盘/港股/黄金/原油/离岸人民币缓存（每 60 秒刷新一次）
        self._global_cache: Dict[str, Any] = {}
        self._global_cache_ts: float = 0.0
        # 全市场涨跌家数（市场广度）缓存（每 120 秒刷新一次）
        self._breadth_cache: Dict[str, Any] = {}
        self._breadth_cache_ts: float = 0.0
        # ETF 份额变化与主力资金流缓存（每 10 分钟刷新一次，并按日持久化份额序列）
        self._share_history: Dict[str, Dict[str, float]] = self._load_json(self.share_history_path, {})
        self._share_flow_cache: Dict[str, Dict[str, Any]] = {}
        self._share_flow_cache_ts: float = 0.0
        # 7x24 快讯三源并发缓存（60 秒缓存，避免聊天/盘中连续请求重复阻塞拉全网快讯）
        self._telegraph_cache: List[Dict[str, Any]] = []
        self._telegraph_cache_ts: float = 0.0
        self._telegraph_cache_limit: int = 0
        # 历史 K 线内存缓存
        self._hist_cache: Dict[str, Any] = self._load_json(self.hist_cache_path, {})
        # 已读新闻指纹缓存
        self._seen_news: Dict[str, float] = self._load_json(self.seen_news_path, {})
        # 盘中分时轨迹采样缓存（持久化到 data/intraday_tape.json，重启不丢、跨日自动清空）
        tape_obj = self._load_json(self.intraday_tape_path, {})
        today_init = datetime.now().strftime("%Y-%m-%d")
        if isinstance(tape_obj, dict) and tape_obj.get("date") == today_init:
            self._intraday_date: str = today_init
            self._intraday_tape: Dict[str, List[Dict[str, Any]]] = tape_obj.get("tape", {}) or {}
        else:
            self._intraday_date = ""
            self._intraday_tape = {}

    @staticmethod
    def _load_json(path: Path, default: Any) -> Any:
        if not path.exists():
            return default
        try:
            with path.open("r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return default

    def _get_session(self) -> requests.Session:
        sess = getattr(self._tls, "session", None)
        if sess is None:
            sess = requests.Session()
            sess.headers.update(self._default_headers)
            self._tls.session = sess
        return sess

    @staticmethod
    def _save_json(path: Path, data: Any) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f"{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
        with tmp.open("w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        os.replace(tmp, path)

    @staticmethod
    def _exchange_prefix(symbol: str, meta: Optional[Dict[str, Any]] = None) -> str:
        if meta and meta.get("exchange") in {"sh", "sz"}:
            return str(meta["exchange"])
        sym = str(symbol).zfill(6)
        return "sh" if sym.startswith(("5", "6", "9")) else "sz"

    # ------------------------------------------------------------------
    # 交易日与盘中时间判断
    # ------------------------------------------------------------------
    def is_trading_day(self, target_date: Optional[datetime] = None) -> bool:
        dt = target_date or datetime.now()
        date_str = dt.strftime("%Y-%m-%d")
        today_str = datetime.now().strftime("%Y-%m-%d")
        with self._lock:
            if date_str in self._trade_day_cache:
                return self._trade_day_cache[date_str]

        if dt.weekday() >= 5:
            with self._lock:
                self._trade_day_cache[date_str] = False
            return False

        with self._lock:
            cal_dates = set(self._trade_cal_dates)
            fetched_today = self._trade_cal_fetched_date == today_str
        if fetched_today and cal_dates and min(cal_dates) <= date_str <= max(cal_dates):
            is_td = date_str in cal_dates
            with self._lock:
                self._trade_day_cache[date_str] = is_td
            return is_td

        if ak is not None:
            try:
                cal_fn = getattr(ak, "calendar_trade_date_hist_sina", None) or getattr(ak, "tool_trade_date_hist_sina", None)
                cal_df = cal_fn() if cal_fn is not None else None
                if cal_df is not None and not cal_df.empty:
                    col = cal_df.columns[0]
                    dates = sorted({str(x)[:10] for x in cal_df[col].tolist() if str(x)[:10]})
                    date_set = set(dates)
                    is_td = date_str in date_set
                    with self._lock:
                        self._trade_cal_dates = date_set
                        self._trade_cal_fetched_date = today_str
                        self._trade_day_cache[date_str] = is_td
                        cutoff_d = (datetime.now() - timedelta(days=1100)).strftime("%Y-%m-%d")
                        kept = [d for d in dates if d >= cutoff_d]
                        try:
                            self._save_json(self.trade_cal_path, {"fetched_date": today_str, "dates": kept})
                        except OSError:
                            pass
                    return is_td
            except Exception as exc:
                logger.warning("交易日历获取失败，优先回退本地日历缓存: %s", exc)

        if cal_dates and min(cal_dates) <= date_str <= max(cal_dates):
            is_td = date_str in cal_dates
            with self._lock:
                self._trade_day_cache[date_str] = is_td
            return is_td

        with self._lock:
            self._trade_day_cache[date_str] = True
        return True

    def count_trading_days_between(self, start_date_str: str, end_date: Optional[datetime] = None) -> int:
        with self._lock:
            cal_dates = set(self._trade_cal_dates)
        return count_trading_days_between(start_date_str, end_date=end_date, trade_dates=cal_dates or None)

    @staticmethod
    def is_market_open(now: Optional[datetime] = None) -> bool:
        dt = now or datetime.now()
        hm = dt.hour * 100 + dt.minute
        return (930 <= hm <= 1131) or (1300 <= hm <= 1501)

    @staticmethod
    def elapsed_trading_minutes(now: Optional[datetime] = None) -> int:
        """返回当日 A 股已开盘交易分钟数（1 ~ 240）；盘前(<09:30)与盘后(>=15:00)行情显示的是完整上一交易日成交量，返回 240 防量比虚高。"""
        dt = now or datetime.now()
        mins = dt.hour * 60 + dt.minute
        am_start = 9 * 60 + 30
        am_end = 11 * 60 + 30
        pm_start = 13 * 60
        pm_end = 15 * 60
        if mins < am_start or mins >= pm_end:
            return 240
        if mins <= am_end:
            return max(1, mins - am_start)
        if mins < pm_start:
            return 120
        return 120 + max(1, mins - pm_start)

    # ------------------------------------------------------------------
    # 高速实时行情：腾讯批量接口（主） + 新浪（备）
    # ------------------------------------------------------------------
    def _fetch_tencent_batch(self, codes: List[str]) -> Dict[str, Dict[str, Any]]:
        """单次请求腾讯实时行情，解析指数与 ETF 的现价、涨跌幅、高低、成交量/额。"""
        url = f"https://qt.gtimg.cn/q={','.join(codes)}"
        last_exc: Optional[Exception] = None
        for attempt in range(1, self.max_retries + 1):
            try:
                resp = self._get_session().get(url, timeout=8)
                resp.raise_for_status()
                resp.encoding = "gbk"
                parsed: Dict[str, Dict[str, Any]] = {}
                for line in resp.text.strip().splitlines():
                    match = re.match(r'^v_([a-z0-9]+)="([^"]*)";?', line.strip())
                    if not match:
                        continue
                    full_code, payload = match.group(1), match.group(2)
                    parts = payload.split("~")
                    if len(parts) < 38:
                        continue
                    price = _safe_float(parts[3])
                    pre_close = _safe_float(parts[4])
                    open_p = _safe_float(parts[5])
                    volume = _safe_float(parts[6], 0.0) or 0.0  # 成交量（手）
                    pct_chg = _safe_float(parts[32])
                    high = _safe_float(parts[33], price) or price
                    low = _safe_float(parts[34], price) or price
                    amount_wan = _safe_float(parts[37], 0.0) or 0.0  # 成交额（万元）
                    # 买一~买五 (parts[9..18]) 与 卖一~卖五 (parts[19..28]) 盘口
                    bid1 = _safe_float(parts[9]) if len(parts) > 9 else None
                    ask1 = _safe_float(parts[19]) if len(parts) > 19 else None
                    bid_vol_sum = sum((_safe_float(parts[i], 0.0) or 0.0) for i in (10, 12, 14, 16, 18) if i < len(parts))
                    ask_vol_sum = sum((_safe_float(parts[i], 0.0) or 0.0) for i in (20, 22, 24, 26, 28) if i < len(parts))
                    ob_total = bid_vol_sum + ask_vol_sum
                    order_book_ratio = round((bid_vol_sum - ask_vol_sum) / ob_total * 100.0, 1) if ob_total > 0 else None
                    vwap = round((amount_wan * 10000.0) / (volume * 100.0), 3) if (volume > 0 and amount_wan > 0) else None
                    vwap_dev = round((price - vwap) / vwap * 100.0, 2) if (vwap and vwap > 0 and price) else None
                    if price is None or price <= 0:
                        continue
                    if pct_chg is None and pre_close and pre_close > 0:
                        pct_chg = (price - pre_close) / pre_close * 100.0
                    amplitude = (
                        round((high - low) / pre_close * 100.0, 2)
                        if (pre_close and pre_close > 0 and high and low)
                        else 0.0
                    )
                    parsed[full_code] = {
                        "full_code": full_code,
                        "name": parts[1].strip(),
                        "price": round(price, 3),
                        "pre_close": round(pre_close or price, 3),
                        "open": round(open_p or price, 3),
                        "high": round(high or price, 3),
                        "low": round(low or price, 3),
                        "pct_chg": round(pct_chg or 0.0, 2),
                        "amplitude_pct": amplitude,
                        "volume_lots": volume,
                        "amount_wan": round(amount_wan, 2),
                        "bid1": round(bid1, 3) if bid1 else None,
                        "ask1": round(ask1, 3) if ask1 else None,
                        "order_book_ratio_pct": order_book_ratio,
                        "vwap": vwap,
                        "vwap_dev_pct": vwap_dev,
                    }
                if parsed:
                    return parsed
                raise ValueError("腾讯行情返回为空")
            except Exception as exc:
                last_exc = exc
                if attempt < self.max_retries:
                    time.sleep(self.retry_backoff * attempt)
        if last_exc:
            raise last_exc
        return {}

    def _fetch_sina_batch(self, codes: List[str]) -> Dict[str, Dict[str, Any]]:
        """兜底源：新浪财经批量实时行情。"""
        url = f"https://hq.sinajs.cn/list={','.join(codes)}"
        resp = self._get_session().get(url, headers={"Referer": "https://finance.sina.com.cn"}, timeout=8)
        resp.raise_for_status()
        resp.encoding = "gbk"
        parsed: Dict[str, Dict[str, Any]] = {}
        for line in resp.text.strip().splitlines():
            match = re.match(r'^var hq_str_([a-z0-9]+)="([^"]*)";?', line.strip())
            if not match:
                continue
            full_code, payload = match.group(1), match.group(2)
            parts = payload.split(",")
            if len(parts) < 10:
                continue
            open_p = _safe_float(parts[1])
            pre_close = _safe_float(parts[2])
            price = _safe_float(parts[3])
            high = _safe_float(parts[4], price) or price
            low = _safe_float(parts[5], price) or price
            vol_shares = _safe_float(parts[8], 0.0) or 0.0
            amount_yuan = _safe_float(parts[9], 0.0) or 0.0
            if price is None or price <= 0:
                continue
            pct_chg = ((price - pre_close) / pre_close * 100.0) if (pre_close and pre_close > 0) else 0.0
            amplitude = (
                round((high - low) / pre_close * 100.0, 2)
                if (pre_close and pre_close > 0 and high and low)
                else 0.0
            )
            # 新浪五档盘口：买一~买五量在 parts[10,12,14,16,18]、价在 [11,13,15,17,19]；卖一~卖五量在 [20,22,24,26,28]、价在 [21,23,25,27,29]
            bid1 = _safe_float(parts[11]) if len(parts) > 11 else None
            ask1 = _safe_float(parts[21]) if len(parts) > 21 else None
            bid_vol_sum = sum((_safe_float(parts[i], 0.0) or 0.0) for i in (10, 12, 14, 16, 18) if i < len(parts))
            ask_vol_sum = sum((_safe_float(parts[i], 0.0) or 0.0) for i in (20, 22, 24, 26, 28) if i < len(parts))
            ob_total = bid_vol_sum + ask_vol_sum
            order_book_ratio = round((bid_vol_sum - ask_vol_sum) / ob_total * 100.0, 1) if ob_total > 0 else None
            vwap = round(amount_yuan / vol_shares, 3) if (vol_shares > 0 and amount_yuan > 0) else None
            vwap_dev = round((price - vwap) / vwap * 100.0, 2) if (vwap and vwap > 0 and price) else None
            parsed[full_code] = {
                "full_code": full_code,
                "name": parts[0].strip(),
                "price": round(price, 3),
                "pre_close": round(pre_close or price, 3),
                "open": round(open_p or price, 3),
                "high": round(high or price, 3),
                "low": round(low or price, 3),
                "pct_chg": round(pct_chg, 2),
                "amplitude_pct": amplitude,
                "volume_lots": round(vol_shares / 100.0, 2),
                "amount_wan": round(amount_yuan / 10000.0, 2),
                "bid1": round(bid1, 3) if bid1 else None,
                "ask1": round(ask1, 3) if ask1 else None,
                "order_book_ratio_pct": order_book_ratio,
                "vwap": vwap,
                "vwap_dev_pct": vwap_dev,
            }
        return parsed

    # ------------------------------------------------------------------
    # 每日历史 K 线缓存：腾讯前复权日K（主） + AKShare（备）
    # ------------------------------------------------------------------
    def _fetch_single_history_tencent(self, full_code: str, limit: int = 80, keep_tail: int = 65) -> Optional[Dict[str, Any]]:
        url = f"https://web.ifzq.gtimg.cn/appstock/app/fqkline/get?param={full_code},day,,,{limit},qfq"
        resp = self._get_session().get(url, timeout=8)
        resp.raise_for_status()
        body = resp.json()
        node = body.get("data", {}).get(full_code, {})
        bars = node.get("qfqday") or node.get("day") or []
        if not bars:
            return None

        today_str = datetime.now().strftime("%Y-%m-%d")
        closes: List[float] = []
        highs: List[float] = []
        lows: List[float] = []
        vols: List[float] = []
        recent_bars: List[Dict[str, Any]] = []
        prev_c: Optional[float] = None
        for bar in bars:
            if len(bar) < 6:
                continue
            bar_date = str(bar[0])[:10]
            if bar_date == today_str:
                continue  # 剔除当日未收盘 K 线，盘中由实时价动态拼接
            o = _safe_float(bar[1])
            c = _safe_float(bar[2])
            h = _safe_float(bar[3])
            l = _safe_float(bar[4])
            v = _safe_float(bar[5], 0.0) or 0.0
            if c and c > 0:
                pct = round((c - prev_c) / prev_c * 100.0, 2) if (prev_c and prev_c > 0) else 0.0
                closes.append(c)
                highs.append(h or c)
                lows.append(l or c)
                vols.append(v)
                recent_bars.append(
                    {
                        "date": bar_date[5:],
                        "o": round(o or c, 3),
                        "h": round(h or c, 3),
                        "l": round(l or c, 3),
                        "c": round(c, 3),
                        "v": round(v, 1),
                        "pct": pct,
                    }
                )
                prev_c = c

        if len(closes) < 5:
            return None
        return {
            "closes": closes[-keep_tail:],
            "highs": highs[-keep_tail:],
            "lows": lows[-keep_tail:],
            "recent_bars": recent_bars[-8:],
            "high_5d": max(highs[-5:]) if highs else closes[-1],
            "low_5d": min(lows[-5:]) if lows else closes[-1],
            "high_20d": max(highs[-20:]) if highs else closes[-1],
            "low_20d": min(lows[-20:]) if lows else closes[-1],
            "high_60d": max(highs[-60:]) if highs else closes[-1],
            "low_60d": min(lows[-60:]) if lows else closes[-1],
            "avg_vol_5d": round(sum(vols[-5:]) / min(5, len(vols)), 2) if vols else 0.0,
        }

    def _fetch_single_history_akshare(self, symbol: str) -> Optional[Dict[str, Any]]:
        if ak is None:
            return None
        end_date = datetime.now().strftime("%Y%m%d")
        start_date = (datetime.now() - timedelta(days=max(self.history_lookback_days, 120))).strftime("%Y%m%d")
        df = ak.fund_etf_hist_em(
            symbol=symbol, period="daily", start_date=start_date, end_date=end_date, adjust="qfq"
        )
        if df is None or df.empty or "收盘" not in df.columns:
            return None
        today_str = datetime.now().strftime("%Y-%m-%d")
        closes: List[float] = []
        highs: List[float] = []
        lows: List[float] = []
        vols: List[float] = []
        recent_bars: List[Dict[str, Any]] = []
        prev_c: Optional[float] = None
        for _, r in df.iterrows():
            d_str = str(r.get("日期", ""))[:10]
            if d_str == today_str:
                continue
            o = _safe_float(r.get("开盘"))
            c = _safe_float(r.get("收盘"))
            h = _safe_float(r.get("最高"), c)
            l = _safe_float(r.get("最低"), c)
            v = _safe_float(r.get("成交量"), 0.0) or 0.0
            if c and c > 0:
                pct = round((c - prev_c) / prev_c * 100.0, 2) if (prev_c and prev_c > 0) else 0.0
                closes.append(c)
                highs.append(h or c)
                lows.append(l or c)
                vols.append(v)
                recent_bars.append(
                    {
                        "date": d_str[5:],
                        "o": round(o or c, 3),
                        "h": round(h or c, 3),
                        "l": round(l or c, 3),
                        "c": round(c, 3),
                        "v": round(v, 1),
                        "pct": pct,
                    }
                )
                prev_c = c
        if len(closes) < 5:
            return None
        return {
            "closes": closes[-65:],
            "highs": highs[-65:],
            "lows": lows[-65:],
            "recent_bars": recent_bars[-8:],
            "high_5d": max(highs[-5:]) if highs else closes[-1],
            "low_5d": min(lows[-5:]) if lows else closes[-1],
            "high_20d": max(highs[-20:]) if highs else closes[-1],
            "low_20d": min(lows[-20:]) if lows else closes[-1],
            "high_60d": max(highs[-60:]) if highs else closes[-1],
            "low_60d": min(lows[-60:]) if lows else closes[-1],
            "avg_vol_5d": round(sum(vols[-5:]) / min(5, len(vols)), 2) if vols else 0.0,
        }

    def refresh_history_cache(self, force: bool = False) -> int:
        """每日刷新一次 28 只自选 ETF（80日）+ 3 大宽基指数（300日 RSRS/均线）历史日线缓存与 ETF 份额快照。"""
        today_str = datetime.now().strftime("%Y-%m-%d")
        with self._lock:
            cache_date = self._hist_cache.get("date")
            existing = dict(self._hist_cache.get("symbols", {}))
            existing_idx = dict(self._hist_cache.get("indices", {}))
        if not force and cache_date == today_str:
            has_v2 = sum(
                1
                for v in existing.values()
                if isinstance(v, dict) and v.get("recent_bars") and v.get("highs") and len(v.get("closes", [])) >= 20
            )
            has_idx = sum(
                1
                for _, isym, _ in REGIME_INDICES
                if isinstance(existing_idx.get(isym), dict) and len(existing_idx[isym].get("closes", [])) >= 60
            )
            if has_v2 >= max(1, int(len(self.etf_pool) * 0.8)) and has_idx >= len(REGIME_INDICES):
                return len(existing)

        logger.info("开始并发刷新 %d 只自选 ETF 与 %d 个宽基指数历史日线缓存...", len(self.etf_pool), len(REGIME_INDICES))
        symbols_data: Dict[str, Any] = dict(existing)
        indices_data: Dict[str, Any] = dict(existing_idx)
        ok_count = 0

        def _fetch_etf_worker(item: Dict[str, Any]) -> Tuple[str, Optional[Dict[str, Any]]]:
            sym = str(item["symbol"]).zfill(6)
            ex = self._exchange_prefix(sym, item)
            full_code = f"{ex}{sym}"
            data: Optional[Dict[str, Any]] = None
            try:
                data = self._fetch_single_history_tencent(full_code, limit=80, keep_tail=65)
            except Exception as exc:
                logger.debug("腾讯 K 线获取失败 %s: %s", full_code, exc)
            if data is None:
                try:
                    data = self._fetch_single_history_akshare(sym)
                except Exception as exc:
                    logger.warning("历史 K 线双源均失败 %s: %s", sym, exc)
            return sym, data

        def _fetch_idx_worker(spec: Tuple[str, str, str]) -> Tuple[str, Optional[Dict[str, Any]]]:
            full_code, isym, iname = spec
            try:
                return isym, self._fetch_single_history_tencent(full_code, limit=300, keep_tail=280)
            except Exception as exc:
                logger.warning("宽基指数历史 K 线获取失败 %s(%s): %s", iname, full_code, exc)
                return isym, None

        idx_ok = 0
        with ThreadPoolExecutor(max_workers=8) as pool:
            etf_futs = [pool.submit(_fetch_etf_worker, item) for item in self.etf_pool]
            idx_futs = [pool.submit(_fetch_idx_worker, spec) for spec in REGIME_INDICES]
            for fut in as_completed(etf_futs):
                sym, data = fut.result()
                if data is not None:
                    symbols_data[sym] = data
                    ok_count += 1
            for fut in as_completed(idx_futs):
                isym, idata = fut.result()
                if idata is not None:
                    indices_data[isym] = idata
                    idx_ok += 1

        min_etf_ok = max(1, int(len(self.etf_pool) * 0.8))
        refresh_complete = (ok_count >= min_etf_ok) and (idx_ok >= len(REGIME_INDICES))
        with self._lock:
            prev_date = str(self._hist_cache.get("date") or "")
            new_date = today_str if refresh_complete else prev_date
            self._hist_cache = {"date": new_date, "symbols": symbols_data, "indices": indices_data}
            if ok_count > 0 or idx_ok > 0 or not self.hist_cache_path.exists():
                self._save_json(self.hist_cache_path, self._hist_cache)
        if refresh_complete:
            self._fetch_etf_share_flows(force=True)
            logger.info(
                "历史日线缓存刷新完成: ETF %d/%d 只成功 | 宽基指数 %d/%d 个成功",
                ok_count,
                len(self.etf_pool),
                idx_ok,
                len(REGIME_INDICES),
            )
        else:
            logger.warning(
                "历史日线缓存未达标（ETF %d/%d, 指数 %d/%d），保留原缓存日期 '%s' 以便下轮自动重试！",
                ok_count,
                len(self.etf_pool),
                idx_ok,
                len(REGIME_INDICES),
                prev_date,
            )
        return ok_count

    def _fetch_etf_share_flows(self, force: bool = False) -> Dict[str, Dict[str, Any]]:
        """单批轻量获取 28 只 ETF 最新基金份额与主力资金净流入（10 分钟缓存，按日持久化份额序列算 3/5 日份额变化）。"""
        now = time.time()
        with self._lock:
            if not force and self._share_flow_cache and (now - self._share_flow_cache_ts) < 600:
                return dict(self._share_flow_cache)

        today_str = datetime.now().strftime("%Y-%m-%d")
        secids = []
        for x in self.etf_pool:
            sym = str(x["symbol"]).zfill(6)
            mkt = "1" if self._exchange_prefix(sym, x) == "sh" else "0"
            secids.append(f"{mkt}.{sym}")

        result: Dict[str, Dict[str, Any]] = {}
        hist_dirty = False
        try:
            url = (
                "https://push2.eastmoney.com/api/qt/ulist.np/get"
                f"?fltt=2&fields=f12,f38,f62,f184&secids={','.join(secids)}"
            )
            resp = self._get_session().get(url, timeout=6)
            resp.raise_for_status()
            diff = resp.json().get("data", {}).get("diff") or []
            with self._lock:
                for row in diff:
                    sym = str(row.get("f12", "")).zfill(6)
                    if sym not in self.etf_meta:
                        continue
                    shares = _safe_float(row.get("f38"))
                    main_inflow = _safe_float(row.get("f62"))
                    main_inflow_pct = _safe_float(row.get("f184"))

                    chg_3d: Optional[float] = None
                    chg_5d: Optional[float] = None
                    if shares and shares > 0:
                        sym_hist = self._share_history.setdefault(sym, {})
                        if sym_hist.get(today_str) != round(shares, 2):
                            sym_hist[today_str] = round(shares, 2)
                            if len(sym_hist) > 15:
                                for old_d in sorted(sym_hist.keys())[:-15]:
                                    sym_hist.pop(old_d, None)
                            hist_dirty = True
                        dates_sorted = sorted(sym_hist.keys())
                        # 严格要求满 4 个交易日才算 3 日变化、满 6 个交易日才算 5 日变化，杜绝首两日造假
                        if len(dates_sorted) >= 4:
                            base3 = sym_hist[dates_sorted[-4]]
                            if base3 and base3 > 0:
                                chg_3d = round((shares - base3) / base3 * 100.0, 2)
                        if len(dates_sorted) >= 6:
                            base5 = sym_hist[dates_sorted[-6]]
                            if base5 and base5 > 0:
                                chg_5d = round((shares - base5) / base5 * 100.0, 2)

                    result[sym] = {
                        "shares": shares,
                        "chg_3d_pct": chg_3d,
                        "chg_5d_pct": chg_5d,
                        "main_inflow_wan": round(main_inflow / 10000.0, 1) if main_inflow is not None else None,
                        "main_inflow_pct": round(main_inflow_pct, 2) if main_inflow_pct is not None else None,
                    }
                if hist_dirty:
                    self._save_json(self.share_history_path, self._share_history)
                if result:
                    self._share_flow_cache = result
                    self._share_flow_cache_ts = now
        except Exception as exc:
            logger.debug("ETF 份额与主力资金流获取失败（优雅降级）: %s", exc)
        with self._lock:
            return dict(self._share_flow_cache)

    # ------------------------------------------------------------------
    # 跨境 T+0 ETF 实时 IOPV 溢价率（5 分钟缓存）
    # ------------------------------------------------------------------
    def _fetch_cross_border_premiums(self) -> Dict[str, Optional[float]]:
        cb_items = [x for x in self.etf_pool if x.get("is_cross_border")]
        if not cb_items:
            return {}
        now = time.time()
        with self._lock:
            if self._premium_cache and (now - self._premium_cache_ts) < 300:
                return dict(self._premium_cache)

        result: Dict[str, Optional[float]] = {str(x["symbol"]).zfill(6): None for x in cb_items}

        # 优先尝试东方财富单批轻量 ulist 接口（仅拉 7 只，不拉全市场）
        try:
            secids = []
            for x in cb_items:
                sym = str(x["symbol"]).zfill(6)
                mkt = "1" if self._exchange_prefix(sym, x) == "sh" else "0"
                secids.append(f"{mkt}.{sym}")
            url = (
                "https://push2.eastmoney.com/api/qt/ulist.np/get"
                f"?fltt=2&fields=f12,f2,f441&secids={','.join(secids)}"
            )
            resp = self._get_session().get(url, timeout=6)
            resp.raise_for_status()
            diff = resp.json().get("data", {}).get("diff") or []
            for row in diff:
                sym = str(row.get("f12", "")).zfill(6)
                p = _safe_float(row.get("f2"))
                iopv = _safe_float(row.get("f441"))
                if sym in result and p and iopv and iopv > 0:
                    result[sym] = round((p - iopv) / iopv * 100.0, 2)
        except Exception as exc:
            logger.debug("东财轻量 IOPV 查询失败，尝试 AKShare 兜底: %s", exc)

        # 若仍有缺失且安装了 akshare，低频兜底一次
        if any(v is None for v in result.values()) and ak is not None:
            try:
                spot_df = ak.fund_etf_spot_em()
                if spot_df is not None and not spot_df.empty:
                    code_col = "代码" if "代码" in spot_df.columns else spot_df.columns[0]
                    spot_df[code_col] = spot_df[code_col].astype(str).str.zfill(6)
                    sub = spot_df[spot_df[code_col].isin(result.keys())]
                    for _, row in sub.iterrows():
                        sym = str(row[code_col]).zfill(6)
                        if result.get(sym) is not None:
                            continue
                        price = _safe_float(row.get("最新价"))
                        for col in ("IOPV实时估值", "IOPV", "实时估值"):
                            if col in row.index:
                                iopv = _safe_float(row.get(col))
                                if iopv and iopv > 0 and price and price > 0:
                                    result[sym] = round((price - iopv) / iopv * 100.0, 2)
                                    break
                        if result.get(sym) is None and "溢价率" in row.index:
                            val = _safe_float(row.get("溢价率"))
                            if val is not None:
                                result[sym] = round(val, 2)
                        if result.get(sym) is None and "基金折价率" in row.index:
                            disc = _safe_float(row.get("基金折价率"))
                            if disc is not None:
                                result[sym] = round(-disc, 2)
            except Exception as exc:
                logger.debug("AKShare 溢价率兜底失败: %s", exc)

        with self._lock:
            self._premium_cache = dict(result)
            self._premium_cache_ts = now
        return result

    def fetch_quick_quotes(self, symbols: List[str]) -> Dict[str, Dict[str, Any]]:
        """轻量重拉指定标的的最新实时成交价与买一/卖一盘口（发军令前 1 秒防价格漂移）。"""
        if not symbols:
            return {}
        codes: List[str] = []
        code_to_sym: Dict[str, str] = {}
        for s in symbols:
            sym = str(s).zfill(6)
            meta = self.etf_meta.get(sym)
            fc = f"{self._exchange_prefix(sym, meta)}{sym}"
            codes.append(fc)
            code_to_sym[fc] = sym
        raw: Dict[str, Dict[str, Any]] = {}
        try:
            raw = self._fetch_tencent_batch(codes)
        except Exception:
            try:
                raw = self._fetch_sina_batch(codes)
            except Exception as exc:
                logger.debug("轻量价格校准失败: %s", exc)
                return {}
        out: Dict[str, Dict[str, Any]] = {}
        for fc, q in raw.items():
            sym = code_to_sym.get(fc)
            if sym and q.get("price"):
                out[sym] = {
                    "symbol": sym,
                    "price": q["price"],
                    "pct_chg": q["pct_chg"],
                    "bid1": q.get("bid1"),
                    "ask1": q.get("ask1"),
                    "high": q.get("high"),
                    "low": q.get("low"),
                    "volume_lots": q.get("volume_lots"),
                    "amount_wan": q.get("amount_wan"),
                    "vwap": q.get("vwap"),
                    "vwap_dev_pct": q.get("vwap_dev_pct"),
                    "order_book_ratio_pct": q.get("order_book_ratio_pct"),
                }
        return out

    # ------------------------------------------------------------------
    # 主实时快照入口（每 2 分钟调用一次）
    # ------------------------------------------------------------------
    def fetch_realtime_snapshot(
        self,
        prev_prices: Optional[Dict[str, float]] = None,
        fetch_premium: bool = True,
    ) -> Dict[str, Any]:
        """高频轻量拉取：4 大指数 + 28 只自选 ETF 实时行情 + 动态技术指标。"""
        prev_prices = prev_prices or {}
        self.refresh_history_cache(force=False)
        with self._lock:
            hist_symbols: Dict[str, Any] = dict(self._hist_cache.get("symbols", {}))
            index_hist_snap: Dict[str, Any] = dict(self._hist_cache.get("indices", {}))

        all_codes = [idx[0] for idx in MAJOR_INDICES] + [
            f"{self._exchange_prefix(str(x['symbol']).zfill(6), x)}{str(x['symbol']).zfill(6)}"
            for x in self.etf_pool
        ]

        missing_sources: List[str] = []
        raw_quotes: Dict[str, Dict[str, Any]] = {}
        try:
            raw_quotes = self._fetch_tencent_batch(all_codes)
        except Exception as exc:
            logger.warning("腾讯批量实时行情失败 (%s)，切换新浪兜底...", exc)
            try:
                raw_quotes = self._fetch_sina_batch(all_codes)
            except Exception as fb_exc:
                logger.error("腾讯与新浪实时行情均失败: %s", fb_exc)
                missing_sources.append(f"realtime_quotes: MISSING ({fb_exc})")

        # 1. 大盘指数温度计（含实时高低价供 RSRS 择时使用）
        indices: List[Dict[str, Any]] = []
        for full_code, sym, label in MAJOR_INDICES:
            q = raw_quotes.get(full_code)
            if q:
                indices.append(
                    {
                        "symbol": sym,
                        "name": label,
                        "price": round(q["price"], 2),
                        "high": round(q.get("high") or q["price"], 2),
                        "low": round(q.get("low") or q["price"], 2),
                        "pct_chg": q["pct_chg"],
                        "amplitude_pct": q["amplitude_pct"],
                        "amount_yi": round(q["amount_wan"] / 10000.0, 1),
                    }
                )
            else:
                missing_sources.append(f"大盘指数 {label}: MISSING")

        # 2. 跨境溢价率（5 分钟缓存）+ 实时港股/外盘/大宗联动（60 秒缓存）+ 全市场涨跌家数（120 秒缓存）+ ETF 份额资金流（10 分钟缓存）
        premiums = self._fetch_cross_border_premiums() if fetch_premium else {}
        global_markets = self.fetch_overnight_global_markets(intraday_live=True)
        market_breadth = self._fetch_market_breadth()
        share_flows = self._fetch_etf_share_flows(force=False)
        hs300_pct = next((float(i["pct_chg"]) for i in indices if i.get("symbol") == "000300"), 0.0)

        # 3. 28 只自选 ETF 动态指标合成
        elapsed_min = self.elapsed_trading_minutes()
        u_vol_frac = _expected_u_volume_fraction(elapsed_min)
        etf_quotes: Dict[str, Dict[str, Any]] = {}
        tape_dirty = False
        today_str = datetime.now().strftime("%Y-%m-%d")
        with self._lock:
            if self._intraday_date != today_str:
                self._intraday_date = today_str
                self._intraday_tape = {}
                tape_dirty = True
        for item in self.etf_pool:
            sym = str(item["symbol"]).zfill(6)
            ex = self._exchange_prefix(sym, item)
            full_code = f"{ex}{sym}"
            name = str(item.get("name", sym))
            is_t0 = bool(item.get("is_t0", False))
            is_cb = bool(item.get("is_cross_border", False))
            category = str(item.get("category", "其他"))

            q = raw_quotes.get(full_code)
            if not q:
                missing_sources.append(f"{sym}({name}): 实时行情 MISSING")
                continue

            price = q["price"]
            prev_p = prev_prices.get(sym)
            surge_2m = round((price - prev_p) / prev_p * 100.0, 2) if (prev_p and prev_p > 0) else 0.0

            # 结合历史缓存动态算 MA5 / MA10 / MA20 / MA60 / MACD / ATR14 / RSI14 / U型量比 / 区间位置
            h = hist_symbols.get(sym)
            ma5_dev: Optional[float] = None
            ma10_dev: Optional[float] = None
            ma20_dev: Optional[float] = None
            ma60_dev: Optional[float] = None
            ma5_val: Optional[float] = None
            ma10_val: Optional[float] = None
            ma20_val: Optional[float] = None
            ma_alignment: str = "-"
            macd_info: Optional[Dict[str, Any]] = None
            atr14_pct: Optional[float] = None
            rsi6: Optional[float] = None
            rsi14: Optional[float] = None
            vol_ratio: Optional[float] = None
            pos_20d: Optional[float] = None
            high_5d: Optional[float] = None
            low_5d: Optional[float] = None
            high_20d: Optional[float] = None
            low_20d: Optional[float] = None
            high_60d: Optional[float] = None
            low_60d: Optional[float] = None

            if h and h.get("closes"):
                series = list(h["closes"]) + [price]
                ma5 = sum(series[-5:]) / min(5, len(series))
                ma10 = sum(series[-10:]) / min(10, len(series))
                ma20 = sum(series[-20:]) / min(20, len(series))
                ma60 = (sum(series[-60:]) / 60.0) if len(series) >= 60 else None
                ma5_val = round(ma5, 3)
                ma10_val = round(ma10, 3)
                ma20_val = round(ma20, 3)
                if ma5 > 0:
                    ma5_dev = round((price - ma5) / ma5 * 100.0, 2)
                if ma10 > 0:
                    ma10_dev = round((price - ma10) / ma10 * 100.0, 2)
                if ma20 > 0:
                    ma20_dev = round((price - ma20) / ma20 * 100.0, 2)
                if ma60 and ma60 > 0:
                    ma60_dev = round((price - ma60) / ma60 * 100.0, 2)
                if ma5 > ma10 > ma20:
                    ma_alignment = "多头排列"
                elif ma5 < ma10 < ma20:
                    ma_alignment = "空头排列"
                elif price >= ma20 and ma5 >= ma20:
                    ma_alignment = "站稳20日线"
                else:
                    ma_alignment = "均线缠绕/弱势"

                rsi6 = _calc_rsi(series, 6)
                rsi14 = _calc_rsi14(series)
                macd_info = _calc_macd(series)
                if h.get("highs") and h.get("lows"):
                    h_seq = list(h["highs"]) + [q["high"]]
                    l_seq = list(h["lows"]) + [q["low"]]
                    atr14_pct = _calc_atr14_pct(h_seq, l_seq, series)

                avg_vol_5d = float(h.get("avg_vol_5d", 0.0))
                if avg_vol_5d > 0 and q["volume_lots"] > 0:
                    expected_vol_now = avg_vol_5d * u_vol_frac
                    if expected_vol_now > 0:
                        vol_ratio = round(q["volume_lots"] / expected_vol_now, 2)

                high_5d = round(float(h.get("high_5d") or price), 3)
                low_5d = round(float(h.get("low_5d") or price), 3)
                h20 = max(float(h.get("high_20d", price)), q["high"])
                l20 = min(float(h.get("low_20d", price)), q["low"])
                high_20d = round(h20, 3)
                low_20d = round(l20, 3)
                high_60d = round(max(float(h.get("high_60d", h20)), q["high"]), 3)
                low_60d = round(min(float(h.get("low_60d", l20)), q["low"]), 3)
                if h20 > l20:
                    pos_20d = round((price - l20) / (h20 - l20) * 100.0, 1)

            prem_pct = premiums.get(sym) if is_cb else None
            if is_cb and fetch_premium and prem_pct is None:
                missing_sources.append(f"{sym}({name}): 跨境IOPV溢价率 MISSING (禁止买入)")

            # 记录盘中分时轨迹采样（每 ~2 分钟记点保留最近 24 个点，用于精确算 10 分钟趋势加速）
            now_ts = time.time()
            with self._lock:
                tape_list = self._intraday_tape.setdefault(sym, [])
                surge_10m = 0.0
                for pt in reversed(tape_list):
                    dt_s = now_ts - float(pt.get("ts", 0.0))
                    if 480 <= dt_s <= 1200 and float(pt.get("price", 0.0)) > 0:
                        surge_10m = round((price - float(pt["price"])) / float(pt["price"]) * 100.0, 2)
                        break
                if not tape_list or (now_ts - float(tape_list[-1]["ts"])) >= 110:
                    tape_list.append(
                        {
                            "ts": now_ts,
                            "time": datetime.now().strftime("%H:%M"),
                            "price": price,
                            "pct": q["pct_chg"],
                        }
                    )
                    if len(tape_list) > 24:
                        del tape_list[:-24]
                    tape_dirty = True
                tape_copy = list(tape_list)

            etf_quotes[sym] = {
                "symbol": sym,
                "name": name,
                "category": category,
                "is_primary": bool(item.get("is_primary", False)),
                "is_t0": is_t0,
                "is_cross_border": is_cb,
                "price": price,
                "pre_close": q["pre_close"],
                "open": q["open"],
                "high": q["high"],
                "low": q["low"],
                "pct_chg": q["pct_chg"],
                "alpha_vs_hs300_pct": round(float(q["pct_chg"]) - hs300_pct, 2),
                "amplitude_pct": q["amplitude_pct"],
                "surge_2m_pct": surge_2m,
                "surge_10m_pct": surge_10m,
                "volume_lots": q["volume_lots"],
                "amount_wan": q["amount_wan"],
                "volume_ratio": vol_ratio,
                "ma5": ma5_val,
                "ma10": ma10_val,
                "ma20": ma20_val,
                "ma5_dev_pct": ma5_dev,
                "ma10_dev_pct": ma10_dev,
                "ma20_dev_pct": ma20_dev,
                "ma60_dev_pct": ma60_dev,
                "ma_alignment": ma_alignment,
                "macd_state": macd_info["state"] if macd_info else "-",
                "atr14_pct": atr14_pct,
                "rsi6": rsi6,
                "rsi14": rsi14,
                "pos_20d_pct": pos_20d,
                "high_5d": high_5d,
                "low_5d": low_5d,
                "high_20d": high_20d,
                "low_20d": low_20d,
                "high_60d": high_60d,
                "low_60d": low_60d,
                "premium_pct": prem_pct,
                "bid1": q.get("bid1"),
                "ask1": q.get("ask1"),
                "order_book_ratio_pct": q.get("order_book_ratio_pct"),
                "vwap": q.get("vwap"),
                "vwap_dev_pct": q.get("vwap_dev_pct"),
                "recent_bars": (h.get("recent_bars") or []) if h else [],
                "intraday_tape": tape_copy,
            }

        if tape_dirty:
            try:
                with self._lock:
                    self._save_json(self.intraday_tape_path, {"date": self._intraday_date, "tape": self._intraday_tape})
            except OSError as exc:
                logger.debug("保存盘中分时轨迹失败: %s", exc)

        # 4. 量化内核合成：程序化大盘状态机 + 28只ETF横截面动量排位 + 份额资金流 + 跨境公允估值偏差
        market_regime = self.quant.evaluate_market_regime(
            index_hist=index_hist_snap,
            live_indices=indices,
            market_breadth=market_breadth,
            elapsed_minutes=elapsed_min,
        )
        momentum_ranking = self.quant.enrich_quotes_with_quant(
            quotes=etf_quotes,
            hist_symbols=hist_symbols,
            global_markets=global_markets,
            share_flows=share_flows,
            hs300_closes=market_regime.get("hs300_closes"),
        )
        quant_board_md = self.quant.format_quant_board(market_regime, momentum_ranking, etf_quotes)

        indices_md = self.format_indices_summary(indices, market_breadth=market_breadth)
        return {
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "has_premium": bool(fetch_premium),
            "indices": indices,
            "market_breadth": market_breadth,
            "market_regime": market_regime,
            "momentum_ranking": momentum_ranking,
            "quant_board_markdown": quant_board_md,
            "global_markets": global_markets,
            "global_markdown": global_markets.get("markdown", "- 暂无"),
            "quotes": etf_quotes,
            "missing_sources": missing_sources,
            "indices_markdown": indices_md,
            "watchlist_breadth_markdown": self.format_watchlist_breadth(etf_quotes),
            "missing_sources_summary": self.format_missing_sources(missing_sources),
        }

    # ------------------------------------------------------------------
    # 推送前增量新闻抓取与去重引擎
    # ------------------------------------------------------------------
    def _prune_seen_news(self) -> None:
        cutoff = time.time() - self.seen_news_ttl_days * 86400
        with self._lock:
            self._seen_news = {k: v for k, v in self._seen_news.items() if float(v) >= cutoff}

    def mark_news_seen(self, fingerprints: List[str]) -> None:
        if not fingerprints:
            return
        now = time.time()
        with self._lock:
            for fp in fingerprints:
                self._seen_news[fp] = now
            self._prune_seen_news()
            self._save_json(self.seen_news_path, self._seen_news)

    @staticmethod
    def _parse_news_date(raw_time: str, fallback_date: str = "") -> tuple[str, Optional[float]]:
        """解析快讯发布日期(YYYY-MM-DD)与时间戳，用于严格过滤隔日/多日前过期旧闻。"""
        text = str(raw_time or "").strip()
        m = re.search(r"(\d{4}-\d{2}-\d{2})(?:[\sT](\d{2}:\d{2})(?::(\d{2}))?)?", text)
        if m:
            d_str = m.group(1)
            hm = m.group(2) or "00:00"
            sec = m.group(3) or "00"
            try:
                ts = datetime.strptime(f"{d_str} {hm}:{sec}", "%Y-%m-%d %H:%M:%S").timestamp()
                return d_str, ts
            except ValueError:
                return d_str, None
        if fallback_date and re.fullmatch(r"\d{4}-\d{2}-\d{2}", fallback_date):
            hm_m = re.search(r"(\d{2}:\d{2})(?::(\d{2}))?", text)
            hm = hm_m.group(1) if hm_m else "00:00"
            sec = (hm_m.group(2) or "00") if hm_m else "00"
            try:
                ts = datetime.strptime(f"{fallback_date} {hm}:{sec}", "%Y-%m-%d %H:%M:%S").timestamp()
                return fallback_date, ts
            except ValueError:
                return fallback_date, None
        return "", None

    def _fetch_cls_telegraph(self, limit: int = 80) -> List[Dict[str, Any]]:
        """并发拉取 7x24 实时快讯（财联社 + 东财全球 + 新浪三源并发 + 60 秒内存缓存，提速 3 倍）。"""
        now = time.time()
        with self._lock:
            if self._telegraph_cache and (now - self._telegraph_cache_ts) < 60 and self._telegraph_cache_limit >= limit:
                return list(self._telegraph_cache[:limit])

        cls_quota = max(20, int(limit * 0.45))
        em_quota = max(25, int(limit * 0.40))
        sina_quota = max(15, int(limit * 0.25))

        def _make_item(
            t_str: str,
            title: str,
            raw: str,
            source: str,
            pub_date: str = "",
            pub_ts: Optional[float] = None,
        ) -> Optional[Dict[str, Any]]:
            cleaned = _clean_text(title, self.news_title_max_chars)
            if not cleaned:
                return None
            return {
                "time": t_str,
                "title": cleaned,
                "raw": raw,
                "source": source,
                "pub_date": pub_date,
                "pub_ts": pub_ts,
            }

        def _pull_cls() -> List[Dict[str, Any]]:
            out: List[Dict[str, Any]] = []
            cls_fn = getattr(ak, "stock_news_global_cls", None) or getattr(ak, "stock_info_global_cls", None)
            if cls_fn is None:
                return out
            try:
                df = cls_fn()
                if df is not None and not df.empty:
                    for _, r in df.head(cls_quota).iterrows():
                        title = str(r.get("标题", "") or "").strip()
                        content = str(r.get("内容", "") or "").strip()
                        text = title if len(title) >= 8 else (content or title)
                        d_raw = str(r.get("发布日期", "") or "").strip()[:10]
                        t_raw = str(r.get("发布时间", "") or r.get("时间", "") or "").strip()
                        pub_date, pub_ts = self._parse_news_date(t_raw, fallback_date=d_raw)
                        t_short = t_raw[:5] if len(t_raw) <= 8 else t_raw[-8:-3]
                        it = _make_item(t_short, text, f"{title} {content}", "财联社", pub_date, pub_ts)
                        if it:
                            out.append(it)
            except Exception as exc:
                logger.debug("AKShare 财联社电报抓取失败: %s", exc)
            return out

        def _pull_em() -> List[Dict[str, Any]]:
            out: List[Dict[str, Any]] = []
            em_fn = getattr(ak, "stock_news_global_em", None) or getattr(ak, "stock_info_global_em", None)
            if em_fn is None:
                return out
            try:
                df = em_fn()
                if df is not None and not df.empty:
                    for _, r in df.head(em_quota).iterrows():
                        title = str(r.get("标题", "") or "").strip()
                        summary = str(r.get("摘要", "") or "").strip()
                        text = title or summary
                        t_raw = str(r.get("发布时间", "") or "").strip()
                        pub_date, pub_ts = self._parse_news_date(t_raw)
                        t_short = t_raw[-8:-3] if len(t_raw) >= 8 else t_raw[:5]
                        it = _make_item(t_short, text, f"{title} {summary}", "东财快讯", pub_date, pub_ts)
                        if it:
                            out.append(it)
            except Exception as exc:
                logger.debug("AKShare 东财快讯抓取失败: %s", exc)
            return out

        def _pull_sina() -> List[Dict[str, Any]]:
            out: List[Dict[str, Any]] = []
            sina_fn = getattr(ak, "stock_news_global_sina", None) or getattr(ak, "stock_info_global_sina", None)
            if sina_fn is None:
                return out
            try:
                df = sina_fn()
                if df is not None and not df.empty:
                    for _, r in df.head(sina_quota).iterrows():
                        content = str(r.get("内容", "") or "").strip()
                        t_raw = str(r.get("时间", "") or "").strip()
                        pub_date, pub_ts = self._parse_news_date(t_raw)
                        t_short = t_raw[-8:-3] if len(t_raw) >= 8 else t_raw[:5]
                        it = _make_item(t_short, content, content, "新浪快讯", pub_date, pub_ts)
                        if it:
                            out.append(it)
            except Exception as exc:
                logger.debug("新浪快讯抓取失败: %s", exc)
            return out

        cls_items: List[Dict[str, Any]] = []
        em_items: List[Dict[str, Any]] = []
        sina_items: List[Dict[str, Any]] = []
        if ak is not None:
            with ThreadPoolExecutor(max_workers=3) as pool:
                f_cls = pool.submit(_pull_cls)
                f_em = pool.submit(_pull_em)
                f_sina = pool.submit(_pull_sina)
                cls_items = f_cls.result()
                em_items = f_em.result()
                sina_items = f_sina.result()

        # 三源轮询交错合并去重后按时间戳降序排列
        merged: List[Dict[str, Any]] = []
        seen_local: set[str] = set()
        max_len = max(len(cls_items), len(em_items), len(sina_items), 0)
        for i in range(max_len):
            for b in (cls_items, em_items, sina_items):
                if i < len(b):
                    fp = _news_fingerprint(b[i]["title"])
                    if fp not in seen_local:
                        seen_local.add(fp)
                        merged.append(b[i])
        merged.sort(key=lambda x: float(x.get("pub_ts") or 0.0), reverse=True)
        if merged:
            with self._lock:
                self._telegraph_cache = list(merged)
                self._telegraph_cache_ts = now
                self._telegraph_cache_limit = max(limit, len(merged))
        return merged[:limit]

    def _fetch_symbol_news_em(self, symbol: str, limit: int = 5, today_only: bool = True) -> List[Dict[str, Any]]:
        """拉取单只 ETF 关联资讯（默认仅保留当天新闻，严禁几天离线后把旧闻当新闻轰炸）。"""
        if ak is None:
            return []
        today_str = datetime.now().strftime("%Y-%m-%d")
        try:
            df = ak.stock_news_em(symbol=symbol)
            if df is None or df.empty:
                return []
            res: List[Dict[str, Any]] = []
            for _, r in df.head(max(limit, 10)).iterrows():
                title = str(r.get("新闻标题", "") or r.get("标题", "") or "").strip()
                pub = str(r.get("发布时间", "") or "").strip()
                pub_date, pub_ts = self._parse_news_date(pub)
                if today_only and pub_date and pub_date != today_str:
                    continue
                if title:
                    res.append(
                        {
                            "time": pub[5:16] if len(pub) >= 16 else pub[:11],
                            "title": _clean_text(title, self.news_title_max_chars),
                            "raw": title,
                            "source": "东财资讯",
                            "pub_date": pub_date,
                            "pub_ts": pub_ts,
                        }
                    )
                    if len(res) >= limit:
                        break
            return res
        except Exception:
            return []

    def fetch_fresh_news_for_symbols(self, symbols: List[str]) -> Dict[str, Any]:
        """仅针对本轮即将推送的 ETF，抓取【仅限当天】新发生（未分析过）的增量相关新闻 + 宏观快讯。"""
        self._prune_seen_news()
        today_str = datetime.now().strftime("%Y-%m-%d")
        raw_telegraphs = self._fetch_cls_telegraph(limit=60)
        # 严格限制只看当天发生的盘中新闻，绝不把多日前旧闻塞进当天分析
        telegraphs = [t for t in raw_telegraphs if not t.get("pub_date") or t.get("pub_date") == today_str]

        per_symbol: Dict[str, List[str]] = {}
        pending_fps: List[str] = []
        used_fps_this_round: set[str] = set()

        for sym in symbols:
            sym = str(sym).zfill(6)
            meta = self.etf_meta.get(sym, {})
            keywords = [str(k).lower() for k in meta.get("keywords", []) if k]
            name = str(meta.get("name", sym))
            matched: List[str] = []

            # 1. 从财联社实时电报中按行业关键词（含负向排除词）匹配新发生新闻
            for item in telegraphs:
                fp = _news_fingerprint(item["title"])
                with self._lock:
                    seen = fp in self._seen_news
                if seen:
                    continue
                raw_lower = item["raw"].lower()
                if _news_matches_etf(sym, meta, raw_lower):
                    tag = f"[{item['time']}|{item['source']}] {item['title']}"
                    matched.append(tag)
                    if fp not in used_fps_this_round:
                        pending_fps.append(fp)
                        used_fps_this_round.add(fp)
                    if len(matched) >= self.news_limit_per_symbol:
                        break

            # 2. 如果财联社匹配条数不足，补充东方财富单标的资讯
            if len(matched) < self.news_limit_per_symbol:
                em_items = self._fetch_symbol_news_em(sym, limit=6)
                for item in em_items:
                    fp = _news_fingerprint(item["title"])
                    with self._lock:
                        seen_em = fp in self._seen_news
                    if seen_em or fp in used_fps_this_round:
                        continue
                    matched.append(f"[{item['time']}|{item['source']}] {item['title']}")
                    pending_fps.append(fp)
                    used_fps_this_round.add(fp)
                    if len(matched) >= self.news_limit_per_symbol:
                        break

            per_symbol[sym] = matched

        # 3. 宏观/大盘增量快讯（从财联社最新电报取未看过的核心条）
        macro_fresh: List[str] = []
        for item in telegraphs:
            fp = _news_fingerprint(item["title"])
            with self._lock:
                seen_m = fp in self._seen_news
            if seen_m or fp in used_fps_this_round:
                continue
            macro_fresh.append(f"[{item['time']}|{item['source']}] {item['title']}")
            pending_fps.append(fp)
            used_fps_this_round.add(fp)
            if len(macro_fresh) >= self.macro_news_limit:
                break

        return {
            "per_symbol": per_symbol,
            "macro": macro_fresh,
            "pending_fingerprints": pending_fps,
            "markdown": self.format_fresh_news(per_symbol, macro_fresh),
        }

    def _fetch_market_breadth(self) -> Dict[str, Any]:
        """轻量获取 A 股全市场上涨/下跌/平盘家数（120 秒缓存，用于一眼识别“拉权重砸小盘”假红盘）。"""
        now = time.time()
        with self._lock:
            if self._breadth_cache and (now - self._breadth_cache_ts) < 120:
                return dict(self._breadth_cache)
        try:
            url = (
                "https://push2.eastmoney.com/api/qt/ulist.np/get"
                "?fltt=2&fields=f12,f104,f105,f106&secids=1.000001,0.399001"
            )
            resp = self._get_session().get(url, timeout=5)
            resp.raise_for_status()
            diff = resp.json().get("data", {}).get("diff") or []
            up = sum(int(_safe_float(r.get("f104"), 0.0) or 0) for r in diff)
            down = sum(int(_safe_float(r.get("f105"), 0.0) or 0) for r in diff)
            flat = sum(int(_safe_float(r.get("f106"), 0.0) or 0) for r in diff)
            if up + down > 0:
                res = {"up": up, "down": down, "flat": flat, "up_ratio_pct": round(up / (up + down) * 100.0, 1)}
                with self._lock:
                    self._breadth_cache = res
                    self._breadth_cache_ts = now
                return res
        except Exception as exc:
            logger.debug("全市场涨跌家数获取失败: %s", exc)
        with self._lock:
            return dict(self._breadth_cache) if self._breadth_cache else {}

    def fetch_intraday_minute_backfill(self, symbol: str) -> List[Dict[str, Any]]:
        """当程序盘中才启动导致本地分时轨迹不足时，秒拉腾讯当日 1 分钟分时抽样补全。"""
        sym = str(symbol).zfill(6)
        ex = self._exchange_prefix(sym, self.etf_meta.get(sym))
        full_code = f"{ex}{sym}"
        try:
            url = f"https://web.ifzq.gtimg.cn/appstock/app/minute/query?code={full_code}"
            resp = self._get_session().get(url, timeout=6)
            resp.raise_for_status()
            body = resp.json()
            node = body.get("data", {}).get(full_code, {})
            rows = (node.get("data") or {}).get("data") or []
            qt = (node.get("qt") or {}).get(full_code) or []
            pre_close = _safe_float(qt[4]) if len(qt) > 4 else None
            if not rows:
                return []
            # 按约 25 分钟步长均匀抽样 6 个关键时间点 + 最新点
            step = max(1, len(rows) // 6)
            picked = list(rows[::step])
            if rows[-1] != picked[-1]:
                picked.append(rows[-1])
            pts: List[Dict[str, Any]] = []
            for r in picked[-7:]:
                parts = str(r).split()
                if len(parts) < 2:
                    continue
                hm_raw = parts[0]
                hm = f"{hm_raw[:2]}:{hm_raw[2:4]}" if len(hm_raw) >= 4 else hm_raw
                p = _safe_float(parts[1])
                if p and p > 0:
                    pct = round((p - pre_close) / pre_close * 100.0, 2) if (pre_close and pre_close > 0) else 0.0
                    pts.append({"ts": time.time(), "time": hm, "price": round(p, 3), "pct": pct})
            return pts
        except Exception as exc:
            logger.debug("腾讯当日分时补拉失败 %s: %s", full_code, exc)
            return []

    def fetch_overnight_global_markets(self, intraday_live: bool = False) -> Dict[str, Any]:
        """拉取全球核心资产实时/隔夜涨跌幅：纳指、标普、恒指、恒生科技、纳指期货、COMEX黄金、WTI原油、离岸人民币。"""
        now = time.time()
        with self._lock:
            if intraday_live and self._global_cache and (now - self._global_cache_ts) < 60:
                return dict(self._global_cache)

        items: List[Dict[str, Any]] = []
        # 1. 腾讯美股与港股核心指数（单次请求同时拉全美股三大现货 + 恒指/恒生科技/恒生医疗，0 额外延迟）
        try:
            tc_codes = [
                ("usIXIC", "纳斯达克"),
                ("usINX", "标普500"),
                ("usDJI", "道琼斯"),
                ("hkHSI", "恒生指数"),
                ("hkHSTECH", "恒生科技"),
                ("hkHSHCI", "恒生医疗"),
            ]
            url = f"https://qt.gtimg.cn/q={','.join(c[0] for c in tc_codes)}"
            resp = self._get_session().get(url, timeout=6)
            resp.raise_for_status()
            resp.encoding = "gbk"
            label_map = dict(tc_codes)
            for line in resp.text.strip().splitlines():
                m = re.match(r'^v_([A-Za-z0-9]+)="([^"]*)";?', line.strip())
                if not m:
                    continue
                code, payload = m.group(1), m.group(2)
                if code not in label_map:
                    continue
                parts = payload.split("~")
                if len(parts) < 34:
                    continue
                price = _safe_float(parts[3])
                pct = _safe_float(parts[32])
                if price is not None and pct is not None:
                    items.append({"code": code, "name": label_map[code], "price": round(price, 2), "pct_chg": round(pct, 2)})
        except Exception as exc:
            logger.debug("腾讯外盘指数抓取失败: %s", exc)

        # 2. 新浪国际黄金、WTI 原油、纳指期货、离岸人民币实时联动
        try:
            sina_url = "https://hq.sinajs.cn/list=hf_NQ,hf_GC,hf_CL,fx_susdcnh"
            resp = self._get_session().get(sina_url, headers={"Referer": "https://finance.sina.com.cn"}, timeout=6)
            resp.raise_for_status()
            resp.encoding = "gbk"
            comm_labels = {"hf_NQ": "纳指期货", "hf_GC": "COMEX黄金", "hf_CL": "WTI原油"}
            for line in resp.text.strip().splitlines():
                m = re.match(r'^var hq_str_([A-Za-z0-9_]+)="([^"]*)";?', line.strip())
                if not m:
                    continue
                code, payload = m.group(1), m.group(2)
                parts = payload.split(",")
                if code in comm_labels and len(parts) >= 8:
                    price = _safe_float(parts[0])
                    prev_settle = _safe_float(parts[7])
                    if price and prev_settle and prev_settle > 0:
                        pct = (price - prev_settle) / prev_settle * 100.0
                        items.append({"code": code, "name": comm_labels[code], "price": round(price, 2), "pct_chg": round(pct, 2)})
                elif code == "fx_susdcnh" and len(parts) >= 4:
                    price = _safe_float(parts[1])
                    prev_c = _safe_float(parts[3])
                    if price and prev_c and prev_c > 0:
                        pct = (price - prev_c) / prev_c * 100.0
                        items.append({"code": code, "name": "离岸人民币", "price": round(price, 4), "pct_chg": round(pct, 2)})
        except Exception as exc:
            logger.debug("新浪国际商品/外汇抓取失败: %s", exc)

        if not items:
            md = "- 实时/隔夜外盘行情暂未获取到"
        else:
            fmt_parts = []
            for x in items:
                p_str = f"{x['price']:.4f}" if x["code"] == "fx_susdcnh" else f"{x['price']:.2f}"
                fmt_parts.append(f"{x['name']} `{p_str}` ({x['pct_chg']:+.2f}%)")
            md = "- " + " | ".join(fmt_parts)
        res = {"items": items, "markdown": md}
        if intraday_live and items:
            with self._lock:
                self._global_cache = res
                self._global_cache_ts = now
        return res

    def get_market_session_status(self) -> str:
        """返回精确的北京时间、美东时间以及 A 股 / 美股实时开休市状态，彻底杜绝自由问答时间幻觉。"""
        now_cn = datetime.now()
        weekdays = ["周一", "周二", "周三", "周四", "周五", "周六", "周日"]
        cn_hm = now_cn.hour * 100 + now_cn.minute
        if now_cn.weekday() >= 5 or not self.is_trading_day(now_cn):
            a_status = "休市（非交易日，A股ETF报价为上一交易日收盘价）"
        elif (930 <= cn_hm <= 1130) or (1300 <= cn_hm <= 1500):
            a_status = "盘中交易中"
        elif 1130 < cn_hm < 1300:
            a_status = "午间休市"
        else:
            a_status = "已收盘休市（A股ETF报价为最近收盘价）"

        # 计算美东时间（美股无午休：美东周一至周五 09:30-16:00 为常规盘）
        try:
            from zoneinfo import ZoneInfo

            now_us = datetime.now(ZoneInfo("America/New_York"))
        except Exception:
            # 兜底：3-10月近似夏令时 UTC-4（北京-12h），其余冬令时 UTC-5（北京-13h）
            offset_h = 12 if 3 <= now_cn.month <= 10 else 13
            now_us = now_cn - timedelta(hours=offset_h)

        us_hm = now_us.hour * 100 + now_us.minute
        if now_us.weekday() >= 5:
            us_status = "周末休市"
        elif 930 <= us_hm < 1600:
            us_status = "常规盘实时交易中（美股无午休，美东09:30-16:00连续交易）"
        elif 400 <= us_hm < 930:
            us_status = "盘前交易时段"
        elif 1600 <= us_hm < 2000:
            us_status = "盘后交易时段"
        else:
            us_status = "常规盘休市（美股期货电子盘交易中）"

        return (
            f"- 当前北京时间: {now_cn.strftime('%Y-%m-%d %H:%M')} ({weekdays[now_cn.weekday()]}) | A股状态: {a_status}\n"
            f"- 对应美东时间: {now_us.strftime('%Y-%m-%d %H:%M')} ({weekdays[now_us.weekday()]}) | 美股状态: {us_status}"
        )

    def fetch_overnight_news_bundle(
        self,
        held_symbols: Optional[List[str]] = None,
        max_catalyst_symbols: int = 8,
    ) -> Dict[str, Any]:
        """盘前专用：深度扫描近 20 小时内（前一晚至盘前）全量 7x24 快讯，筛选对 28 只自选 ETF 有催化的隔夜情报。"""
        self._prune_seen_news()
        held_set = {str(s).zfill(6) for s in (held_symbols or [])}
        cutoff_ts = time.time() - 20 * 3600
        raw_telegraphs = self._fetch_cls_telegraph(limit=self.overnight_news_scan_limit)
        # 严格过滤近 20 小时内的隔夜快讯，绝不翻出几天前旧闻
        telegraphs = [t for t in raw_telegraphs if not t.get("pub_ts") or float(t["pub_ts"]) >= cutoff_ts]

        per_symbol_all: Dict[str, List[str]] = {}
        pending_fps: List[str] = []
        used_fps: set[str] = set()

        # 扫描全部 28 只自选 ETF，按关键词匹配隔夜未读快讯
        for item in self.etf_pool:
            sym = str(item["symbol"]).zfill(6)
            name = str(item.get("name", sym))
            keywords = [str(k).lower() for k in item.get("keywords", []) if k]
            matched: List[str] = []
            for t in telegraphs:
                fp = _news_fingerprint(t["title"])
                with self._lock:
                    seen_ov = fp in self._seen_news
                if seen_ov:
                    continue
                raw_lower = t["raw"].lower()
                if _news_matches_etf(sym, item, raw_lower):
                    matched.append(f"[{t['time']}|{t['source']}] {t['title']}")
                    if fp not in used_fps:
                        pending_fps.append(fp)
                        used_fps.add(fp)
                    if len(matched) >= 4:
                        break
            if matched or sym in held_set:
                per_symbol_all[sym] = matched

        # 对已持仓标的额外拉一次东方财富个股资讯，确保不漏公告/隔夜消息
        for sym in held_set:
            existing = per_symbol_all.setdefault(sym, [])
            if len(existing) < 3:
                for em_item in self._fetch_symbol_news_em(sym, limit=4):
                    fp = _news_fingerprint(em_item["title"])
                    if fp in self._seen_news or fp in used_fps:
                        continue
                    existing.append(f"[{em_item['time']}|{em_item['source']}] {em_item['title']}")
                    pending_fps.append(fp)
                    used_fps.add(fp)
                    if len(existing) >= 4:
                        break

        # 排序：所有已持仓优先，再按命中新闻条数选出 Top N 催化标的
        ranked_syms = sorted(
            per_symbol_all.keys(),
            key=lambda s: (1 if s in held_set else 0, len(per_symbol_all.get(s, []))),
            reverse=True,
        )[: max(len(held_set), max_catalyst_symbols)]
        per_symbol_top = {s: per_symbol_all[s] for s in ranked_syms}

        # 提取隔夜外盘 & 宏观重点快讯（优先包含美股/纳指/美联储/油价/黄金/央行/A股/港股关键词）
        macro_kws = ("美股", "纳斯达克", "标普", "道指", "美联储", "降息", "原油", "油价", "黄金", "人民币", "港股", "中概", "央行", "英伟达", "半导体", "人工智能", "关税", "A股")
        macro_priority: List[str] = []
        macro_other: List[str] = []
        for t in telegraphs:
            fp = _news_fingerprint(t["title"])
            if fp in self._seen_news or fp in used_fps:
                continue
            line = f"[{t['time']}|{t['source']}] {t['title']}"
            if any(k in t["raw"] for k in macro_kws):
                macro_priority.append(line)
                pending_fps.append(fp)
                used_fps.add(fp)
            elif len(macro_other) < self.overnight_macro_limit:
                macro_other.append(line)
            if len(macro_priority) >= self.overnight_macro_limit:
                break

        macro_final = (macro_priority + macro_other)[: self.overnight_macro_limit]

        # 格式化隔夜标的明细文本
        sym_lines: List[str] = []
        for sym, news_list in per_symbol_top.items():
            meta = self.etf_meta.get(sym, {})
            rule = "T+0" if meta.get("is_t0") else "T+1"
            tag = "【已持仓】" if sym in held_set else "【观察池】"
            if news_list:
                sym_lines.append(f"**{tag}{meta.get('name', sym)}({sym}|{rule})**:")
                for n in news_list:
                    sym_lines.append(f"  - {n}")
            else:
                sym_lines.append(f"**{tag}{meta.get('name', sym)}({sym}|{rule})**: 隔夜暂无直接相关新消息")
        symbol_md = "\n".join(sym_lines) if sym_lines else "- 隔夜 28 只自选池均无直接关键词命中的新增电报"
        macro_md = "\n".join(f"- {m}" for m in macro_final) if macro_final else "- 暂无新增隔夜宏观快讯"

        return {
            "total_scanned": len(telegraphs),
            "catalyst_symbols": ranked_syms,
            "per_symbol": per_symbol_top,
            "macro": macro_final,
            "symbol_markdown": symbol_md,
            "macro_markdown": macro_md,
            "pending_fingerprints": pending_fps,
        }

    # ------------------------------------------------------------------
    # Markdown 格式化输出（低 Token 高密度）
    # ------------------------------------------------------------------
    @staticmethod
    def format_indices_summary(indices: List[Dict[str, Any]], market_breadth: Optional[Dict[str, Any]] = None) -> str:
        if not indices:
            return "- MISSING: 大盘实时指数暂未获取到"
        parts = []
        for idx in indices:
            parts.append(
                f"{idx['name']} `{idx['price']:.2f}` ({idx['pct_chg']:+.2f}%, 额{idx['amount_yi']:.0f}亿)"
            )
        line = "- " + " | ".join(parts)
        if market_breadth and (market_breadth.get("up", 0) + market_breadth.get("down", 0)) > 0:
            line += (
                f"\n- 两市广度: 上涨 `{market_breadth['up']}` 家 / 下跌 `{market_breadth['down']}` 家"
                f"（上涨占比 `{market_breadth.get('up_ratio_pct', 0):.1f}%`）"
            )
        return line

    @staticmethod
    def format_watchlist_breadth(quotes: Dict[str, Dict[str, Any]]) -> str:
        """28 只自选 ETF 全局强弱温度与板块轮动概览（让模型有全局横向视野）。"""
        if not quotes:
            return "- 暂无自选全局数据"
        vals = list(quotes.values())
        up = sum(1 for q in vals if float(q.get("pct_chg", 0.0)) > 0)
        dn = sum(1 for q in vals if float(q.get("pct_chg", 0.0)) < 0)
        flat = len(vals) - up - dn
        ordered = sorted(vals, key=lambda x: float(x.get("pct_chg", 0.0)), reverse=True)
        top3 = "、".join(f"{x['name']}({x['pct_chg']:+.2f}%)" for x in ordered[:3])
        bot3 = "、".join(f"{x['name']}({x['pct_chg']:+.2f}%)" for x in ordered[-3:][::-1])
        # 按板块算平均涨跌幅
        cat_vals: Dict[str, List[float]] = {}
        for q in vals:
            cat_vals.setdefault(str(q.get("category", "其他")), []).append(float(q.get("pct_chg", 0.0)))
        cat_avg = sorted(
            [(cat, sum(vs) / len(vs)) for cat, vs in cat_vals.items()],
            key=lambda x: x[1],
            reverse=True,
        )
        strong_cats = "、".join(f"{c}({v:+.2f}%)" for c, v in cat_avg[:3])
        weak_cats = "、".join(f"{c}({v:+.2f}%)" for c, v in cat_avg[-2:][::-1])
        return (
            f"- 28只自选温度: {up}涨 / {dn}跌 / {flat}平 | 领涨Top3: {top3} | 领跌Top3: {bot3}\n"
            f"- 板块轮动: 最强 [{strong_cats}] | 最弱 [{weak_cats}]"
        )

    @staticmethod
    def format_candidate_table(candidates: List[Dict[str, Any]]) -> str:
        if not candidates:
            return "（无候选 ETF）"
        lines = [
            "|状态|代码|名称|风险簇|制度|现价|涨跌%|动量排位(分/R²)|量比|MA5/20/60偏%|均线/MACD|RSI6/14(20日位)|ATR%|资金流|溢价/公允偏|触发原因|",
            "|---|---|---|---|---|---:|---:|---|---:|---|---|---:|---:|---|---|---|",
        ]
        for c in candidates:
            q = c["quote"]
            status = c["holding_label"]
            rule = "T+0" if q["is_t0"] else "T+1"
            cluster = q.get("risk_cluster") or q.get("category", "-")
            vr = f"{q['volume_ratio']:.2f}" if q.get("volume_ratio") is not None else "-"
            m5 = f"{q['ma5_dev_pct']:+.1f}" if q.get("ma5_dev_pct") is not None else "-"
            m20 = f"{q['ma20_dev_pct']:+.1f}" if q.get("ma20_dev_pct") is not None else "-"
            m60 = f"{q['ma60_dev_pct']:+.1f}" if q.get("ma60_dev_pct") is not None else "-"
            ma_s = f"{m5}/{m20}/{m60}"
            trend_s = f"{q.get('ma_alignment', '-')}/{q.get('macd_state', '-')}"
            rsi14_s = f"{q['rsi14']:.0f}" if q.get("rsi14") is not None else "-"
            rsi6_s = f"{q['rsi6']:.0f}" if q.get("rsi6") is not None else "-"
            p20_s = f"{q['pos_20d_pct']:.0f}%" if q.get("pos_20d_pct") is not None else "-"
            rsi = f"{rsi6_s}/{rsi14_s}({p20_s})"
            atr = f"{q['atr14_pct']:.2f}" if q.get("atr14_pct") is not None else "-"

            if q.get("mom_rank") is not None and q.get("mom_score") is not None:
                r2_s = f"{q['mom_r2']:.2f}" if q.get("mom_r2") is not None else "-"
                mom_s = f"#{q['mom_rank']}/{q.get('mom_total', 28)}({q['mom_score']:+.0f}/{r2_s})"
            else:
                mom_s = "-"

            flow_tag = q.get("share_flow_tag", "-")
            if q.get("share_chg_5d_pct") is not None:
                flow_s = f"{flow_tag}({q['share_chg_5d_pct']:+.1f}%)"
            elif q.get("main_inflow_pct") is not None:
                flow_s = f"{flow_tag}(主力{q['main_inflow_pct']:+.1f}%)"
            else:
                flow_s = "-"

            if q.get("premium_pct") is not None:
                prem = f"{q['premium_pct']:+.2f}%"
            else:
                prem = "MISSING" if q.get("is_cross_border") else "-"
            if q.get("fair_gap_pct") is not None:
                prem = f"{prem}/偏{q['fair_gap_pct']:+.1f}%"

            reasons = "、".join(c.get("reasons", [])) or "定时播报"
            if c.get("is_held") and c.get("effective_stop"):
                if c.get("hard_stop_hit"):
                    reasons = f"{reasons} | [硬止损已确认:{c['effective_stop']:.3f}]"
                elif c.get("stop_gap_pct") is not None:
                    reasons = f"{reasons} | [未破硬止损:{c['effective_stop']:.3f},还差{c['stop_gap_pct']:+.2f}%]"
            lines.append(
                f"|{status}|{q['symbol']}|{q['name']}|{cluster}|{rule}|{q['price']:.3f}|"
                f"{q['pct_chg']:+.2f}|{mom_s}|{vr}|{ma_s}|{trend_s}|{rsi}|{atr}|{flow_s}|{prem}|{reasons}|"
            )
        return "\n".join(lines)

    def format_fresh_news(self, per_symbol: Dict[str, List[str]], macro: List[str]) -> str:
        lines: List[str] = []
        for sym, items in per_symbol.items():
            name = self.etf_meta.get(sym, {}).get("name", sym)
            if items:
                lines.append(f"**{name}({sym}) 新增相关新闻**:")
                for it in items:
                    lines.append(f"  - {it}")
            else:
                lines.append(f"**{name}({sym})**: 本轮无新增相关新闻（此前旧闻已过滤）")
        if macro:
            lines.append("**大盘/宏观最新增量快讯**:")
            for m in macro:
                lines.append(f"  - {m}")
        else:
            lines.append("**大盘/宏观**: 本轮无新增快讯")
        return "\n".join(lines)

    def format_kline_and_tape_details(self, quotes: Dict[str, Dict[str, Any]], symbols: List[str]) -> str:
        """为重点候选 ETF 拼装近 7 日 K 线形态 + 支撑压力位 + 盘中分时（不足自动补拉）/五档盘口详情。"""
        blocks: List[str] = []
        for sym in symbols:
            sym_z = str(sym).zfill(6)
            q = quotes.get(sym_z)
            if not q:
                continue
            rule = "T+0" if q.get("is_t0") else "T+1"
            o, h, l, c = q["open"], q["high"], q["low"], q["price"]
            rng = max(h - l, 1e-6)
            upper_shadow = round((h - max(o, c)) / rng * 100)
            lower_shadow = round((min(o, c) - l) / rng * 100)
            candle_type = "阳线" if c > o else ("阴线" if c < o else "十字星")
            shadow_hint = ""
            if upper_shadow >= 40:
                shadow_hint += "·长上影"
            if lower_shadow >= 40:
                shadow_hint += "·长下影"

            ob = f"{q['order_book_ratio_pct']:+.1f}%" if q.get("order_book_ratio_pct") is not None else "-"
            vwap_s = f"{q['vwap']:.3f}({q['vwap_dev_pct']:+.2f}%)" if (q.get("vwap") and q.get("vwap_dev_pct") is not None) else "-"
            vr_s = f"{q['volume_ratio']:.2f}" if q.get("volume_ratio") is not None else "-"
            b1_a1 = f"买一{q['bid1']:.3f}/卖一{q['ask1']:.3f}" if (q.get("bid1") and q.get("ask1")) else "-"
            atr_s = f"{q['atr14_pct']:.2f}%" if q.get("atr14_pct") is not None else "-"
            sr_s = (
                f"5日[{q['low_5d']:.3f}~{q['high_5d']:.3f}] 20日[{q['low_20d']:.3f}~{q['high_20d']:.3f}] MA20={q['ma20']:.3f}"
                if (q.get("low_5d") and q.get("high_5d") and q.get("low_20d") and q.get("high_20d") and q.get("ma20"))
                else "-"
            )

            line1 = (
                f"**{q['name']}({q['symbol']}|{rule})** 今日实时K: 开{o:.3f}/高{h:.3f}/低{l:.3f}/现{c:.3f}"
                f"({candle_type}{shadow_hint}) | 额{q['amount_wan']:.0f}万(U量比{vr_s}) | 均价{vwap_s} | 委比{ob} | {b1_a1}\n"
                f"  - 趋势与关键位: {q.get('ma_alignment', '-')} / MACD({q.get('macd_state', '-')}) / ATR14={atr_s} | {sr_s}"
            )
            bars = q.get("recent_bars") or []
            if bars:
                bar_strs = []
                for b in bars[-7:]:
                    mark = "阳" if b["c"] >= b["o"] else "阴"
                    bar_strs.append(f"{b['date']}:收{b['c']:.3f}({b['pct']:+.1f}%,{mark},量{b['v']:.0f})")
                line2 = "  - 近7日K线: " + " | ".join(bar_strs)
            else:
                line2 = "  - 近7日K线: 暂无缓存"

            tape = q.get("intraday_tape") or []
            if len(tape) < 2:
                backfill = self.fetch_intraday_minute_backfill(sym_z)
                if len(backfill) >= 2:
                    tape = backfill
            if len(tape) >= 2:
                step = max(1, len(tape) // 6)
                sampled = list(tape[::step])
                if tape[-1] != sampled[-1]:
                    sampled.append(tape[-1])
                tape_s = " → ".join(f"{t['time']}:{t['price']:.3f}({t['pct']:+.1f}%)" for t in sampled[-7:])
                line3 = f"  - 盘中分时轨迹: {tape_s}"
                blocks.append("\n".join([line1, line2, line3]))
            else:
                blocks.append("\n".join([line1, line2]))

        return "\n".join(blocks) if blocks else "- 暂无 K 线与盘口详情"

    def format_market_leaderboard(self, snapshot: Dict[str, Any], held_symbols: Optional[set[str]] = None) -> str:
        """零 LLM 秒回：28 只自选实时涨跌榜 + 大盘 + 实时外盘 + 跨境溢价概览。"""
        held_set = held_symbols or set()
        quotes = snapshot.get("quotes", {})
        ordered = sorted(quotes.values(), key=lambda x: float(x.get("pct_chg", 0.0)), reverse=True)
        lines: List[str] = [
            f"**📊 A 股实时大盘** (`{snapshot.get('timestamp', '')[11:16]}`):",
            snapshot.get("indices_markdown", "-"),
            f"**🌍 港股/外盘/大宗联动**: {snapshot.get('global_markdown', '-').lstrip('- ')}",
            "---",
            "**🔥 领涨 Top 6**:",
        ]
        for q in ordered[:6]:
            tag = "📦" if q["symbol"] in held_set else ("🌐" if q["is_t0"] else "•")
            prem = f" 溢{q['premium_pct']:+.1f}%" if q.get("premium_pct") is not None else ""
            vr = f" 量比{q['volume_ratio']:.1f}" if q.get("volume_ratio") is not None else ""
            lines.append(f"{tag} **{q['name']}**(`{q['symbol']}`) `{q['price']:.3f}` (**{q['pct_chg']:+.2f}%**){vr}{prem}")
        lines.append("\n**❄️ 领跌 Top 6**:")
        for q in ordered[-6:][::-1]:
            tag = "📦" if q["symbol"] in held_set else ("🌐" if q["is_t0"] else "•")
            prem = f" 溢{q['premium_pct']:+.1f}%" if q.get("premium_pct") is not None else ""
            lines.append(f"{tag} **{q['name']}**(`{q['symbol']}`) `{q['price']:.3f}` (**{q['pct_chg']:+.2f}%**){prem}")
        lines.append("\n" + snapshot.get("watchlist_breadth_markdown", ""))
        lines.append("💡 发 `查 代码/名称` 秒看单只详表，发 `溢价` 专看跨境溢价，发 `盯盘 589160 <= 0.985` 设到价提醒喵~")
        return "\n".join(lines)

    def format_premium_board(self, snapshot: Dict[str, Any]) -> str:
        """零 LLM 秒回：7 只跨境 T+0 ETF 实时 IOPV 溢价监控表。"""
        quotes = snapshot.get("quotes", {})
        cb_rows = [q for q in quotes.values() if q.get("is_cross_border")]
        cb_rows.sort(key=lambda x: float(x.get("premium_pct") if x.get("premium_pct") is not None else -999), reverse=True)
        lines: List[str] = [
            f"**🌐 7 只跨境 T+0 ETF 实时溢价率** (`{snapshot.get('timestamp', '')[11:16]}` | 熔断线 `> +3.0%` 禁买):",
            f"**🌍 外盘联动**: {snapshot.get('global_markdown', '-').lstrip('- ')}",
            "---",
        ]
        for q in cb_rows:
            prem = q.get("premium_pct")
            if prem is None:
                badge = "❓ `MISSING(禁买)`"
            elif prem > 3.0:
                badge = f"🔴 **`{prem:+.2f}%`** (烫爪禁买)"
            elif prem > 1.5:
                badge = f"🟠 `{prem:+.2f}%` (偏高慎追)"
            else:
                badge = f"🟢 `{prem:+.2f}%` (合理区间)"
            lines.append(f"- **{q['name']}**(`{q['symbol']}`) 现价 `{q['price']:.3f}` (`{q['pct_chg']:+.2f}%`) | 溢价：{badge}")
        return "\n".join(lines)

    def format_single_etf_summary(self, snapshot: Dict[str, Any], symbol: str, pos: Optional[Dict[str, Any]] = None) -> str:
        """零 LLM 秒回：单只 ETF 全面盘口 + 均线/MACD/RSI/ATR + 近 5 日 K 线 + 持仓信息。"""
        sym = str(symbol).zfill(6)
        q = snapshot.get("quotes", {}).get(sym)
        if not q:
            return f"😿 暂未获取到 `{sym}` 的实时行情喵~"
        rule = "T+0 跨境" if q["is_t0"] else "T+1"
        prem_s = f" | 实时溢价 `{q['premium_pct']:+.2f}%`" if q.get("premium_pct") is not None else (
            " | 溢价 `MISSING`" if q.get("is_cross_border") else ""
        )
        lines = [
            f"**🔎 {q['name']} (`{sym}`)** | `{q['category']}` | `{rule}`",
            f"- 现价 **`{q['price']:.3f}`** (`{q['pct_chg']:+.2f}%` | 相对沪深300 `{q.get('alpha_vs_hs300_pct', 0.0):+.2f}%` | 10m速 `{q.get('surge_10m_pct', 0.0):+.2f}%`){prem_s}",
            f"- 盘口：开 `{q['open']:.3f}` / 高 `{q['high']:.3f}` / 低 `{q['low']:.3f}` | 额 `{q['amount_wan']:.0f}` 万 (U量比 `{q.get('volume_ratio') or '-'}`)",
            f"- 均价/委比：VWAP `{q.get('vwap') or '-'}` (`{q.get('vwap_dev_pct') or 0:+.2f}%`) | 五档委比 `{q.get('order_book_ratio_pct') or 0:+.1f}%`",
            f"- 技术面：`{q.get('ma_alignment', '-')}` | MACD `{q.get('macd_state', '-')}` | RSI `{q.get('rsi14') or '-'}` | ATR14 `{q.get('atr14_pct') or '-'}%` | 20日位 `{q.get('pos_20d_pct') or '-'}%`",
            f"- 关键参考位：MA5 `{q.get('ma5') or '-'}` / MA20 `{q.get('ma20') or '-'}` | 20日区间 `{q.get('low_20d') or '-'} ~ {q.get('high_20d') or '-'}`",
        ]
        if pos and int(pos.get("total_qty", 0)) > 0:
            avg_c = float(pos.get("avg_cost", q["price"]))
            pnl_pct = (q["price"] - avg_c) / avg_c * 100.0 if avg_c > 0 else 0.0
            lines.append(
                f"- 📦 **已持仓**：`{pos['total_qty']}` 份（可卖 `{pos['available_qty']}`）| 成本 `{avg_c:.3f}` (`{pnl_pct:+.2f}%`) | "
                f"止损 `{pos.get('stop_loss')}` / 移动保本 `{pos.get('trailing_stop') or '-'}` / 止盈 `{pos.get('take_profit')}`"
            )
        bars = q.get("recent_bars") or []
        if bars:
            b_str = " | ".join(f"{b['date']} `{b['c']:.3f}`({b['pct']:+.1f}%)" for b in bars[-5:])
            lines.append(f"- 近 5 日收盘：{b_str}")
        lines.append(f"💡 可发 `盯盘 {sym} <= {round(q['price'] * 0.985, 3):.3f}` 设低吸提醒，或直接问本喵「{q['name']}现在能买吗」喵~")
        return "\n".join(lines)

    @staticmethod
    def format_missing_sources(missing_sources: List[str]) -> str:
        if not missing_sources:
            return "- 无缺失源（行情与指标完整）"
        return "\n".join(f"- [MISSING] {m}" for m in missing_sources[:10])
