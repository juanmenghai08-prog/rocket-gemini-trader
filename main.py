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

from core.command_router import FeishuCommandRouter
from core.feishu_bot import FeishuBot
from core.llm_brain import LLMBrain
from core.market_fetcher import MarketFetcher
from core.memory_manager import MemoryManager
from core.order_manager import PendingOrderManager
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
    """跨平台单实例进程锁（Windows msvcrt / Linux fcntl）：防止多开导致双倍推送与账本冲突。"""
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    f = lock_path.open("a+", encoding="utf-8")
    try:
        if sys.platform == "win32":
            import msvcrt

            f.seek(0)
            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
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
        self.orders = PendingOrderManager(config, BASE_DIR)
        self.router = FeishuCommandRouter(self)
        self._pending_order_ttl_min: int = self.orders.ttl_min

    # ------------------------------------------------------------------
    # 待执行军令与作战计划（委托给线程安全的 PendingOrderManager）
    # ------------------------------------------------------------------
    def _save_pending_orders(self, recs: List[Dict[str, Any]], quotes: Dict[str, Dict[str, Any]]) -> None:
        self.orders.save_orders(recs, quotes)

    def _load_pending_orders_split(self) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        return self.orders.load_split()

    def _load_pending_orders(self) -> List[Dict[str, Any]]:
        return self.orders.load_active()

    def _format_pending_orders_context(self) -> str:
        return self.orders.format_context()

    def _handle_cancel_pending(self, text: str) -> Tuple[str, str, str]:
        return self.router.handle_cancel_pending(text)

    def _handle_quick_ack_execution(self, text: str) -> Optional[Tuple[str, str, str]]:
        return self.router.handle_quick_ack_execution(text)

    def _update_intraday_plan_from_premarket(self, briefing: Dict[str, Any]) -> None:
        self.orders.update_from_premarket(briefing)

    def _update_intraday_plan_from_recs(self, recs: List[Dict[str, Any]]) -> None:
        self.orders.update_from_recs(recs)

    def _format_intraday_plan(self) -> str:
        return self.orders.format_plan(alerts=self.monitor.list_price_alerts())

    def _trade_dates_snapshot(self) -> Optional[set[str]]:
        with self.fetcher._lock:
            return set(self.fetcher._trade_cal_dates) or None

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

            # 盘前早报自动布控 AI 自主潜伏狙击线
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
                chat_id=target_chat_id,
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

            trade_dates = self._trade_dates_snapshot()
            review_stats = self.portfolio.evaluate_signal_review(quotes, days=7, trade_dates=trade_dates)
            pace_stats = self.portfolio.get_today_trade_quota_stats()
            valuation = self.portfolio.get_valuation(quotes, trade_dates=trade_dates)
            portfolio_summary = self.portfolio.format_portfolio_summary(quotes)

            # 组装 28 只自选 ETF 收盘领涨 / 领跌 Top 5 强弱榜
            sorted_q = sorted(quotes.values(), key=lambda x: float(x.get("pct_chg", 0.0)), reverse=True)
            top_up = "、".join(f"{x['name']}({x['pct_chg']:+.2f}%)" for x in sorted_q[:5])
            top_dn = "、".join(f"{x['name']}({x['pct_chg']:+.2f}%)" for x in sorted_q[-5:][::-1])
            watchlist_movers = f"- 领涨 Top5: {top_up or '-'}\n- 领跌 Top5: {top_dn or '-'}"

            t_st = review_stats["today_stats"]
            r_st = review_stats["rolling_stats"]
            rz_st = review_stats.get("realized_summary", {})
            review_summary = (
                f"- 本周实盘成交 {pace_stats['executed_this_week']} 笔（参考约 {pace_stats['weekly_target']} 笔/周）；"
                f"今日成交 {pace_stats['executed_today']} 笔。\n"
                f"- 今日即时信号(参考): {t_st['count']} 笔，胜率 {t_st['win_rate_pct']:.1f}%，净均收益 {t_st['avg_ret_pct']:+.2f}%。\n"
                f"- 近 7 日成熟波段信号(满1交易日·去重扣摩擦): {r_st['count']} 笔，胜率 {r_st['win_rate_pct']:.1f}%，净均收益 {r_st['avg_ret_pct']:+.2f}%。\n"
                f"- 近 7 日实盘平仓战绩: {rz_st.get('count', 0)} 笔，胜率 {rz_st.get('win_rate_pct', 0.0):.1f}%，已实现盈亏 {rz_st.get('total_pnl', 0.0):+.2f} 元。"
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

            # 仅在盘后 AI 总结成功（非超时降级）时蒸馏演进长期记忆，避免空话污染备忘录
            memory_change = ""
            if not eod_summary.get("fallback"):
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
            else:
                self.logger.warning("盘后 AI 总结降级，跳过本次长期记忆自动演进以防污染")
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
                    chat_id=target_chat_id,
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
            trade_dates = self._trade_dates_snapshot()
            eval_res = self.monitor.evaluate(
                quotes=quotes,
                portfolio_state=state,
                is_digest=is_digest,
                digest_label=digest_label,
                indices=snapshot.get("indices"),
                market_regime=snapshot.get("market_regime"),
                trade_dates=trade_dates,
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
            has_ai_trap_hit = bool(eval_res.get("has_ai_trap_hit"))
            # 防轰炸保护：
            # 1) 多日未上线处于静音模式时，仅放行【已持仓硬止损/移动保本吊灯线 + 主人自定义到价提醒】，其余静默；
            # 2) 非紧急常规盘中异动每日最多主动推 max_daily_alert_pushes 条（AI 到价潜伏线豁免每日限额）。
            if not force and not has_urgent and not has_custom_alert:
                if self.feishu.is_quiet_mode():
                    self.feishu.send_quiet_mode_notice_once()
                    self.logger.info("低打扰防轰炸模式：跳过非紧急推送 [%s]（仅保留持仓保命警报与自定义到价提醒）", eval_res["push_reason"])
                    return None
                if (not is_digest) and (not has_ai_trap_hit) and (not self.feishu.can_send_non_urgent_alert()):
                    self.logger.info("当日非紧急盘中异动推送已达上限(%d条)，跳过防刷屏", self.feishu.max_daily_alert_pushes)
                    return None

            candidates = eval_res["candidates"]
            push_reason = eval_res["push_reason"]
            candidate_symbols = [c["symbol"] for c in candidates]
            self.logger.info("命中推送条件 [%s] -> 候选标的: %s", push_reason, ", ".join(candidate_symbols))

            # 仅对本轮准备推送的 ETF 抓取新发生的相关增量新闻 + 拼装近 7 日 K 线与盘口详情
            fresh_news = self.fetcher.fetch_fresh_news_for_symbols(candidate_symbols)
            valuation = self.portfolio.get_valuation(quotes, trade_dates=trade_dates)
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

            # 消费已触达的 AI 狙击线/用户提醒，防止 2 分钟后重复触发
            if eval_res.get("hit_custom_alerts"):
                self.monitor.consume_triggered_alerts(eval_res["hit_custom_alerts"])

            # 自动布控本轮 AI 主脑与 CRO 给出的新潜伏狙击线（无需主人手动发「盯盘」）
            if analysis.get("ai_traps"):
                planted = self.monitor.sync_ai_traps(analysis["ai_traps"], self.portfolio.etf_meta, quotes=quotes)
                if planted:
                    self.logger.info("[AI自主潜伏] 本轮自动布控 %d 条狙击线", len(planted))

            # 自动执行 AI 盈利上移止损锁利（仅允许上移收紧，绝不放宽）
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

            # 跨日清空静默拦截记录
            today_str = datetime.now().strftime("%Y-%m-%d")
            if self._silent_blocks_date != today_str:
                self._silent_blocks_date = today_str
                self._silent_blocks_today = []

            # 【推送在精不在多 · 静默过审制】：
            # 非定时、非手动、非紧急持仓警报、非主人手动自定义提醒的盘中扫描（含 AI 潜伏线到价验盘），
            # 只有真正产出明确买卖军令（BUY/ADD/SELL/REDUCE/T1_LOCKED_ALERT）或动态上移止损锁利时才立刻弹窗；
            # 若 AI 验盘后选择观望或新布控了 AUTO_TRAP 潜伏线，则静默记账并留在定时简报汇总，零打扰！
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
                trap_tag = "🎯潜伏线触达(验盘未达标已撤销) " if has_ai_trap_hit else ""
                self._silent_blocks_today.append(f"{snapshot['timestamp'][11:16]} {trap_tag}{blocked_syms}")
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

            # 发军令前 1 秒轻量校准最新盘口现价（若分析耗时 >= 15 秒防止过时价格下发军令）
            actionable_recs = [
                r for r in recs if str(r.get("action", "")).upper() in {"BUY", "ADD", "SELL", "REDUCE"}
            ]
            if actionable_recs and (time.time() - self._last_snapshot_ts) >= 15.0:
                action_syms = [str(r["symbol"]).zfill(6) for r in actionable_recs]
                fresh_q = self.fetcher.fetch_quick_quotes(action_syms)
                for r in actionable_recs:
                    sym_z = str(r["symbol"]).zfill(6)
                    fq = fresh_q.get(sym_z)
                    if not fq:
                        continue
                    old_p = float(r.get("ref_price") or quotes.get(sym_z, {}).get("price") or 0.0)
                    new_p = float(fq["price"])
                    if old_p > 0 and new_p > 0:
                        drift_pct = (new_p - old_p) / old_p * 100.0
                        is_buy_r = str(r.get("action", "")).upper() in {"BUY", "ADD"}
                        if (is_buy_r and drift_pct >= 2.0) or ((not is_buy_r) and drift_pct <= -2.0):
                            warn_txt = f"发单前价格已漂移{drift_pct:+.2f}%({old_p:.3f}→{new_p:.3f})，请注意成交风险"
                            r["risk_note"] = (str(r.get("risk_note") or "") + "；" + warn_txt).strip("；")
                    r["ref_price"] = new_p
                    if sym_z in quotes:
                        quotes[sym_z].update(fq)
                    else:
                        quotes[sym_z] = fq

            # 推送到飞书前，持久化待执行军令（与卡片共用 compute_recommended_limit_price 确保价格 100% 一致）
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
                chat_id=target_chat_id,
            )
            if not force:
                self.feishu.record_push_event(
                    is_alert=(not is_digest and not has_urgent and not has_custom_alert and not has_ai_trap_hit)
                )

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
        """委托给解耦后的 FeishuCommandRouter 处理全部飞书文本指令与自由对话。"""
        return self.router.handle_message(raw_text, chat_id)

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
                cached = self.orders.get_recent_ai_rec(str(symbol).zfill(6))
                if cached:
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
                be_pct = self.portfolio.trailing_breakeven_pct
                ch_pct = self.portfolio.trailing_activate_pct
                body = (
                    f"🚀🐾 **收到买入！本喵已把它列入 2 分钟 VIP 重点盯盘名单喵~**{inherited_note}\n"
                    f"- 标的：**{rec['name']}** (`{rec['symbol']}`)\n"
                    f"- 成交：`{rec['quantity']}` 份 × `{rec['price']:.3f}` 元（免五佣金 `{rec['commission']:.2f}` 元）\n"
                    f"- 制度：{t_desc}\n"
                    f"- 持仓合计：`{pos['total_qty']}` 份（可卖 `{pos['available_qty']}` / 冻结 `{pos['locked_qty']}`），均价 `{pos['avg_cost']:.3f}`\n"
                    f"- 自动守护线：止损 `{pos['stop_loss']}` / 止盈 `{pos['take_profit']}`（浮盈达 `+{be_pct:.0f}%` 阶梯保本，`+{ch_pct:.0f}%` 启动 ATR 吊灯锁利）{thesis_line}\n"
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
    parser = argparse.ArgumentParser(description="Project Rocket-Meow v5.2 — 量化核心 + LLM 催化排雷 · 飞书 AI 双向记账 + 2分钟 ETF 盯盘")
    parser.add_argument("--config", type=str, default=str(BASE_DIR / "config" / "settings.yaml"))
    parser.add_argument("--scan-test", action="store_true", help="仅拉取一次实时大盘+28只ETF指标打印验收（不调LLM、不推飞书）")
    parser.add_argument("--backtest", action="store_true", help="运行本地历史回测引擎（基于 data/hist_cache.json 零网络验证）")
    parser.add_argument("--capital", type=float, default=None, help="配合 --backtest 指定回测初始本金（默认取 settings.yaml）")
    parser.add_argument("--fetch-days", type=int, default=0, help="配合 --backtest 在线拉取更长历史日线天数（0=纯离线）")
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
            bool(args.backtest),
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
        print("\n=== 量化大盘状态机 & 28 只 ETF 动量质量排位 (v5.0) ===")
        print(snap.get("quant_board_markdown", "-"))
        print(f"\n=== 28 只自选 ETF 实时快照（成功 {len(snap['quotes'])}/28 只，按动量排位排序）===")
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

    if args.backtest:
        from backtest import format_backtest_report, run_backtest

        report = run_backtest(config, BASE_DIR, initial_capital=args.capital, fetch_days=args.fetch_days)
        print(format_backtest_report(report))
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
    print("  🚀🐾 Project Rocket-Meow v5.2 (量化核心+LLM排雷 · AI双向记账)")
    print("  - 09:05 日切解冻 T+1 + 刷新 28只ETF(80日) & 3大指数(300日RSRS)K线 + ETF份额")
    print("  - 09:10 盘前总结（RSRS大盘状态 + 隔夜外盘公允估值 + 200条电报 + AI潜伏线）")
    print("  - 09:30-15:00 每 2 分钟盯盘（OLS×R²动量主线 · 两级防插针止损 · 吊灯锁利）")
    print("  - 10:30 / 14:00 每日 2 次盘中完整报告")
    print("  - 15:05 盘后收盘总结 + 成熟波段胜率 + 模型记忆自动演进")
    print("  - 飞书双向异步长连接（卡片按钮一键复命 / 复合句AI记账 / 撤回 / 静音）")
    print("============================================================")

    # 后台启动飞书双向 WebSocket 长连接（含交互卡片按钮回调）+ 前台运行 2 分钟定时盯盘调度器
    ws_started = app.feishu.start_ws_listener(
        app.handle_feishu_message,
        on_card_action=app.router.handle_card_action,
    )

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
    scheduler.add_job(
        app.run_monitor_cycle,
        CronTrigger(day_of_week="mon-fri", hour="15", minute="0", timezone=tz),
        kwargs={"is_digest": False},
        id="monitor_close",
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
        "Project Rocket-Meow v5.2 已启动 | 自选=%d只ETF (7 T+0 + 21 T+1) | 盘前早报=%s | 盘中每%d分钟盯盘 | 军令有效期=%d分钟 | 定时战报=%s | 收盘复盘=%s | 飞书双向长连接=%s",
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
