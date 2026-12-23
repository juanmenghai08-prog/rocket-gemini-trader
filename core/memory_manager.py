"""Module 2.5: 模型长期备忘录管理器 (memo/model_memory.md & memo/daily/ & memo/memory_changelog.md)。

核心设计（分层、自演进、防膨胀）：
1. memo/model_memory.md（核心工作记忆，自动注入每一次盘前、盘中、审慎复核、盘后与自由对话）：
   - 板块 1：主人画像与交易纪律（稳定底层原则）
   - 板块 2：近期市场主线与宏观环境认知（每日盘后随行情吐故纳新）
   - 板块 3：自选 ETF 股性与实战踩坑教训（从每日胜率验证与真实成交盈亏中不断沉淀）
   - 板块 4：主人人工叮嘱与待办备忘（飞书发「笔记/备忘」实时同步，AI 绝不可擅自删丢）
2. memo/daily/YYYY-MM-DD.md：每日 15:05 收盘复盘永久归档；
3. memo/memory_changelog.md：记录每次模型记忆自我更新的变更轨迹，主人随时可审阅。
"""

from __future__ import annotations

import logging
import os
import re
import threading
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

DEFAULT_MEMORY_SECTIONS: Dict[str, List[str]] = {
    "profile": [
        "默认小资金配置（免五 ETF 万一佣金、最低 0.10 元、免印花税，可在 .env 自定义本金与佣金），单笔最高 ≤ 50% 总资产，保留 ≥ 10 元现金缓冲，严禁给亏损持仓摊平补仓。",
        "低频波段风格：参考节奏约每周 5 次买卖（不设硬上限，特殊情况除外），一只 ETF 买入后可稳稳持有 5~6 天不折腾。",
        "决策权重：第一权重看大盘走向 + 近 7 日 K 线位置/量价/盘口 + 跨境溢价率 + 开仓逻辑；第二权重看盘中增量新闻（清醒认知新闻滞后，绝不追滞后利好，重点防利空与识破利好兑现）。",
        "严格区分 7 只 T+0 跨境 ETF 与 21 只 T+1 ETF（含 517380 创新药、159321 黄金股均为 T+1）；09:30~09:45 为开盘冷静观察窗；浮盈达 +5% 自动激活阶梯保本线，达 +8% 启动 ATR 吊灯动态锁利。",
    ],
    "market_regime": [
        "初始建档：暂无历史盘后归档，等待首个交易日 15:05 收盘后由大模型自动提炼近期市场主线与情绪周期。",
    ],
    "etf_lessons": [
        "跨境 T+0 ETF（如 513300 纳指、513310 中韩半导体）常出现高溢价，溢价超 3% 坚决不追高防溢价回落。",
        "28 只自选按 8 核心 + 20 卫星分层盯盘，同板块共振时优先观察核心主代表。",
    ],
    "human_notes": [
        "（暂未写入人工备忘；在飞书发「笔记 xxx」或「备忘 xxx」即可长期记在这里）",
    ],
}


class MemoryManager:
    """线程安全的模型备忘录与长期演进记忆管理器。"""

    def __init__(self, config: Dict[str, Any], base_dir: Path) -> None:
        self.config = config
        self.base_dir = base_dir
        self._lock = threading.RLock()

        paths_cfg = config.get("system", {}).get("paths", {})
        self.memo_dir: Path = base_dir / paths_cfg.get("memo_dir", "memo")
        self.memory_file: Path = base_dir / paths_cfg.get("model_memory_file", "memo/model_memory.md")
        self.daily_dir: Path = base_dir / paths_cfg.get("daily_memo_dir", "memo/daily")
        self.changelog_file: Path = base_dir / paths_cfg.get("memory_changelog_file", "memo/memory_changelog.md")

        self.memo_dir.mkdir(parents=True, exist_ok=True)
        self.daily_dir.mkdir(parents=True, exist_ok=True)
        rc = config.get("risk_control", {})
        self._init_capital: float = float(rc.get("initial_capital", 10000.0))
        self._comm_rate: float = float(rc.get("commission_rate", 0.0001))
        self._min_comm: float = float(rc.get("min_commission", 0.10))
        self._ensure_initialized()

    def _render_markdown(self, sections: Dict[str, List[str]], updated_at: Optional[str] = None) -> str:
        ts = updated_at or datetime.now().strftime("%Y-%m-%d %H:%M")

        def _fmt_list(items: List[str], fallback: str) -> str:
            cleaned = [str(x).strip().lstrip("-•* ").strip() for x in (items or []) if str(x).strip()]
            if not cleaned:
                cleaned = [fallback]
            return "\n".join(f"- {line}" for line in cleaned)

        return (
            f"# 🚀🐾 火箭喵喵·模型长期备忘录 (Model Memory)\n"
            f"> 最后更新：{ts} ｜ 本文件会自动注入每次盘前/盘中/审慎复核/盘后与自由对话，也可由主人直接编辑。\n\n"
            f"## 1. 主人画像与交易纪律\n"
            f"{_fmt_list(sections.get('profile', []), DEFAULT_MEMORY_SECTIONS['profile'][0])}\n\n"
            f"## 2. 近期市场主线与宏观环境认知\n"
            f"{_fmt_list(sections.get('market_regime', []), '暂无近期主线记录')}\n\n"
            f"## 3. 自选 ETF 股性与实战踩坑教训\n"
            f"{_fmt_list(sections.get('etf_lessons', []), '暂无实战教训记录')}\n\n"
            f"## 4. 主人人工叮嘱与待办备忘\n"
            f"{_fmt_list(sections.get('human_notes', []), DEFAULT_MEMORY_SECTIONS['human_notes'][0])}\n"
        )

    def _parse_sections(self, text: str) -> Dict[str, List[str]]:
        sections: Dict[str, List[str]] = {
            "profile": [],
            "market_regime": [],
            "etf_lessons": [],
            "human_notes": [],
        }
        current_key: Optional[str] = None
        for raw_line in (text or "").splitlines():
            line = raw_line.strip()
            if line.startswith("## 1."):
                current_key = "profile"
                continue
            if line.startswith("## 2."):
                current_key = "market_regime"
                continue
            if line.startswith("## 3."):
                current_key = "etf_lessons"
                continue
            if line.startswith("## 4."):
                current_key = "human_notes"
                continue
            if line.startswith("## "):
                current_key = None
                continue
            if current_key and line.startswith("- "):
                item = line[2:].strip()
                if item:
                    sections[current_key].append(item)

        if not sections["profile"]:
            sections["profile"] = list(DEFAULT_MEMORY_SECTIONS["profile"])
        return sections

    def _atomic_write(self, path: Path, content: str) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f"{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
        tmp.write_text(content, encoding="utf-8")
        os.replace(tmp, path)

    def _append_changelog(self, source: str, summary: str) -> None:
        ts = datetime.now().strftime("%Y-%m-%d %H:%M")
        line = f"- `[{ts}]` **{source}**：{summary.strip()}\n"
        try:
            if not self.changelog_file.exists():
                self.changelog_file.write_text(
                    "# 🧠 火箭喵喵·备忘录演进日志 (Memory Changelog)\n\n", encoding="utf-8"
                )
            with self.changelog_file.open("a", encoding="utf-8") as f:
                f.write(line)
        except OSError as exc:
            logger.error("写入备忘录演进日志失败: %s", exc)

    def _ensure_initialized(self) -> None:
        with self._lock:
            if not self.memory_file.exists():
                init_sections = {k: list(v) for k, v in DEFAULT_MEMORY_SECTIONS.items()}
                init_sections["profile"][0] = (
                    f"初始本金 {self._init_capital:.0f} RMB（ETF 佣金率 {self._comm_rate*10000:.1f}‱、最低 {self._min_comm:.2f} 元、免印花税），"
                    "单笔建议 ≤ 50% 总资产，保留 ≥ 10 元现金缓冲。"
                )
                self._atomic_write(self.memory_file, self._render_markdown(init_sections))
                self._append_changelog("系统初始化", "创建初始 4 板块结构化模型备忘录")
            if not self.changelog_file.exists():
                self.changelog_file.write_text(
                    "# 🧠 火箭喵喵·备忘录演进日志 (Memory Changelog)\n\n", encoding="utf-8"
                )

    def read_memory(self, max_chars: int = 2000) -> str:
        """读取最新备忘录全文供 Prompt 注入（带安全长度保护）。"""
        with self._lock:
            self._ensure_initialized()
            text = self.memory_file.read_text(encoding="utf-8").strip()
            if len(text) > max_chars:
                return text[: max_chars - 20].rstrip() + "\n...（记忆过长已截断）"
            return text

    def append_human_note(self, note: str) -> str:
        """飞书「笔记/备忘」实时同步至板块 4，保留最近 12 条。"""
        clean_note = re.sub(r"\s+", " ", str(note or "")).strip()[:120]
        if not clean_note:
            return ""
        tag = datetime.now().strftime("%m-%d")
        entry = f"[{tag}] {clean_note}"
        with self._lock:
            self._ensure_initialized()
            sections = self._parse_sections(self.memory_file.read_text(encoding="utf-8"))
            notes = [x for x in sections["human_notes"] if "暂未写入人工备忘" not in x]
            notes.append(entry)
            sections["human_notes"] = notes[-12:]
            self._atomic_write(self.memory_file, self._render_markdown(sections))
            self._append_changelog("主人备忘", clean_note)
        return entry

    def append_trade_lesson(self, lesson: str) -> None:
        """将显著实战盈亏或开仓教训即时沉淀至板块 3（保留最近 12 条，待盘后自动蒸馏）。"""
        clean = re.sub(r"\s+", " ", str(lesson or "")).strip()[:120]
        if not clean:
            return
        tag = datetime.now().strftime("%m-%d")
        entry = f"[{tag}] {clean}"
        with self._lock:
            self._ensure_initialized()
            sections = self._parse_sections(self.memory_file.read_text(encoding="utf-8"))
            lessons = sections["etf_lessons"]
            lessons.append(entry)
            sections["etf_lessons"] = lessons[-12:]
            self._atomic_write(self.memory_file, self._render_markdown(sections))
            self._append_changelog("实战沉淀", clean)

    def apply_evolved_memory(
        self,
        market_regime: List[str],
        etf_lessons: List[str],
        profile_updates: Optional[List[str]] = None,
        change_summary: str = "每日盘后自动蒸馏更新",
    ) -> str:
        """将大模型蒸馏后的最新认知更新至 model_memory.md（硬保护板块 4 主人人工叮嘱永不被误删）。"""
        with self._lock:
            self._ensure_initialized()
            current = self._parse_sections(self.memory_file.read_text(encoding="utf-8"))

            if profile_updates and len(profile_updates) >= 2:
                current["profile"] = [str(x).strip()[:110] for x in profile_updates if str(x).strip()][:6]
            if market_regime:
                current["market_regime"] = [str(x).strip()[:110] for x in market_regime if str(x).strip()][:6]
            if etf_lessons:
                current["etf_lessons"] = [str(x).strip()[:110] for x in etf_lessons if str(x).strip()][:8]
            # 板块 4（主人人工叮嘱）始终保留现有记录，防止模型改写时意外丢失
            new_md = self._render_markdown(current)
            self._atomic_write(self.memory_file, new_md)
            self._append_changelog("AI 自动演进", change_summary)
            return new_md

    def save_daily_archive(
        self,
        date_str: str,
        indices_markdown: str,
        watchlist_movers: str,
        review_stats: Dict[str, Any],
        valuation: Dict[str, Any],
        eod_summary: Dict[str, Any],
        memory_change: str = "",
    ) -> Path:
        """每日 15:05 落盘永久可读的当日复盘备忘档案：memo/daily/YYYY-MM-DD.md。"""
        today_st = review_stats.get("today_stats", {})
        roll_st = review_stats.get("rolling_stats", {})
        today_sigs = review_stats.get("today_signals") or []
        today_execs = review_stats.get("today_executions") or []

        lines: List[str] = [
            f"# 📅 {date_str} 火箭喵喵盘后复盘档案",
            f"- 归档时间：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
            "",
            "## 1. 收盘大盘与自选强弱",
            indices_markdown,
            watchlist_movers,
            "",
            "## 2. AI 盘后深度复盘",
            f"- **盘面复盘**：{eod_summary.get('market_summary', '-')}",
            f"- **持仓诊断**：{eod_summary.get('holding_review', '-')}",
            f"- **明日观察**：{eod_summary.get('tomorrow_plan', '-')}",
            f"- **喵喵寄语**：{eod_summary.get('meow_diary', '-')}",
            "",
            "## 3. 信号胜率与实盘成交",
            f"- 今日推荐信号：{today_st.get('count', 0)} 笔 | 胜率 {today_st.get('win_rate_pct', 0.0):.1f}% | 理论均收益 {today_st.get('avg_ret_pct', 0.0):+.2f}%",
            f"- 近 7 日滚动：{roll_st.get('count', 0)} 笔 | 胜率 {roll_st.get('win_rate_pct', 0.0):.1f}% | 理论均收益 {roll_st.get('avg_ret_pct', 0.0):+.2f}%",
        ]
        if today_sigs:
            lines.append("- **今日信号明细**：")
            for s in today_sigs:
                mark = "命中" if s["win"] else "未命中"
                lines.append(
                    f"  - [{mark}] {s['time']} {s['name']}({s['symbol']}) {s['action']} "
                    f"{s['ref_price']:.3f} -> {s['close_price']:.3f} ({s['effective_ret_pct']:+.2f}%)"
                )
        if today_execs:
            lines.append("- **今日实盘成交**：")
            for e in today_execs:
                act = "买入" if e.get("event") == "MANUAL_BUY" else "卖出"
                pnl_s = f" | 盈亏 {e['realized_pnl']:+.2f}" if "realized_pnl" in e else ""
                lines.append(
                    f"  - {str(e.get('timestamp', ''))[11:16]} {act} {e.get('name', '')}({e.get('symbol', '')}) "
                    f"{e.get('quantity', 0)}份 @ {float(e.get('price', 0)):.3f}{pnl_s}"
                )

        lines.extend(
            [
                "",
                "## 4. 收盘账本与记忆演进",
                f"- 总资产：{valuation['total_assets']:.2f} RMB | 可用现金：{valuation['cash_available']:.2f} RMB | 累计盈亏：{valuation['total_pnl']:+.2f} ({valuation['total_pnl_pct']:+.2f}%)",
                f"- **本日模型记忆更新**：{memory_change or '无重大变更'}",
            ]
        )

        target = self.daily_dir / f"{date_str}.md"
        with self._lock:
            self._atomic_write(target, "\n".join(lines) + "\n")
        return target
