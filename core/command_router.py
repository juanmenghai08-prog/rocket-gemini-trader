"""Module 4.5: 飞书指令路由器与卡片按钮回调处理器（从 main.py 抽离解耦）.

核心改进 (v5.2)：
1. 按 `chat_id` 隔离对话历史（避免多群/私聊串话）；
2. 修复复合句记账被 `is_question` 吞掉的 Bug（「通信0.65卖了，下一步怎么看？」先记账再答疑）；
3. 收紧 `has_action_clue`，避免「通信成本有点高」等日常闲聊误触 Router 造成双 LLM 串行卡顿；
4. 异步长任务（早报/分析/复盘/整理记忆）统一包装错误与抢锁超时通知，绝不静默干等；
5. 支持飞书交互卡片按钮回调（`ack_all` 一键复命 / `cancel_all` 一键取消）。
"""

from __future__ import annotations

import logging
import re
import threading
from datetime import datetime
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

from core.feishu_bot import HELP_TEXT
from core.market_fetcher import _match_keyword

logger = logging.getLogger(__name__)


class FeishuCommandRouter:
    """飞书文本指令、自然语言 AI 路由、自由问答与卡片按钮回调统一处理器。"""

    def __init__(self, app: Any) -> None:
        self.app = app
        self._chat_lock = threading.Lock()
        self._chat_histories: Dict[str, List[Dict[str, str]]] = {}

    def _get_history(self, chat_id: str) -> List[Dict[str, str]]:
        key = chat_id or "__default__"
        with self._chat_lock:
            return list(self._chat_histories.get(key, []))

    def _append_history(self, chat_id: str, user_text: str, assistant_text: str) -> None:
        key = chat_id or "__default__"
        with self._chat_lock:
            hist = self._chat_histories.setdefault(key, [])
            hist.append({"role": "user", "content": user_text[:200]})
            hist.append({"role": "assistant", "content": assistant_text[:350]})
            if len(hist) > 10:
                del hist[:-10]

    def _run_async_report(self, chat_id: str, task_name: str, fn: Callable[[], Any]) -> None:
        """统一包装后台长任务：返回 None（如抢锁超时）或抛异常时立即向对应窗口发失败提示卡片。"""

        def _worker() -> None:
            try:
                res = fn()
                if res is None:
                    self.app.feishu.send_card(
                        f"⏳ {task_name}暂未完成",
                        f"本喵刚才执行 **{task_name}** 时上一轮扫描仍在忙或未拉到有效数据，请稍等 20~30 秒再试一次喵~",
                        template="orange",
                        chat_id=chat_id,
                    )
            except Exception as exc:
                logger.exception("异步执行 %s 异常: %s", task_name, exc)
                self.app.feishu.send_card(
                    f"❌ {task_name}执行失败",
                    f"执行 **{task_name}** 时遇到异常：{str(exc)[:80]}\n请稍后重试喵~",
                    template="red",
                    chat_id=chat_id,
                )

        threading.Thread(target=_worker, name=f"async-{task_name}", daemon=True).start()

    # ------------------------------------------------------------------
    # 卡片按钮回调（一键复命 / 一键作废军令）
    # ------------------------------------------------------------------
    def handle_card_action(self, action_value: Dict[str, Any], chat_id: str) -> Tuple[str, str]:
        """返回 (toast_type, toast_content) 并异步向对应会话发送确认卡片。"""
        cmd = str((action_value or {}).get("cmd") or "").strip().lower()
        if cmd == "ack_all":
            res = self.handle_quick_ack_execution("已执行 全部")
            if res is None:
                return "info", "当前无有效待执行军令或无法直接解析"
            r_title, r_body, r_tpl = res
            threading.Thread(
                target=self.app.feishu.send_card,
                args=(r_title, r_body),
                kwargs={"template": r_tpl, "chat_id": chat_id or None},
                daemon=True,
            ).start()
            t_type = "success" if r_tpl == "green" else ("warning" if r_tpl == "orange" else "info")
            return t_type, r_title.replace("🐾", "").strip()[:40]
        if cmd == "cancel_all":
            res = self.handle_cancel_pending("不执行 全部")
            r_title, r_body, r_tpl = res
            threading.Thread(
                target=self.app.feishu.send_card,
                args=(r_title, r_body),
                kwargs={"template": r_tpl, "chat_id": chat_id or None},
                daemon=True,
            ).start()
            return "info", r_title.replace("🐾", "").strip()[:40]
        return "info", "已收到按钮操作"

    # ------------------------------------------------------------------
    # 待执行军令快捷复命与取消
    # ------------------------------------------------------------------
    def handle_cancel_pending(self, text: str) -> Tuple[str, str, str]:
        active = self.app.orders.load_active()
        if not active:
            return ("ℹ️ 当前无有效待执行军令", "当前没有未过期的军令需要取消喵~", "grey")
        rest = re.sub(
            r"^(?:不执行|取消军令|放弃军令|跳过军令|作废军令|不买|不卖|放弃|跳过)\s*",
            "",
            text,
            flags=re.IGNORECASE,
        ).strip()
        if not rest or rest in {"全部", "all", "*"}:
            cnt = len(active)
            self.app.orders.write_orders([])
            return (
                "🗑️🐾 已作废全部待执行军令",
                f"收到喵！已将当前 `{cnt}` 笔待执行军令全部标记作废，不会再误触发复命。",
                "grey",
            )
        tokens = re.sub(r"[,，、;；:：]+", " ", rest).split()
        drop_indices: set[int] = set()
        for tok in tokens:
            if re.fullmatch(r"\d{6}", tok):
                for i, o in enumerate(active):
                    if str(o.get("symbol", "")).zfill(6) == tok:
                        drop_indices.add(i)
            elif re.fullmatch(r"[1-9]", tok) and int(tok) <= len(active):
                drop_indices.add(int(tok) - 1)
        if not drop_indices:
            return ("🤔 未识别要取消的军令编号", "请发 `不执行`（清空全部）或 `不执行 1` / `不执行 2` 喵~", "orange")
        dropped = [active[i] for i in sorted(drop_indices)]
        remaining = [o for i, o in enumerate(active) if i not in drop_indices]
        self.app.orders.write_orders(remaining)
        names = "、".join(f"{o.get('name', o['symbol'])}({o['symbol']})" for o in dropped)
        return ("🗑️🐾 已取消指定军令", f"收到喵！已作废：**{names}**（剩余有效军令 `{len(remaining)}` 笔）。", "grey")

    def handle_quick_ack_execution(self, text: str) -> Optional[Tuple[str, str, str]]:
        active, expired = self.app.orders.load_split()
        ttl_min = self.app.orders.ttl_min
        if not active:
            if expired:
                brief = "、".join(
                    f"{'买' if o.get('is_buy') else '卖'}{o.get('name', o['symbol'])}({o['symbol']})"
                    for o in expired[:4]
                )
                return (
                    f"⏰ 军令已超过 {ttl_min} 分钟自动作废",
                    (
                        f"上条军令（**{brief}**）已超过 **{ttl_min} 分钟**未回复，系统已按规定自动判为无效，避免误按过时价格记账喵~\n"
                        "💡 若你已经实际成交，直接用大白话报给本喵即可自动入账，例如：\n"
                        "- `通信和科创都卖了，0.652 和 1.330` 或 `卖了 159695 100 0.652`"
                    ),
                    "orange",
                )
            return (
                "ℹ️ 暂无有效待复命军令",
                f"近 {ttl_min} 分钟内没有未确认的军令喵~ 如需补记成交，直接发大白话（如「通信卖在 0.652」）或 `买了/卖了 代码 份数 价格` 即可。",
                "grey",
            )

        cleaned = re.sub(
            r"(?:已执行|执行完成|成交|搞定|下单了|已下单|复命|ok)",
            " ",
            text,
            flags=re.IGNORECASE,
        ).strip()
        cleaned_norm = re.sub(r"[,，、;；:：@价元!！]+", " ", cleaned).strip()

        if cleaned_norm in {"", "全部", "全执行", "全做了", "都执行了", "都做了", "全买", "全卖", "all"}:
            plan: List[Tuple[int, Optional[float]]] = [(i, None) for i in range(len(active))]
        else:
            if re.search(r"[\u4e00-\u9fffA-Za-z]", cleaned_norm):
                return None
            tokens = [t for t in cleaned_norm.split() if t]
            plan = []
            cur_idx: Optional[int] = None
            cur_price: Optional[float] = None
            for i_tok, tok in enumerate(tokens):
                next_tok = tokens[i_tok + 1] if i_tok + 1 < len(tokens) else ""
                matched_sym_idx: Optional[int] = None
                if re.fullmatch(r"\d{6}", tok):
                    for idx_o, o in enumerate(active):
                        if str(o.get("symbol", "")).zfill(6) == tok:
                            matched_sym_idx = idx_o
                            break
                if matched_sym_idx is not None:
                    if cur_idx is not None:
                        plan.append((cur_idx, cur_price))
                    cur_idx, cur_price = matched_sym_idx, None
                    continue

                is_valid_ord = re.fullmatch(r"[1-9]", tok) is not None and int(tok) <= len(active)
                next_is_decimal = bool(re.fullmatch(r"\d+\.\d+", next_tok))
                if is_valid_ord and (cur_idx is None or cur_price is not None or next_is_decimal):
                    if cur_idx is not None:
                        plan.append((cur_idx, cur_price))
                    cur_idx, cur_price = int(tok) - 1, None
                    continue

                if re.fullmatch(r"\d+(?:\.\d+)?", tok):
                    val = float(tok)
                    if cur_idx is None:
                        if len(active) == 1:
                            cur_idx, cur_price = 0, val
                        else:
                            return None
                    elif cur_price is None:
                        cur_price = val
                    else:
                        return None
                else:
                    return None
            if cur_idx is not None:
                plan.append((cur_idx, cur_price))

        if not plan:
            return None

        seen_indices: set[int] = set()
        results_ok: List[str] = []
        results_err: List[str] = []
        done_indices: set[int] = set()
        for idx_o, override_p in plan:
            if idx_o in seen_indices or idx_o < 0 or idx_o >= len(active):
                continue
            seen_indices.add(idx_o)
            chosen = active[idx_o]
            fill_price = override_p if (override_p and override_p > 0) else float(chosen["ref_price"])
            res = self.app._execute_feishu_trade(
                is_buy=bool(chosen["is_buy"]),
                symbol=str(chosen["symbol"]),
                quantity=int(chosen["quantity"]),
                price=fill_price,
                stop_loss=chosen.get("stop_loss"),
                take_profit=chosen.get("take_profit"),
                buy_thesis=str(chosen.get("thesis") or ""),
            )
            if isinstance(res, tuple) and res[2] == "red":
                results_err.append(f"❌ #{idx_o + 1} {chosen.get('name', chosen['symbol'])}：{res[1]}")
            else:
                done_indices.add(idx_o)
                side_cn = "买入" if chosen["is_buy"] else "卖出"
                results_ok.append(
                    f"✅ #{idx_o + 1} {side_cn} **{chosen.get('name', chosen['symbol'])}**(`{chosen['symbol']}`) "
                    f"`{chosen['quantity']}` 份 @ **`{fill_price:.3f}`**"
                )

        remaining = [o for i, o in enumerate(active) if i not in done_indices]
        self.app.orders.write_orders(remaining)

        val = self.app.portfolio.get_valuation(
            self.app._get_fresh_snapshot(need_premium=False, max_age_sec=60).get("quotes", {})
        )
        if len(plan) == 1 and len(results_ok) == 1 and not results_err:
            only_idx = next(iter(done_indices))
            chosen = active[only_idx]
            body = (
                f"{results_ok[0]}\n"
                f"- 最新可用现金：**`{val['cash_available']:.2f}`** 元 | 当前持仓：`{len(val['positions'])}` 只\n"
                + (f"- 剩余未复命军令：`{len(remaining)}` 笔\n" if remaining else "")
                + "💡 *若价格有误，发 `撤回` 可一键回滚喵~*"
            )
            return ("✅🐾 军令复命入账完成", body, "green" if chosen["is_buy"] else "orange")

        lines = [f"**已批量完成 `{len(results_ok)}` 笔军令复命入账喵！**"]
        lines.extend(results_ok)
        lines.extend(results_err)
        lines.append("---")
        lines.append(
            f"🐟 **最新账本**：总资产 `{val['total_assets']:.2f}` 元 | 可用现金 **`{val['cash_available']:.2f}`** 元 | 持仓 `{len(val['positions'])}` 只"
        )
        if remaining:
            lines.append(f"⏳ 还有 `{len(remaining)}` 笔有效军令待复命（不做可回 `不执行`）。")
        lines.append("💡 *若某笔价格有误，发 `撤回` 可逐笔回滚喵~*")
        return ("✅🐾 批量军令复命入账完成", "\n".join(lines), "green" if not results_err else "orange")

    # ------------------------------------------------------------------
    # 主分发入口
    # ------------------------------------------------------------------
    @staticmethod
    def _classify_message_routing(text: str, has_active_pending: bool) -> Tuple[bool, bool]:
        """返回 (should_route, is_question)。
        - 强成交/改账线索（如「通信0.65卖了，下一步怎么看？」）即使带问号也必须优先走 Router 记账；
        - 移除「成本/持有/现金/以后/更新」等日常高频词单独触发，杜绝普通闲聊双倍 LLM 串行卡顿。
        """
        is_question = any(
            q in text
            for q in (
                "?", "？", "吗", "么", "呢", "要不要", "能不能", "可以买", "可以卖",
                "值得", "怎么看", "为啥", "为什么", "建议", "帮我看", "追不追", "要不要追",
                "如果", "接下来", "下一步",
            )
        )
        has_num = bool(re.search(r"\d+(?:\.\d+)?", text))
        strong_trade_verbs = (
            "买了", "买入", "卖了", "卖出", "清了", "清仓", "平了", "平仓",
            "建仓", "加仓", "减仓", "已执行", "成交了", "已成交", "帮我记", "记一下",
            "记账", "撤回", "撤销", "同步账本", "止损调到", "止盈调到", "改止损", "改止盈",
            "均已卖出", "均已买入", "全卖了", "全清了", "都卖了", "都买了",
        )
        has_strong_trade_report = any(k in text for k in strong_trade_verbs) or (
            any(k in text for k in ("可用资金", "可用现金", "总市值")) and has_num
        )
        explicit_action_clues = (
            "不执行", "跳过", "放弃", "取消军令", "记住", "别再", "不要再",
            "复命", "执行", "同步", "校准", "修正", "止损", "止盈",
        )
        has_action_clue = has_strong_trade_report or any(k in text for k in explicit_action_clues)
        if has_strong_trade_report:
            return True, is_question
        should_route = (not is_question) and (
            has_action_clue or (has_active_pending and len(text) <= 36)
        )
        return should_route, is_question

    def handle_message(self, raw_text: str, chat_id: str) -> Union[str, Tuple[str, str, str]]:
        text = raw_text.strip()
        lower = text.lower()
        app = self.app

        # 1. 帮助
        if lower in {"帮助", "help", "/help", "菜单", "指令", "?"}:
            return ("📖🐾 火箭喵喵·指令清单", HELP_TEXT, "blue")

        # 1.2 执行官极速复命
        if re.match(
            r"^(?:已执行|执行完成|成交|搞定|下单了|已下单|复命|ok)(?:[\s,，、;；:：!！\d].*|$)",
            text,
            flags=re.IGNORECASE,
        ):
            ack_res = self.handle_quick_ack_execution(text)
            if ack_res is not None:
                return ack_res

        # 1.3 放弃/取消待执行军令
        if re.match(r"^(?:不执行|取消军令|放弃军令|跳过军令|作废军令)(?:[\s,，、\d].*|$)", text, flags=re.IGNORECASE):
            return self.handle_cancel_pending(text)

        # 1.5 免打扰开关
        if lower in {"静音", "勿扰", "免打扰", "暂停推送", "/mute"}:
            app.feishu.set_manual_quiet(True)
            return (
                "🌙🐾 已开启低打扰静音模式",
                "收到喵！已暂停常规早报/盘中/盘后推送。\n"
                "- 🛡️ 已持仓的**硬止损/移动保本吊灯线**与**自定义到价盯盘**仍会第一时间提醒；\n"
                "- ☀️ 随时发 `恢复推送` 即可重新开启完整播报喵~",
                "grey",
            )
        if lower in {"恢复推送", "解除静音", "取消静音", "开播", "/unmute"}:
            app.feishu.set_manual_quiet(False)
            return (
                "☀️🐾 已恢复完整盯盘播报",
                "元气满格回来啦喵！盘前早报、10:30/14:00 盘中报告、15:05 盘后总结与盘中狙击预警已全部恢复~",
                "green",
            )

        # 1.6 误记后悔药
        if lower in {"撤回", "撤销", "回滚", "undo", "/undo"}:
            try:
                res = app.portfolio.undo_last_action()
                return (
                    "↩️🐾 记账已一键撤回",
                    (
                        f"搞定喵！已回滚最近一笔操作：**{res['reverted_desc']}**（原操作时间 `{res['reverted_time']}`）\n"
                        f"- 回滚后可用现金：`{res['cash_after']:.2f}` 元 | 当前持仓：`{res['positions_count']}` 只\n"
                        "发 `持仓` 可立即核对最新账本喵~"
                    ),
                    "orange",
                )
            except Exception as exc:
                return ("😿 无法撤回", f"撤回失败喵：{exc}", "grey")

        # 2. 查持仓
        if lower in {"持仓", "查持仓", "资产", "账户", "账本", "我的持仓", "/portfolio"}:
            snap = app._get_fresh_snapshot(need_premium=False, max_age_sec=30)
            return ("📦🐾 我的小鱼干账本", app.portfolio.format_feishu_portfolio_reply(snap.get("quotes")), "turquoise")

        # 2.2 秒看行情榜
        if lower in {"行情", "榜单", "自选", "涨跌榜", "大盘", "/market"}:
            snap = app._get_fresh_snapshot(need_premium=True, max_age_sec=30)
            held = set(app.portfolio.get_state_snapshot().get("positions", {}).keys())
            return ("📊🐾 28只自选实时行情榜", app.fetcher.format_market_leaderboard(snap, held_symbols=held), "wathet")

        # 2.3 秒看跨境溢价表
        if lower in {"溢价", "溢价率", "跨境", "跨境溢价", "/premium"}:
            snap = app._get_fresh_snapshot(need_premium=True, max_age_sec=60)
            return ("🌐🐾 跨境 T+0 实时溢价监控", app.fetcher.format_premium_board(snap), "indigo")

        # 2.4 秒查单只 ETF
        query_m = re.match(r"^(?:查|查询|看看|看下|行情)\s+(\S+)$", text, flags=re.IGNORECASE)
        if query_m:
            sym = app.portfolio.resolve_symbol(query_m.group(1))
            if not sym:
                return ("😿 未找到标的", f"28 只自选 ETF 里没找到 `{query_m.group(1)}` 喵~ 发 `行情` 可看全池代码。", "grey")
            need_p = bool(app.portfolio.etf_meta.get(sym, {}).get("is_cross_border"))
            snap = app._get_fresh_snapshot(need_premium=need_p, max_age_sec=30)
            pos = app.portfolio.get_state_snapshot().get("positions", {}).get(sym)
            return (
                f"🔎🐾 {app.portfolio.etf_meta[sym]['name']} 实时速查",
                app.fetcher.format_single_etf_summary(snap, sym, pos=pos),
                "blue",
            )

        # 2.45 动态自选池管理（仅当宿主启用了动态自选池方法时生效，兼容开源版 github/）
        if lower in {"自选池", "自选列表", "监控列表", "watchlist", "/watchlist"}:
            t0_list = [f"`{x['symbol']}` {x['name']}" for x in app.fetcher.etf_pool if x.get("is_t0")]
            t1_list = [f"`{x['symbol']}` {x['name']}" for x in app.fetcher.etf_pool if not x.get("is_t0")]
            tip = "💡 发 `加自选 510300`（跨境可加 `T+0`）或 `删自选 510300` 随时热更新监控池喵~" if hasattr(app, "_add_watchlist_symbol") else ""
            body = (
                f"当前共监控 **`{len(app.fetcher.etf_pool)}`** 只场内 ETF：\n"
                f"**🌐 T+0 跨境/港美股（{len(t0_list)} 只）**：\n" + "、".join(t0_list or ["无"]) + "\n\n"
                f"**📈 T+1 A股/跨市场（{len(t1_list)} 只）**：\n" + "、".join(t1_list or ["无"])
                + (f"\n\n{tip}" if tip else "")
            )
            return ("📋🐾 当前自选 ETF 监控池", body, "indigo")

        if hasattr(app, "_add_watchlist_symbol"):
            add_wl_m = re.match(r"^(?:加自选|添加自选|新增自选|add)\s+(\d{6})(?:\s+(T\+0|T\+1|t0|t1))?(?:\s+(.+))?$", text, flags=re.IGNORECASE)
            if add_wl_m:
                code = add_wl_m.group(1)
                t_flag = (add_wl_m.group(2) or "").upper()
                force_t0 = True if t_flag in {"T+0", "T0"} else (False if t_flag in {"T+1", "T1"} else None)
                custom_name = (add_wl_m.group(3) or "").strip()
                return app._add_watchlist_symbol(code, force_t0=force_t0, custom_name=custom_name)

            del_wl_m = re.match(r"^(?:删自选|删除自选|移除自选|remove)\s+(\S+)$", text, flags=re.IGNORECASE)
            if del_wl_m:
                sym = app.portfolio.resolve_symbol(del_wl_m.group(1))
                if not sym:
                    return ("😿 未找到标的", f"当前自选池中没有 `{del_wl_m.group(1)}` 喵~", "grey")
                return app._remove_watchlist_symbol(sym)

        # 2.5 查看潜伏线 / 自定义盯盘
        if lower in {"盯盘清单", "提醒清单", "我的盯盘", "价格提醒", "潜伏线", "狙击线", "/alerts", "/traps"}:
            alerts = app.monitor.list_price_alerts()
            if not alerts:
                return (
                    "🎯🐾 本喵当前潜伏狙击线清单",
                    "本喵当前尚未布控潜伏线，将在下次盘前早报 / 盘中巡检时根据 K 线与大盘自动埋伏高盈亏比价位喵~",
                    "blue",
                )
            lines = ["**🎯 本喵每 2 分钟正在死死盯控的潜伏狙击线**："]
            for a in alerts:
                src_badge = "🎯AI自主潜伏" if a.get("source") == "ai" else "⏰手动提醒"
                note_s = f"（{a['note']}）" if a.get("note") else ""
                lines.append(
                    f"- `{src_badge}` **{a['name']}** (`{a['symbol']}`) `{a['op']} {float(a['target_price']):.3f}`{note_s} · `{a.get('created_at', '')}`"
                )
            lines.append("\n💡 本喵会在早报/盘中自动更新和清理过期狙击线；如需手动清除可发 `取消盯盘 代码`。")
            return ("🎯🐾 本喵当前潜伏狙击线清单", "\n".join(lines), "blue")

        cancel_alert_m = re.match(r"^(?:取消盯盘|删除盯盘|取消提醒)\s*(\S*)$", text)
        if cancel_alert_m:
            target = cancel_alert_m.group(1).strip()
            if not target or target in {"全部", "all", "*"}:
                cnt = app.monitor.remove_price_alert(None)
                return ("⏰🐾 盯盘提醒已清空", f"已清空全部 `{cnt}` 条自定义价格盯盘提醒喵~", "grey")
            sym = app.portfolio.resolve_symbol(target)
            if not sym:
                return ("😿 未找到标的", f"28 只自选里没找到 `{target}` 喵~", "grey")
            cnt = app.monitor.remove_price_alert(sym)
            return ("⏰🐾 盯盘提醒已取消", f"已取消 **{app.portfolio.etf_meta[sym]['name']}**(`{sym}`) 的 `{cnt}` 条价格提醒喵~", "grey")

        alert_m = re.match(
            r"^(?:盯盘|提醒|价格提醒|警报)\s+(\S+)\s*(<=|>=|<|>|跌破|低于|低吸|突破|高于|涨破)\s*(\d+(?:\.\d+)?)(?:\s+(.+))?$",
            text,
        )
        if alert_m:
            sym = app.portfolio.resolve_symbol(alert_m.group(1))
            if not sym:
                return ("😿 未找到标的", f"28 只自选里没找到 `{alert_m.group(1)}` 喵~", "grey")
            op_raw = alert_m.group(2)
            tgt_p = float(alert_m.group(3))
            note = (alert_m.group(4) or "").strip()
            name = str(app.portfolio.etf_meta[sym].get("name", sym))
            item = app.monitor.add_price_alert(sym, op_raw, tgt_p, name=name, note=note)
            note_line = f"\n- 备注：{item['note']}" if item.get("note") else ""
            return (
                "⏰🐾 自定义价格盯盘已生效",
                f"收到喵！本喵每 2 分钟都会死死盯住 **{name}** (`{sym}`)：\n"
                f"- 触发条件：现价 **`{item['op']} {item['target_price']:.3f}`** 元{note_line}\n"
                "- 一旦触达立刻弹窗并自动请 AI 做一次深度复核喵！发 `盯盘清单` 可随时查看。",
                "green",
            )

        # 3. 异步报告命令（统一带失败/超时通知）
        if lower in {"早报", "盘前", "盘前早报", "隔夜", "隔夜消息", "/premarket"}:
            self._run_async_report(
                chat_id,
                "盘前隔夜早报",
                lambda: app.run_premarket_briefing(force=True, target_chat_id=chat_id),
            )
            return ("🌅🐾 正在整理盘前早报", "🚀🐾 收到喵！本喵正在拉取隔夜外盘和 200 条电报，整理完毕马上送到当前窗口~", "wathet")

        if lower in {"分析", "扫描", "立即扫描", "立即分析", "盘面", "战报", "/scan"}:
            self._run_async_report(
                chat_id,
                "实时扫盘分析",
                lambda: app.run_monitor_cycle(
                    is_digest=True,
                    digest_label="🚀🐾 火箭喵喵·手动实时战报",
                    force=True,
                    target_chat_id=chat_id,
                ),
            )
            return ("🚀🐾 正在实时扫盘分析", "🚀🐾 火箭喵喵起飞啦！正在扫描大盘、外盘、28 只自选与增量新闻，马上把战报卡片送到当前窗口~", "blue")

        if lower in {"复盘", "胜率", "战绩", "收盘复盘", "盘后", "盘后总结", "/review"}:
            self._run_async_report(
                chat_id,
                "盘后收盘复盘",
                lambda: app.run_eod_review(force=True, target_chat_id=chat_id),
            )
            return ("📊🐾 正在生成盘后复盘", "📊🐾 收到喵！本喵正在汇总今日收盘强弱、持仓诊断与成熟胜率，卡片马上送到当前窗口~", "purple")

        # 4.6 长期备忘录
        if lower in {"备忘录", "记忆", "查看记忆", "模型记忆", "/memo"}:
            return ("🧠🐾 模型长期备忘录", app.memory.read_memory(max_chars=2500), "indigo")

        if lower in {"整理记忆", "更新记忆", "蒸馏记忆", "/evolve"}:

            def _do_evolve() -> Optional[bool]:
                cur_mem = app.memory.read_memory()
                snap = app.fetcher.fetch_realtime_snapshot(prev_prices=app.monitor.prev_prices, fetch_premium=False)
                rev = app.portfolio.evaluate_signal_review(snap.get("quotes", {}), days=7)
                evolved = app.brain.evolve_model_memory(
                    current_time=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    current_memory=cur_mem,
                    market_and_movers=snap.get("indices_markdown", "-"),
                    eod_summary={
                        "market_summary": app._last_report_summary or "手动触发整理",
                        "holding_review": "-",
                        "tomorrow_plan": "-",
                    },
                    review_details=f"成熟波段信号: {rev['rolling_stats']} | 实盘落袋: {rev.get('realized_summary', {})}",
                )
                if not evolved:
                    return None
                app.memory.apply_evolved_memory(
                    market_regime=evolved["market_regime"],
                    etf_lessons=evolved["etf_lessons"],
                    change_summary=evolved["change_summary"],
                )
                app.feishu.send_card(
                    "🧠🐾 模型备忘录整理完成",
                    f"**本次演进**：{evolved['change_summary']}\n---\n{app.memory.read_memory(max_chars=2000)}",
                    template="turquoise",
                    chat_id=chat_id,
                )
                return True

            self._run_async_report(chat_id, "模型记忆蒸馏", _do_evolve)
            return "🧠🐾 收到喵！本喵正在把近期经验重新整理蒸馏进 `memo/model_memory.md`，马上把整理结果发给你~"

        # 5. 人工笔记
        note_m = re.match(r"^(?:笔记|复盘|备忘|note)\s+(.+)$", text, flags=re.IGNORECASE)
        if note_m:
            note = note_m.group(1).strip()
            app.portfolio.record_human_journal({"event": "MANUAL_NOTE", "note": note})
            app.memory.append_human_note(note)
            return f"📝 本喵已经写进 `memo/model_memory.md` 长期备忘录啦，以后每次做判断都会牢记喵：\n> {note}"

        # 6. 校准现金
        cash_m = re.match(r"^(?:现金|可用现金|同步现金|资金|cash)\s*[:：=]?\s*(\d+(?:\.\d+)?)$", text, flags=re.IGNORECASE)
        if cash_m:
            amt = float(cash_m.group(1))
            res = app.portfolio.set_cash(amt)
            return f"🐟 收到喵！小鱼干可用现金已校准为 `{res['cash_available']:.2f}` 元！"

        # 7. 修改止损止盈
        sltp_m = re.match(
            r"^(?:止损止盈|设置止损止盈|改止损止盈|止损)\s+(\S+)\s+(\d+(?:\.\d+)?)\s+(\d+(?:\.\d+)?)$",
            text,
        )
        if sltp_m:
            sym = app.portfolio.resolve_symbol(sltp_m.group(1))
            if not sym:
                return f"😿 28 只自选 ETF 里没找到 `{sltp_m.group(1)}` 喵~"
            try:
                res = app.portfolio.update_sl_tp(sym, stop_loss=float(sltp_m.group(2)), take_profit=float(sltp_m.group(3)))
                return (
                    f"🛡️ 搞定喵！已更新 **{res['name']}** (`{sym}`) 守护线：\n"
                    f"- 止损位：`{res['stop_loss']:.3f}` | 止盈位：`{res['take_profit']:.3f}`\n"
                    "本喵每 2 分钟都会帮主人盯住这两条线！"
                )
            except Exception as exc:
                return f"😿 修改失败喵：{exc}"

        # 7.5 结构化买入/卖出
        trade_m = re.match(
            r"^(买了|买入|建仓|加仓|buy|卖了|卖出|减仓|清仓|sell)\s+(\S+)\s+(\d+)\s*(?:份|股)?\s*[@价]?\s*(\d+(?:\.\d+)?)",
            text,
            flags=re.IGNORECASE,
        )
        if trade_m:
            verb = trade_m.group(1).lower()
            is_buy = verb in {"买了", "买入", "建仓", "加仓", "buy"}
            sym = app.portfolio.resolve_symbol(trade_m.group(2))
            qty = int(trade_m.group(3))
            price = float(trade_m.group(4))
            sl, tp, thesis = app._parse_sl_tp_extras(text)
            if not sym:
                return f"❌ 未在你的 28 只自选 ETF 中识别到 `{trade_m.group(2)}`，请核对代码或名称。"
            res_t = app._execute_feishu_trade(is_buy, sym, qty, price, sl, tp, thesis)
            if not (isinstance(res_t, tuple) and res_t[2] == "red"):
                app.orders.remove_matching(sym, is_buy)
            return res_t

        # 8. AI 统一指令解析与安全写账路由
        active_pending, _ = app.orders.load_split()
        should_route, is_question = self._classify_message_routing(text, bool(active_pending))
        if should_route:
            state_now = app.portfolio.get_state_snapshot()
            snap_quotes = app._last_snapshot.get("quotes", {}) if app._last_snapshot else {}
            hist_copy = self._get_history(chat_id)
            routed = app.brain.route_user_instruction(
                user_text=text,
                portfolio_state=state_now,
                pending_orders_context=app.orders.format_context(),
                live_quotes=snap_quotes,
                chat_history=hist_copy,
            )
            if routed:
                ai_exec_res = self._execute_ai_routed_actions(routed, text)
                if ai_exec_res is not None:
                    # 复合句（如「通信0.65卖了，下一步怎么看？」）记账完成后自动补充简短回答
                    if is_question and str(routed.get("mode", "")).upper() == "EXECUTE_ACTIONS":
                        try:
                            follow_up = self._handle_ai_chat(text, chat_id)
                            ai_exec_res = (
                                ai_exec_res[0],
                                f"{ai_exec_res[1]}\n---\n**💬 追问解答**：\n{follow_up}",
                                ai_exec_res[2],
                            )
                        except Exception:
                            pass
                    self._append_history(chat_id, text, f"[{ai_exec_res[0]}] {ai_exec_res[1][:260]}")
                    return ai_exec_res
            else:
                fb = self._fallback_parse_portfolio_sync(text)
                if fb:
                    return self._execute_feishu_portfolio_sync(fb)

        # 9. 自由 AI 对话
        reply_text = self._handle_ai_chat(text, chat_id)
        return ("💬🐾 火箭喵喵·盘面问答", reply_text, "blue")

    def _execute_ai_routed_actions(self, routed: Dict[str, Any], raw_text: str) -> Optional[Tuple[str, str, str]]:
        app = self.app
        mode = str(routed.get("mode", "CHAT_ONLY")).strip().upper()
        if mode == "NEED_CLARIFICATION":
            q = str(
                routed.get("clarify_question")
                or "主人，这条记账指令还缺一点关键信息（比如成交价或标的），麻烦补充一句本喵立刻入账喵~"
            ).strip()
            return ("🤔🐾 请主人确认一下细节", q, "orange")
        if mode != "EXECUTE_ACTIONS":
            return None

        actions = routed.get("actions") or []
        if not isinstance(actions, list) or not actions:
            return None

        active_orders, expired_orders = app.orders.load_split()
        pending_syms = [str(o.get("symbol", "")).zfill(6) for o in active_orders]
        ok_lines: List[str] = []
        err_lines: List[str] = []
        touched_ledger = False

        for act in actions[:10]:
            if not isinstance(act, dict):
                continue
            atype = str(act.get("type", "")).strip().upper()

            if atype == "ACK_PENDING":
                if not active_orders:
                    if expired_orders:
                        err_lines.append(
                            f"⏰ 军令已超过 {app.orders.ttl_min} 分钟自动作废，无法按旧军令复命；请直接报标的与实际成交价"
                        )
                    else:
                        err_lines.append("ℹ️ 当前没有有效待执行军令")
                    continue
                target_idx: Optional[int] = None
                raw_idx = act.get("index")
                raw_sym = app.portfolio.resolve_symbol(str(act.get("symbol") or ""), preferred_symbols=pending_syms)
                if raw_idx is not None:
                    try:
                        idx_i = int(raw_idx) - 1
                        if 0 <= idx_i < len(active_orders):
                            target_idx = idx_i
                    except (TypeError, ValueError):
                        pass
                if target_idx is None and raw_sym:
                    for i, o in enumerate(active_orders):
                        if str(o.get("symbol", "")).zfill(6) == raw_sym:
                            target_idx = i
                            break
                if target_idx is None and len(active_orders) == 1:
                    target_idx = 0
                if target_idx is None:
                    err_lines.append("⚠️ 未匹配到对应的有效待执行军令")
                    continue
                chosen = active_orders[target_idx]
                try:
                    p_ov = float(act["price"]) if act.get("price") is not None else 0.0
                except (TypeError, ValueError):
                    p_ov = 0.0
                fill_p = p_ov if p_ov > 0 else float(chosen["ref_price"])
                res = app._execute_feishu_trade(
                    is_buy=bool(chosen["is_buy"]),
                    symbol=str(chosen["symbol"]),
                    quantity=int(chosen["quantity"]),
                    price=fill_p,
                    stop_loss=chosen.get("stop_loss"),
                    take_profit=chosen.get("take_profit"),
                    buy_thesis=str(chosen.get("thesis") or ""),
                )
                if isinstance(res, tuple) and res[2] == "red":
                    err_lines.append(f"❌ {chosen.get('name', chosen['symbol'])}：{res[1]}")
                else:
                    touched_ledger = True
                    side_cn = "买入" if chosen["is_buy"] else "卖出"
                    ok_lines.append(
                        f"✅ 复命{side_cn} **{chosen.get('name', chosen['symbol'])}**(`{chosen['symbol']}`) "
                        f"`{chosen['quantity']}` 份 @ **`{fill_p:.3f}`**"
                    )
                    active_orders.pop(target_idx)
                    app.orders.write_orders(active_orders)

            elif atype == "CANCEL_PENDING":
                if not active_orders:
                    ok_lines.append("ℹ️ 当前已无待执行军令")
                    continue
                raw_idx = act.get("index")
                raw_sym = app.portfolio.resolve_symbol(str(act.get("symbol") or ""), preferred_symbols=pending_syms)
                if raw_idx is None and not raw_sym:
                    cnt = len(active_orders)
                    active_orders = []
                    app.orders.write_orders([])
                    ok_lines.append(f"🗑️ 已取消全部 `{cnt}` 笔待执行军令")
                else:
                    dropped_name = ""
                    if raw_idx is not None:
                        try:
                            idx_i = int(raw_idx) - 1
                            if 0 <= idx_i < len(active_orders):
                                dropped = active_orders.pop(idx_i)
                                dropped_name = f"{dropped.get('name', dropped['symbol'])}({dropped['symbol']})"
                        except (TypeError, ValueError):
                            pass
                    if not dropped_name and raw_sym:
                        for i, o in enumerate(active_orders):
                            if str(o.get("symbol", "")).zfill(6) == raw_sym:
                                dropped = active_orders.pop(i)
                                dropped_name = f"{dropped.get('name', dropped['symbol'])}({dropped['symbol']})"
                                break
                    app.orders.write_orders(active_orders)
                    if dropped_name:
                        ok_lines.append(f"🗑️ 已取消军令：**{dropped_name}**")

            elif atype in {"BUY", "SELL"}:
                is_buy = atype == "BUY"
                sym = app.portfolio.resolve_symbol(str(act.get("symbol") or ""), preferred_symbols=pending_syms)
                if not sym:
                    err_lines.append(f"❌ 未识别标的 `{act.get('symbol')}`")
                    continue
                try:
                    price = float(act.get("price") or 0.0)
                except (TypeError, ValueError):
                    price = 0.0
                try:
                    qty = int(float(act.get("quantity") or 0))
                except (TypeError, ValueError):
                    qty = 0
                if (not is_buy) and (qty <= 0 or bool(act.get("sell_all"))):
                    pos_cur = app.portfolio.get_state_snapshot().get("positions", {}).get(sym)
                    if pos_cur and int(pos_cur.get("available_qty", 0)) > 0:
                        qty = int(pos_cur["available_qty"])
                if price <= 0:
                    err_lines.append(
                        f"⚠️ **{app.portfolio.etf_meta[sym]['name']}**(`{sym}`) 缺少合法成交价，未入账（请补充成交价）"
                    )
                    continue
                if qty <= 0:
                    err_lines.append(
                        f"⚠️ **{app.portfolio.etf_meta[sym]['name']}**(`{sym}`) 缺少合法份数或当前无可卖持仓，未入账"
                    )
                    continue
                res = app._execute_feishu_trade(
                    is_buy=is_buy,
                    symbol=sym,
                    quantity=qty,
                    price=price,
                    stop_loss=act.get("stop_loss"),
                    take_profit=act.get("take_profit"),
                    buy_thesis=str(act.get("buy_thesis") or ""),
                )
                if isinstance(res, tuple) and res[2] == "red":
                    err_lines.append(f"❌ {app.portfolio.etf_meta[sym]['name']}({sym})：{res[1]}")
                else:
                    touched_ledger = True
                    app.orders.remove_matching(sym, is_buy)
                    side_cn = "买入" if is_buy else "卖出"
                    ok_lines.append(
                        f"✅ {side_cn} **{app.portfolio.etf_meta[sym]['name']}**(`{sym}`) `{qty}` 份 @ **`{price:.3f}`**"
                    )

            elif atype == "SYNC_PORTFOLIO":
                res = self._execute_feishu_portfolio_sync(act)
                if len(actions) == 1:
                    return res
                if res[2] == "red":
                    err_lines.append(f"❌ 账本同步失败：{res[1]}")
                else:
                    touched_ledger = True
                    ok_lines.append("✅ 已完成全量账本与持仓同步")

            elif atype == "SET_CASH":
                try:
                    c_val = float(act.get("cash"))
                    res_c = app.portfolio.set_cash(c_val)
                    touched_ledger = True
                    ok_lines.append(f"✅ 可用现金已校准为 **`{res_c['cash_available']:.2f}`** 元")
                except Exception as exc:
                    err_lines.append(f"❌ 现金校准失败：{exc}")

            elif atype == "UPDATE_SL_TP":
                sym = app.portfolio.resolve_symbol(str(act.get("symbol") or ""), preferred_symbols=pending_syms)
                if not sym:
                    err_lines.append(f"❌ 未识别改止损标的 `{act.get('symbol')}`")
                    continue
                try:
                    res_s = app.portfolio.update_sl_tp(sym, act.get("stop_loss"), act.get("take_profit"))
                    touched_ledger = True
                    ok_lines.append(
                        f"🛡️ 已更新 **{res_s['name']}**(`{sym}`) 止损 `{res_s['stop_loss']}` / 止盈 `{res_s['take_profit']}`"
                    )
                except Exception as exc:
                    err_lines.append(f"❌ 更新守护线失败：{exc}")

            elif atype == "UNDO":
                try:
                    res_u = app.portfolio.undo_last_action()
                    touched_ledger = True
                    ok_lines.append(f"↩️ 已撤回：**{res_u['reverted_desc']}**")
                except Exception as exc:
                    err_lines.append(f"❌ 撤回失败：{exc}")

            elif atype == "ADD_NOTE":
                note = str(act.get("note") or "").strip()[:140]
                if note:
                    app.portfolio.record_human_journal({"event": "MANUAL_NOTE", "note": note})
                    app.memory.append_human_note(note)
                    ok_lines.append(f"📝 已记入长期操盘备忘录：`{note}`")

        if not ok_lines and not err_lines:
            return None

        lines: List[str] = []
        brief_note = str(routed.get("brief_ack_note") or "").strip()
        if brief_note:
            lines.append(f"**{brief_note}**")
        lines.extend(ok_lines)
        lines.extend(err_lines)
        if touched_ledger:
            snap_q = app._get_fresh_snapshot(need_premium=False, max_age_sec=60).get("quotes", {})
            val = app.portfolio.get_valuation(snap_q)
            held_brief = (
                "、".join(f"{p['name']}({p.get('total_qty', 0)}份)" for p in val.get("positions", []))
                if val.get("positions")
                else "空仓"
            )
            lines.append("---")
            lines.append(
                f"🐟 **最新账本**：总资产 `{val['total_assets']:.2f}` 元 | 可用现金 **`{val['cash_available']:.2f}`** 元 | "
                f"持仓：`{held_brief}`"
            )
            lines.append("💡 *以上已正式写入 `data/portfolio.json`；若有任何误判，发 `撤回` 一键回滚喵~*")

        tpl = "green" if (ok_lines and not err_lines) else ("orange" if ok_lines else "red")
        title = "✅🐾 AI 已解析并完成账本更新" if (touched_ledger and ok_lines) else ("📝🐾 指令已执行" if ok_lines else "⚠️ 指令未完成入账")
        return (title, "\n".join(lines), tpl)

    @staticmethod
    def _fallback_parse_portfolio_sync(text: str) -> Optional[Dict[str, Any]]:
        cash_m = re.search(r"(?:可用资金|可用现金|现金)\s*[:：=]?\s*(\d+(?:\.\d+)?)", text)
        cash_val = float(cash_m.group(1)) if cash_m else None
        positions: List[Dict[str, Any]] = []
        for line in text.splitlines():
            code_m = re.search(r"(?<!\d)(\d{6})(?!\d)", line)
            qty_m = re.search(r"(?:持有|持仓|数量)?\s*(\d+)\s*(?:份|股)", line)
            if code_m and qty_m:
                sym = code_m.group(1)
                qty = int(qty_m.group(1))
                mv_m = re.search(r"市值\s*[:：=]?\s*(\d+(?:\.\d+)?)", line)
                cost_m = re.search(r"(?:成本|均价)\s*[:：=]?\s*(\d+(?:\.\d+)?)", line)
                positions.append(
                    {
                        "symbol": sym,
                        "quantity": qty,
                        "avg_cost": float(cost_m.group(1)) if cost_m else None,
                        "market_value": float(mv_m.group(1)) if mv_m else None,
                        "bought_today": False,
                    }
                )
        if positions or cash_val is not None:
            return {"intent": "SYNC_PORTFOLIO", "cash": cash_val, "replace_all": bool(positions), "positions": positions}
        return None

    def _execute_feishu_portfolio_sync(self, parsed: Dict[str, Any]) -> Tuple[str, str, str]:
        app = self.app
        try:
            snap = app._get_fresh_snapshot(need_premium=False, max_age_sec=60)
            quotes = snap.get("quotes", {})
            raw_positions = parsed.get("positions") or []
            cash_val = parsed.get("cash")
            replace_all = bool(parsed.get("replace_all", True)) if raw_positions else False
            res = app.portfolio.sync_portfolio_snapshot(
                positions_input=raw_positions,
                cash_available=float(cash_val) if cash_val is not None else None,
                quotes=quotes,
                replace_all=replace_all,
                source="feishu",
            )
            val = app.portfolio.get_valuation(quotes)
            lines = [
                "✅ **已正式写入本地 `data/portfolio.json` 账本并开启 2 分钟持仓盯盘喵！**",
                f"- 总资产：**`{val['total_assets']:.2f}`** 元 | 持仓市值：**`{val['market_value']:.2f}`** 元 | 可用现金：**`{val['cash_available']:.2f}`** 元",
                f"- 累计盈亏：`{val['total_pnl']:+.2f}` 元 (`{val['total_pnl_pct']:+.2f}%`)",
            ]
            if res.get("synced_items"):
                lines.append("\n**📦 已落盘持仓明细**：")
                for it in res["synced_items"]:
                    rule = "T+0" if it["is_t0"] else "T+1"
                    lines.append(
                        f"- **{it['name']}** (`{it['symbol']}` | `{rule}`) `{it['quantity']}` 份 | "
                        f"基准价 `{it['avg_cost']:.3f}` ({it['cost_source']}) | 止损 `{it['stop_loss']:.3f}` / 止盈 `{it['take_profit']:.3f}`"
                    )
            if res.get("skipped_items"):
                lines.append(f"\n⚠️ 未识别并跳过：{', '.join(res['skipped_items'])}")
            lines.append("\n💡 *之后 10:30/14:00/15:05 与 2 分钟盯盘都会严格按此账本执行！如需回滚发 `撤回`，改守护线发 `止损止盈 代码 止损 止盈`。*")
            return ("✅🐾 账本与持仓已正式同步入库", "\n".join(lines), "green")
        except Exception as exc:
            return ("❌ 账本同步失败", f"同步账本失败喵：{exc}", "red")

    def _extract_mentioned_symbols(self, text: str) -> List[str]:
        found: List[str] = []
        for code in re.findall(r"\b\d{6}\b", text):
            if code in self.app.portfolio.etf_meta and code not in found:
                found.append(code)
        low = text.lower()
        for sym, meta in self.app.portfolio.etf_meta.items():
            if sym in found:
                continue
            name_clean = str(meta.get("name", "")).lower().replace("etf", "")
            kws = [name_clean] + [str(k).lower() for k in meta.get("keywords", [])[:3]]
            if any(k and len(k) >= 2 and k in low for k in kws):
                found.append(sym)
            if len(found) >= 4:
                break
        return found

    def _handle_ai_chat(self, user_text: str, chat_id: str) -> str:
        app = self.app
        mentioned = self._extract_mentioned_symbols(user_text)
        if not mentioned:
            mentioned = list(app.portfolio.get_state_snapshot().get("positions", {}).keys())[:4]

        need_prem = any(
            bool(app.portfolio.etf_meta.get(s, {}).get("is_cross_border")) for s in mentioned
        ) or ("溢价" in user_text)
        snap = app._get_fresh_snapshot(need_premium=need_prem, max_age_sec=60)

        quotes = snap.get("quotes", {})
        portfolio_summary = app.portfolio.format_portfolio_summary(quotes)
        quota_stats = app.portfolio.get_today_trade_quota_stats()
        kline_details = app.fetcher.format_kline_and_tape_details(quotes, mentioned) if mentioned else ""

        chat_news_md = ""
        is_casual_short = (len(user_text.strip()) <= 8) and (not mentioned) and not any(
            k in user_text for k in ("新闻", "消息", "利好", "利空", "大盘", "行情", "美股", "港股", "情况", "怎么")
        )
        if not is_casual_short:
            try:
                today_str = datetime.now().strftime("%Y-%m-%d")
                telegraphs = [
                    t
                    for t in app.fetcher._fetch_cls_telegraph(limit=30)
                    if not t.get("pub_date") or t.get("pub_date") == today_str
                ]
                rel_lines: List[str] = []
                if mentioned:
                    for sym in mentioned[:2]:
                        meta = app.portfolio.etf_meta.get(sym, {})
                        kws = [str(k).lower() for k in meta.get("keywords", []) if k]
                        for t in telegraphs:
                            rl = t["raw"].lower()
                            if sym in rl or any(_match_keyword(k, rl) for k in kws if len(k) >= 2):
                                rel_lines.append(f"- [{t['time']}|{t['source']}] {t['title']}")
                                if len(rel_lines) >= 3:
                                    break
                if len(rel_lines) < 3:
                    for t in telegraphs[:3]:
                        line = f"- [{t['time']}|{t['source']}] {t['title']}"
                        if line not in rel_lines:
                            rel_lines.append(line)
                chat_news_md = "\n".join(rel_lines[:5])
            except Exception:
                chat_news_md = ""

        history_copy = self._get_history(chat_id)
        reply = app.brain.chat_with_user(
            user_message=user_text,
            indices_markdown=snap.get("indices_markdown", "-"),
            portfolio_summary=portfolio_summary,
            mentioned_kline_details=kline_details,
            last_report_summary=app._last_report_summary,
            quota_stats=quota_stats,
            chat_history=history_copy,
            model_memory=app.memory.read_memory(),
            global_markdown=snap.get("global_markdown", "-"),
            fresh_news_markdown=chat_news_md,
            intraday_plan=app._format_intraday_plan(),
            market_time_status=app.fetcher.get_market_session_status(),
            pending_orders_summary=app.orders.format_context(),
            quant_board=snap.get("quant_board_markdown", ""),
        )
        self._append_history(chat_id, user_text, reply)
        return reply
