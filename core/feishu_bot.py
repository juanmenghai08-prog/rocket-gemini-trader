"""Module 4: 飞书自建应用双向机器人（WebSocket 长连接免公网IP + 交互卡片推送）。

能力：
1. 主动推送：通过飞书应用消息 API 发送美观的交互式卡片（自动缓存/续期 tenant_access_token）；
   若未配置 App ID/Secret，自动回退到传统 Webhook 单向推送。
2. 实时收消息：后台启动飞书官方 lark-oapi WebSocket 长连接客户端，无需公网服务器/域名/内网穿透，
   实时接收你在飞书发来的下单汇报、持仓查询、止损止盈调整、手动触发扫描指令。
3. 自动绑定会话：首次在飞书里给机器人发一句“绑定”或任意消息，自动把 chat_id 持久化到
   data/feishu_state.json，后续所有 2 分钟预警和定时简报都精准推送到该会话。
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import logging
import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import requests

from core.order_manager import compute_recommended_limit_price

logger = logging.getLogger(__name__)


def _resolve_env(raw_value: str) -> str:
    if not raw_value:
        return ""
    match = re.fullmatch(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}", raw_value.strip())
    if match:
        return os.environ.get(match.group(1), "")
    return raw_value.strip()


HELP_TEXT = (
    "🚀🐾 **火箭喵喵（Rocket-Meow v5.2 · 量化核心 + LLM 催化排雷）飞书指令清单**\n"
    "1️⃣ **军令极速复命（10分钟内有效，超时自动作废）**：直接点军令卡片按钮 **`一键复命`/`不执行`**，或回 **`已执行`**、**`已执行 全部`**、批量滑点 **`已执行1，0.652，已执行2，1.330`**\n"
    "2️⃣ **AI 自然语言直接记账**：像聊天一样汇报多笔买卖/清仓/改止损/同步账本（支持复合句如「通信0.65卖了，下一步怎么看？」），AI 自动解析并经代码校验落盘\n"
    "3️⃣ **标准快捷记账 & 后悔药**：`买了 589160 200 1.015` / `卖了 513310 100 3.75`；记错随时发 **`撤回`** 一键回滚\n"
    "4️⃣ **秒看盘面**（0秒免等 AI）：`持仓`、`行情`、`溢价`、`查 589160`、`潜伏线`\n"
    "5️⃣ **AI 完整报告**：`早报`、`分析`、`复盘` | **长期记忆**：`备忘录`、`笔记 xxx`（或直接说「记住以后...」）、`整理记忆`\n"
    "6️⃣ **免打扰开关**：`静音`（仅保留硬止损/移动保本吊灯线与自定义到价提醒） / `恢复推送`\n"
    "8️⃣ **动态自选池**：`自选池` 查看列表；`加自选 510300`（跨境加 `T+0`）；`删自选 510300`\n"
    "7️⃣ **自由盘面问答**：随时问任何行情/持仓问题，结合实时大盘、外盘、K线与待执行军令直接解答喵~"
)


class FeishuBot:
    """飞书自建应用双向通信引擎（主动卡片推送 + WebSocket 长连接收消息）。"""

    def __init__(self, config: Dict[str, Any], base_dir: Path) -> None:
        self.config = config
        self.base_dir = base_dir
        f_cfg = config.get("feishu", {})
        paths_cfg = config.get("system", {}).get("paths", {})

        self.enabled: bool = bool(f_cfg.get("enabled", True))
        self.app_id: str = _resolve_env(str(f_cfg.get("app_id", "")))
        self.app_secret: str = _resolve_env(str(f_cfg.get("app_secret", "")))
        self.default_chat_id: str = _resolve_env(str(f_cfg.get("default_chat_id", "")))
        self.default_receive_id_type: str = str(f_cfg.get("default_receive_id_type", "chat_id")).strip() or "chat_id"
        self.enable_ws_listener: bool = bool(f_cfg.get("enable_ws_listener", True))
        self.webhook_url: str = _resolve_env(str(f_cfg.get("webhook_url", "")))
        self.webhook_secret: str = _resolve_env(str(f_cfg.get("webhook_secret", "")))
        self.max_retries: int = int(f_cfg.get("max_retries", 3))
        self.retry_backoff: float = float(f_cfg.get("retry_backoff_seconds", 2.0))
        m_cfg = config.get("monitor", {})
        self.max_daily_alert_pushes: int = int(m_cfg.get("max_daily_alert_pushes", 3))
        self.quiet_after_unacked_days: int = int(m_cfg.get("quiet_mode_after_unacked_days", 2))

        self.state_path: Path = base_dir / paths_cfg.get("feishu_state_file", "data/feishu_state.json")
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        self._state_lock = threading.Lock()
        self._state: Dict[str, Any] = self._load_state()
        if self.default_chat_id and not self._state.get("chat_id"):
            self._state["chat_id"] = self.default_chat_id
            self._state["receive_id_type"] = self.default_receive_id_type
            self._save_state()

        self._token_lock = threading.Lock()
        self._token: str = ""
        self._token_expire_ts: float = 0.0
        self._seen_msg_ids: Dict[str, float] = {}
        self._ws_thread: Optional[threading.Thread] = None
        self._msg_executor = ThreadPoolExecutor(max_workers=4, thread_name_prefix="feishu-msg")

    def _load_state(self) -> Dict[str, Any]:
        if not self.state_path.exists():
            return {}
        try:
            with self.state_path.open("r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return {}

    def _save_state(self) -> None:
        tmp = self.state_path.with_suffix(".json.tmp")
        with tmp.open("w", encoding="utf-8") as f:
            json.dump(self._state, f, ensure_ascii=False, indent=2)
        os.replace(tmp, self.state_path)

    def bind_chat(self, chat_id: str, receive_id_type: str = "chat_id") -> None:
        with self._state_lock:
            self._state["chat_id"] = chat_id
            self._state["receive_id_type"] = receive_id_type
            self._save_state()
        logger.info("已绑定飞书默认推送会话: %s (%s)", chat_id, receive_id_type)

    def get_bound_target(self) -> tuple[str, str]:
        with self._state_lock:
            cid = str(self._state.get("chat_id") or self.default_chat_id or "").strip()
            rtype = str(self._state.get("receive_id_type") or self.default_receive_id_type or "chat_id").strip()
            return cid, rtype

    # ------------------------------------------------------------------
    # 防信息轰炸与主人活跃度管理（按完整历史未响应日计算，绝不当班半路静音，进入静音前温和告知一次）
    # ------------------------------------------------------------------
    def mark_user_active(self, clear_manual_quiet: bool = False) -> bool:
        """收到主人任意飞书消息时调用：刷新活跃日期并解除自动静音模式，返回是否刚从自动静音唤醒。"""
        from datetime import datetime

        today = datetime.now().strftime("%Y-%m-%d")
        with self._state_lock:
            past_unacked = [d for d in (self._state.get("unacked_push_dates") or []) if d < today]
            was_quiet = len(past_unacked) >= self.quiet_after_unacked_days
            self._state["last_user_active_date"] = today
            self._state["unacked_push_dates"] = []
            self._state["quiet_notice_sent"] = False
            if clear_manual_quiet:
                self._state["manual_quiet"] = False
            self._save_state()
            return was_quiet

    def set_manual_quiet(self, enabled: bool) -> None:
        with self._state_lock:
            self._state["manual_quiet"] = bool(enabled)
            if not enabled:
                self._state["unacked_push_dates"] = []
                self._state["quiet_notice_sent"] = False
            self._save_state()

    def record_push_event(self, is_alert: bool = False) -> None:
        """记录当天主动推送（统计当日异动推数 + 未响应推送日期）。"""
        from datetime import datetime

        today = datetime.now().strftime("%Y-%m-%d")
        with self._state_lock:
            if self._state.get("alert_count_date") != today:
                self._state["alert_count_date"] = today
                self._state["daily_alert_count"] = 0
            if is_alert:
                self._state["daily_alert_count"] = int(self._state.get("daily_alert_count", 0)) + 1

            last_active = str(self._state.get("last_user_active_date") or "")
            if last_active != today:
                unacked = list(self._state.get("unacked_push_dates") or [])
                if today not in unacked:
                    unacked.append(today)
                self._state["unacked_push_dates"] = unacked[-10:]
            self._save_state()

    def is_quiet_mode(self) -> bool:
        """手动静音，或主人连续 >= N 个【完整历史推送日】未互动时返回 True（不会在当天半路静音）。"""
        from datetime import datetime

        today = datetime.now().strftime("%Y-%m-%d")
        with self._state_lock:
            if bool(self._state.get("manual_quiet", False)):
                return True
            if str(self._state.get("last_user_active_date") or "") == today:
                return False
            # 仅统计严格早于今天的完整未响应推送日，确保当天早报/盘中/盘后完整
            past_unacked = [d for d in (self._state.get("unacked_push_dates") or []) if d < today]
            return len(past_unacked) >= self.quiet_after_unacked_days

    def send_quiet_mode_notice_once(self) -> bool:
        """自动进入低打扰静音模式时仅发一次温和告知卡片，避免用户持股多日未回消息而无声失联。"""
        with self._state_lock:
            if bool(self._state.get("manual_quiet", False)) or bool(self._state.get("quiet_notice_sent", False)):
                return False
            self._state["quiet_notice_sent"] = True
            self._save_state()
        return self.send_card(
            "🌙🐾 火箭喵喵已切换低打扰静音模式",
            (
                f"主人已连续 `{self.quiet_after_unacked_days}` 个交易日未在飞书互动啦，为避免信息轰炸，本喵已自动暂停常规早报/盘中/盘后推送喵~\n"
                "- 🛡️ **依然在岗**：已持仓的**硬止损 / 移动保本吊灯线**与你设定的**自定义到价提醒**仍会第一时间响铃，每日盘后记忆也会静默更新；\n"
                "- ☀️ **一键唤醒**：随时回复任意消息（比如发个 `在` 或 `恢复推送`）立即恢复完整播报喵~"
            ),
            template="grey",
        )

    def can_send_non_urgent_alert(self) -> bool:
        """检查当日非紧急盘中异动推送是否未超上限（默认 3 条/天）。"""
        from datetime import datetime

        today = datetime.now().strftime("%Y-%m-%d")
        with self._state_lock:
            if self._state.get("alert_count_date") != today:
                return True
            return int(self._state.get("daily_alert_count", 0)) < self.max_daily_alert_pushes

    # ------------------------------------------------------------------
    # 飞书 App Token 与消息发送
    # ------------------------------------------------------------------
    def _post_with_retry(self, url: str, task_name: str, **kwargs: Any) -> Optional[requests.Response]:
        kwargs.setdefault("timeout", 15)
        for attempt in range(1, self.max_retries + 1):
            try:
                resp = requests.post(url, **kwargs)
                resp.raise_for_status()
                return resp
            except Exception as exc:
                if attempt < self.max_retries:
                    time.sleep(self.retry_backoff * (2 ** (attempt - 1)))
                else:
                    logger.error("[%s] 连续 %d 次请求失败: %s", task_name, self.max_retries, exc)
        return None

    def _get_tenant_token(self) -> Optional[str]:
        if not (self.app_id and self.app_secret):
            return None
        with self._token_lock:
            now = time.time()
            if self._token and now < self._token_expire_ts - 120:
                return self._token
            resp = self._post_with_retry(
                "https://open.feishu.cn/open-apis/auth/v3/tenant_access_token/internal",
                task_name="feishu_get_token",
                json={"app_id": self.app_id, "app_secret": self.app_secret},
            )
            if not resp:
                return None
            data = resp.json()
            token = data.get("tenant_access_token")
            if token:
                self._token = token
                self._token_expire_ts = now + int(data.get("expire", 7200))
                return token
            logger.error("获取飞书 tenant_access_token 失败: %s", data)
            return None

    @staticmethod
    def _build_card(
        title: str,
        markdown_body: str,
        template: str = "blue",
        action_buttons: Optional[List[Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        elements: List[Dict[str, Any]] = [{"tag": "markdown", "content": markdown_body}]
        if action_buttons:
            elements.append({"tag": "action", "actions": action_buttons})
        return {
            "config": {"wide_screen_mode": True},
            "header": {
                "title": {"tag": "plain_text", "content": title},
                "template": template,
            },
            "elements": elements,
        }

    def _feishu_webhook_sign(self, timestamp: str) -> str:
        string_to_sign = f"{timestamp}\n{self.webhook_secret}"
        hmac_code = hmac.new(string_to_sign.encode("utf-8"), digestmod=hashlib.sha256).digest()
        return base64.b64encode(hmac_code).decode("utf-8")

    def send_card(
        self,
        title: str,
        markdown_body: str,
        template: str = "blue",
        chat_id: Optional[str] = None,
        receive_id_type: Optional[str] = None,
        action_buttons: Optional[List[Dict[str, Any]]] = None,
    ) -> bool:
        """发送飞书交互卡片（优先自建应用 API，未配置则回退 Webhook，全未配则打印日志）。"""
        if not self.enabled:
            return False

        card = self._build_card(title, markdown_body, template=template, action_buttons=action_buttons)

        # 通道 1：飞书自建应用 API
        target_id = chat_id
        target_type = receive_id_type
        if not target_id:
            target_id, target_type = self.get_bound_target()

        if self.app_id and self.app_secret and target_id:
            token = self._get_tenant_token()
            if token:
                url = f"https://open.feishu.cn/open-apis/im/v1/messages?receive_id_type={target_type or 'chat_id'}"
                payload = {
                    "receive_id": target_id,
                    "msg_type": "interactive",
                    "content": json.dumps(card, ensure_ascii=False),
                }
                resp = self._post_with_retry(
                    url,
                    task_name="feishu_app_send",
                    headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json; charset=utf-8"},
                    json=payload,
                )
                if resp and resp.json().get("code") == 0:
                    return True
                if resp:
                    logger.error("飞书应用推送返回错误: %s", resp.text[:300])

        # 通道 2：传统 Webhook 兜底
        if self.webhook_url:
            payload = {"msg_type": "interactive", "card": card}
            if self.webhook_secret:
                ts = str(int(time.time()))
                payload["timestamp"] = ts
                payload["sign"] = self._feishu_webhook_sign(ts)
            resp = self._post_with_retry(self.webhook_url, task_name="feishu_webhook", json=payload)
            if resp is not None:
                return True

        logger.info("飞书未配置推送目标（请先配 App ID/Secret 并给机器人发“绑定”，或配 Webhook），本地输出：\n[%s]\n%s", title, markdown_body)
        return False

    def reply_text(
        self,
        message_id: str,
        text: str,
        chat_id: Optional[str] = None,
        title: str = "🚀🐾 火箭喵喵",
        template: str = "turquoise",
    ) -> bool:
        """回复用户在飞书发来的消息（按场景动态配色与标题，清晰美观）。"""
        token = self._get_tenant_token()
        if not token:
            return False
        card = self._build_card(title, text, template=template)
        if message_id:
            url = f"https://open.feishu.cn/open-apis/im/v1/messages/{message_id}/reply"
            resp = self._post_with_retry(
                url,
                task_name="feishu_reply",
                headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json; charset=utf-8"},
                json={"msg_type": "interactive", "content": json.dumps(card, ensure_ascii=False)},
            )
            if resp and resp.json().get("code") == 0:
                return True
        if chat_id:
            return self.send_card(title, text, template=template, chat_id=chat_id)
        return False

    # ------------------------------------------------------------------
    # 业务战报卡片渲染（火箭喵喵专属视觉与口吻）
    # ------------------------------------------------------------------
    def send_premarket_briefing(
        self,
        briefing: Dict[str, Any],
        overnight_bundle: Dict[str, Any],
        valuation: Dict[str, Any],
        unlocked_info: str = "",
        overnight_global_markets: str = "",
        active_traps_summary: str = "",
        quant_summary: str = "",
        chat_id: Optional[str] = None,
    ) -> bool:
        """发送【🚀🐾 火箭喵喵·盘前隔夜情报早报】交互卡片。"""
        from datetime import datetime

        date_tag = datetime.now().strftime("%m-%d %H:%M")
        title = f"🚀🐾 火箭喵喵·盘前隔夜情报早报 | {date_tag}"
        total_scanned = overnight_bundle.get("total_scanned", 0)

        lines: List[str] = []
        if quant_summary:
            lines.append(f"**🧭 量化状态机**: {quant_summary}")
        if overnight_global_markets:
            lines.append(f"**🌍 隔夜全球核心资产**: {overnight_global_markets.lstrip('- ')}")
        lines.extend(
            [
                f"**🌅 隔夜外盘与开盘定调**（本喵通宵扒了 `{total_scanned}` 条快讯）：",
                f"> {briefing.get('overnight_overview', '-')}",
            ]
        )
        if unlocked_info and unlocked_info != "无新增解冻持仓":
            lines.append(f"**🔓 今日 09:05 新解冻 T+1 持仓**：{unlocked_info}（今天可以卖啦喵~）")

        opps = briefing.get("watch_opportunities") or []
        lines.append("---")
        if opps:
            lines.append("**✨ 今日开盘重点盯紧（隔夜利好/催化清单）**：")
            for o in opps:
                lines.append(
                    f"- **{o['name']} (`{o['symbol']}`)** | `{o['t_rule']}` | `{o['holding_status']}`\n"
                    f"  🔥 隔夜催化：{o['catalyst']}\n"
                    f"  🎯 本喵预案：{o['open_plan']}"
                )
        else:
            lines.append("**✨ 今日开盘关注**：隔夜偏平静，先等 09:30 开盘前 15 分钟看资金脸色再伸爪喵~")

        warns = briefing.get("risk_warnings") or []
        if warns:
            lines.append("\n**⚠️ 盘前避雷与防烫爪提醒**：")
            for w in warns:
                lines.append(
                    f"- **{w['name']} (`{w['symbol']}`)** | `{w['t_rule']}`\n"
                    f"  🌩️ 风险点：{w['risk_reason']}\n"
                    f"  🛡️ 应对：{w['action_plan']}"
                )

        if briefing.get("fallback") and overnight_bundle.get("macro"):
            lines.append("\n**📰 隔夜重点快讯原摘**：")
            for m in overnight_bundle["macro"][:5]:
                lines.append(f"- {m}")

        lines.append("---")
        lines.append(f"**📦 持仓开盘总策略**：{briefing.get('held_strategy', '-')}")
        if active_traps_summary:
            lines.append(f"**🎯 本喵今日已自主布控潜伏狙击线**：{active_traps_summary}")
        lines.append(
            f"**🐟 小鱼干账本**：总资产 `{valuation['total_assets']:.2f}` 元 | 可用现金 `{valuation['cash_available']:.2f}` 元 | "
            f"已持仓 `{len(valuation['positions'])}` 只 | 累计盈亏 `{valuation['total_pnl']:+.2f}` (`{valuation['total_pnl_pct']:+.2f}%`)"
        )
        if briefing.get("meow_diary"):
            lines.append(f"> 🚀🐱 {briefing['meow_diary']}")
        lines.append("💬 *09:30 起本喵每 2 分钟自主巡检潜伏！出军令后 10 分钟内有效，下单后回 `已执行`（或批量报成交价）即可自动入账喵~*")

        return self.send_card(title, "\n".join(lines), template="wathet", chat_id=chat_id)

    def send_analysis_report(
        self,
        push_reason: str,
        analysis: Dict[str, Any],
        snapshot: Dict[str, Any],
        valuation: Dict[str, Any],
        sector_resonance: Optional[List[str]] = None,
        has_urgent: bool = False,
        quota_stats: Optional[Dict[str, int]] = None,
        silent_blocked_note: str = "",
        active_traps_summary: str = "",
        stop_adjustments: Optional[List[Dict[str, Any]]] = None,
        is_digest: bool = False,
        order_ttl_minutes: int = 10,
        chat_id: Optional[str] = None,
    ) -> bool:
        recs = analysis.get("recommendations") or []
        quotes = snapshot.get("quotes", {})
        slip_tick = float(self.config.get("risk_control", {}).get("price_slippage_tick", 0.001))

        actionable = [r for r in recs if str(r.get("action", "")).upper() in {"BUY", "ADD", "SELL", "REDUCE"}]
        auto_traps_recs = [
            r for r in recs if str(r.get("deliberation_verdict", "")).upper() in {"AUTO_TRAP", "WAIT_LIMIT"}
        ]
        has_sell = any(str(r.get("action", "")).upper() in {"SELL", "REDUCE"} for r in actionable)
        ts_hm = snapshot.get("timestamp", "")[11:16]

        tier_labels = {
            "A_SNIPER": "🔥A级重仓狙击",
            "B_STANDARD": "⚡B级标准波段",
            "C_PROBE": "🔍C级侦察试探",
        }

        def _add_label(rec: Dict[str, Any]) -> str:
            return "低吸补仓" if (rec.get("is_dip_add") or "结构低吸补仓" in str(rec.get("risk_note", ""))) else "盈利加仓"

        action_buttons: Optional[List[Dict[str, Any]]] = None
        if actionable:
            action_buttons = [
                {
                    "tag": "button",
                    "text": {"tag": "plain_text", "content": "✅ 一键按建议价复命"},
                    "type": "primary",
                    "value": {"cmd": "ack_all"},
                },
                {
                    "tag": "button",
                    "text": {"tag": "plain_text", "content": "❌ 放弃/不执行"},
                    "type": "default",
                    "value": {"cmd": "cancel_all"},
                },
            ]

        # 标题与卡片配色：有明确军令时强高亮置顶
        if actionable:
            template = "red" if (has_urgent or has_sell) else "green"
            if len(actionable) == 1:
                r0 = actionable[0]
                act_u = str(r0["action"]).upper()
                act_cn = {"BUY": "买入", "ADD": _add_label(r0), "SELL": "卖出", "REDUCE": "减仓"}[act_u]
                tier_tag = f"[{tier_labels[r0['position_tier']]}]" if r0.get("position_tier") in tier_labels else ""
                icon = "🔴🚨" if act_u in {"SELL", "REDUCE"} else "🟢🚀"
                title = f"{icon} 军令！{tier_tag}{act_cn} {r0['name']}({r0['symbol']}) {r0['suggested_qty']}份 | {ts_hm}"
            else:
                brief = " / ".join(
                    f"{'卖' if str(r['action']).upper() in {'SELL', 'REDUCE'} else '买'}{r['symbol']}"
                    for r in actionable[:3]
                )
                title = f"🚨🚀 军令({len(actionable)}笔)！{brief} | {ts_hm}"
        elif auto_traps_recs:
            template = "orange"
            wl0 = auto_traps_recs[0]
            title = f"🎯🐾 已自动布控潜伏线！{wl0['name']}({wl0['symbol']}) 等 {wl0.get('wait_limit_price', '-')} | {ts_hm}"
        else:
            template = "red" if has_urgent else ("orange" if "异动" in push_reason or "狙击" in push_reason else "blue")
            prefix = "" if "火箭喵喵" in push_reason else "🚀🐾 火箭喵喵·"
            suffix = "" if has_urgent else "（持币/持股不动）"
            title = f"{prefix}{push_reason}{suffix} | {ts_hm}"

        lines: List[str] = []

        # === 置顶军令状区（修复飞书 Markdown：不用 ##，多笔空行隔开，卖出不写挂止损，标注10分钟自动作废） ===
        if actionable:
            if analysis.get("fallback"):
                lines.append("⚠️ **【本地硬风控降级】AI 大脑临时超时，以下仅放行真实触及硬止损的保命单**")
            lines.append(f"**⚡ 火箭喵喵军令 · 执行官直接照单操作（{order_ttl_minutes}分钟内有效，超时自动作废）**")
            if analysis.get("deliberation_overall") and not analysis.get("fallback"):
                cro_short = str(analysis["deliberation_overall"]).strip()
                if not is_digest:
                    cro_short = cro_short[:85]
                lines.append(f"> 🧠 **CRO 校准**：{cro_short}")
            for idx_i, r in enumerate(actionable, start=1):
                sym = str(r["symbol"]).zfill(6)
                act = str(r["action"]).upper()
                is_buy_act = act in {"BUY", "ADD"}
                q_live = quotes.get(sym, {})
                ref_p = float(q_live.get("price") or r.get("ref_price") or 0.0)
                # 与 PendingOrderManager 共享同一套建议委托价计算逻辑，确保卡片展示与复命记账 100% 一致
                limit_p, slip_label = compute_recommended_limit_price(
                    ref_p, is_buy=is_buy_act, quote=q_live, slip_tick=slip_tick
                )
                qty = int(r.get("suggested_qty", 0))
                act_badge = (
                    "🟢 买入"
                    if act == "BUY"
                    else (f"🟢 {_add_label(r)}" if act == "ADD" else ("🔴 卖出" if act == "SELL" else "🟠 减仓"))
                )
                t_rule = r.get("t_rule", "T+1")
                tier_s = f" `{tier_labels[r['position_tier']]}`" if r.get("position_tier") in tier_labels else ""
                sl = r.get("stop_loss")
                tp = r.get("take_profit")
                sltp_s = f" | 止损 `{float(sl):.3f}` / 参考目标 `{float(tp):.3f}`" if (is_buy_act and sl and tp) else ""
                hard_s = " `⚠️硬止损铁律`" if r.get("hard_stop_hit") else ""
                delib_s = str(r.get("deliberation_summary") or r.get("decision_reason") or "").strip()
                if not is_digest and len(delib_s) > 95:
                    delib_s = delib_s[:93] + "…"
                idx_tag = f"#{idx_i} " if len(actionable) > 1 else ""
                lines.append("")
                lines.append(f"**{idx_tag}{act_badge} {r['name']} (`{sym}`)** [{t_rule}]{tier_s}{hard_s}")
                lines.append(f"- 委托价：**`{limit_p:.3f}`** 元（现价 `{ref_p:.3f}` {slip_label}） × 数量：**`{qty}`** 份{sltp_s}")
                if delib_s:
                    lines.append(f"- 🧠 **依据**：{delib_s}")
            lines.append("")
            if len(actionable) == 1:
                only_buy = str(actionable[0].get("action", "")).upper() in {"BUY", "ADD"}
                tail_note = "自动记账+挂好止损" if only_buy else "自动平仓记账"
                lines.append(f"✅ **复命**：下单后回 **`已执行`**（有滑点回 `已执行 实际价`，{tail_note}）；不做回 **`不执行`**（**{order_ttl_minutes}分钟内有效**）")
            else:
                lines.append(
                    f"✅ **批量复命**：全做回 **`已执行 全部`**，有滑点回 **`已执行1，成交价1，已执行2，成交价2`**；不做回 **`不执行`**（**{order_ttl_minutes}分钟内有效**）"
                )

            # 【盘中纯军令极简模式】：非定时/手动报告时，绝不附带整页大分析，一屏 3 秒看完直接下单！
            if not is_digest:
                if stop_adjustments:
                    adj_s = "；".join(
                        f"**{a['name']}**(`{a['symbol']}`) `{a['old_stop_loss']:.3f}` → **`{a['new_stop_loss']:.3f}`**"
                        for a in stop_adjustments
                    )
                    lines.append(f"🛡️ **同步上移止损**：{adj_s}")
                lines.append("---")
                lines.append(
                    f"🐟 **账本**：总资产 `{valuation['total_assets']:.2f}` | 现金 `{valuation['cash_available']:.2f}` | "
                    f"持仓 `{len(valuation['positions'])}` 只 | 累计 `{valuation['total_pnl']:+.2f}` (`{valuation['total_pnl_pct']:+.2f}%`)"
                )
                return self.send_card(title, "\n".join(lines), template=template, chat_id=chat_id, action_buttons=action_buttons)

            lines.append("---")
        elif auto_traps_recs:
            lines.append("**🎯 已自动布控 2 分钟潜伏狙击线 · 无需你手动设置**")
            if analysis.get("deliberation_overall"):
                lines.append(f"> 🧠 **CRO 校准结论**：{analysis['deliberation_overall']}")
            for r in auto_traps_recs:
                sym = str(r["symbol"]).zfill(6)
                orig = str(r.get("original_proposed_action", "BUY")).upper()
                op = "<=" if orig in {"BUY", "ADD"} else ">="
                lp = float(r.get("wait_limit_price") or r.get("ref_price") or 0.0)
                lines.append(
                    f"- **{r['name']} (`{sym}`)** [{r.get('t_rule', 'T+1')}]：本喵已自动盯紧 **`{op} {lp:.3f}`**（到价自动验盘发军令）\n"
                    f"  🧠 逻辑：{r.get('deliberation_summary', '-')}"
                )
            lines.append("---")
        elif analysis.get("deliberation_overall"):
            lines.append(f"> 🧠 **CRO 风控提示**：{analysis['deliberation_overall']}")
            lines.append("---")

        if stop_adjustments:
            adj_s = "；".join(
                f"**{a['name']}**(`{a['symbol']}`) `{a['old_stop_loss']:.3f}` → **`{a['new_stop_loss']:.3f}`** ({a['reason']})"
                for a in stop_adjustments
            )
            lines.append(f"**🛡️ 本喵已自动为你上移止损锁利**：{adj_s}")

        regime = snapshot.get("market_regime") or {}
        if regime:
            r_rsrs = f"{regime['hs300_rsrs']:+.2f}" if regime.get("hs300_rsrs") is not None else "N/A"
            top3_list = snapshot.get("momentum_ranking") or []
            top3_s = "、".join(f"#{x['rank']}{x['name']}" for x in top3_list[:3]) if top3_list else "-"
            lines.append(
                f"**🧭 量化状态机**: `{regime.get('label', '-')}` (RSRS=`{r_rsrs}` | 仓位帽`{int(float(regime.get('max_portfolio_ratio', 0.6))*100)}%`) | **动量Top3**: {top3_s}"
            )
        lines.extend(
            [
                f"**📊 A 股大盘**: {snapshot.get('indices_markdown', '-').lstrip('- ')}",
                f"**🌍 外盘/港股/大宗**: {snapshot.get('global_markdown', '-').lstrip('- ')}",
                f"**🐾 基金经理定调**: {analysis.get('market_mood', '-')}",
                f"**📰 盘中增量消息**: {analysis.get('news_summary', '本轮无新增重磅催化，纯资金与结构博弈喵~')}",
            ]
        )
        if sector_resonance:
            lines.append("**🔥 板块共振**: " + "；".join(sector_resonance))
        if active_traps_summary:
            lines.append(f"**🎯 本喵当前潜伏狙击线**: {active_traps_summary}")
        if silent_blocked_note:
            lines.append(f"**🛡️ 静默拦截汇报**: {silent_blocked_note}")

        lines.append("---")
        lines.append("**🎯 重点自选分析（已持仓/行动标的详析，观望标的精简带潜伏位）**：")

        action_emoji = {
            "BUY": "🟢 建议买入",
            "ADD": "🟢 建议加仓",
            "SELL": "🔴 建议卖出",
            "REDUCE": "🟠 建议减仓",
            "HOLD": "🔵 稳住拿着",
            "WATCH": "⚪ 观望等位",
            "T1_LOCKED_ALERT": "🔒 T+1冻结预警",
        }

        for rec in recs:
            sym = str(rec.get("symbol", "")).zfill(6)
            name = rec.get("name") or sym
            act = str(rec.get("action", "WATCH")).upper()
            act_label = (f"🟢 建议{_add_label(rec)}" if act == "ADD" else action_emoji.get(act, act))
            h_status = rec.get("holding_status", "未持仓")
            is_held_rec = "已持仓" in str(h_status)
            t_rule = rec.get("t_rule", "T+1")
            q = quotes.get(sym, {})
            price_s = f"{q['price']:.3f} ({q['pct_chg']:+.2f}%)" if q else f"{float(rec.get('ref_price', 0)):.3f}"
            qty = int(rec.get("suggested_qty", 0))
            sl = rec.get("stop_loss")
            tp = rec.get("take_profit")
            key_levels = rec.get("key_levels") or ""
            watch_trigger = rec.get("watch_trigger") or ""

            # 未持仓且纯观望（无复核否决/等待价）走紧凑 2 行模式，5~8 秒一屏扫完
            if (not is_held_rec) and act == "WATCH" and (not rec.get("deliberation_summary")):
                kl_s = f" | 位:`{key_levels}`" if key_levels else ""
                wt_s = f" → 潜伏：{watch_trigger}" if watch_trigger else ""
                risk_s = f" | ⚠️{rec['risk_note']}" if rec.get("risk_note") else ""
                lines.append(f"- **{name}**(`{sym}`|`{t_rule}`) `{price_s}` {act_label}{kl_s}{risk_s}")
                lines.append(f"  💡 {rec.get('decision_reason', '-')}{wt_s}")
                continue

            header_line = f"**{name} (`{sym}`)** | `{h_status}` | `{t_rule}` | 现价 `{price_s}`"
            detail_parts = [f"👉 **{act_label}**"]
            if qty > 0 and act in {"BUY", "ADD", "SELL", "REDUCE"}:
                detail_parts.append(f"建议 `{qty}` 份")
            if sl and tp and act in {"BUY", "ADD", "HOLD"}:
                detail_parts.append(f"止损 `{float(sl):.3f}` / 止盈 `{float(tp):.3f}`")
            if key_levels:
                detail_parts.append(f"关键位 `{key_levels}`")
            if rec.get("risk_note"):
                detail_parts.append(f"⚠️ {rec['risk_note']}")

            lines.append(header_line)
            lines.append("   " + " | ".join(detail_parts))
            if rec.get("deliberation_summary"):
                dv = str(rec.get("deliberation_verdict", "")).upper()
                d_tag = "🎯 已自动潜伏" if dv in {"AUTO_TRAP", "WAIT_LIMIT"} else ("🛑 CRO否决" if dv == "REJECT" else "🧠 CRO校准")
                orig_s = f"（原拟 {rec['original_proposed_action']}）" if rec.get("original_proposed_action") else ""
                lines.append(f"   {d_tag}{orig_s}：{rec['deliberation_summary']}")
            if rec.get("news_impact") not in {"", "无新增新闻"}:
                lines.append(f"   📰 新闻（{rec.get('news_impact')}）：{rec.get('news_analysis', '-')}")
            lines.append(f"   💡 逻辑：{rec.get('decision_reason', '-')}")
            if watch_trigger:
                lines.append(f"   🎯 预案：{watch_trigger}")

        lines.append("---")
        quota_s = ""
        if quota_stats:
            w_used = quota_stats.get("executed_this_week", quota_stats.get("used", 0))
            w_target = quota_stats.get("weekly_target", 5)
            quota_s = f" | 本周实盘 `{w_used}` 笔(参考约{w_target}笔/周)"
        lines.append(
            f"**🐟 小鱼干账本**: 总资产 `{valuation['total_assets']:.2f}` 元 | 可用现金 `{valuation['cash_available']:.2f}` 元 | "
            f"持仓 `{len(valuation['positions'])}` 只 | 累计盈亏 `{valuation['total_pnl']:+.2f}` (`{valuation['total_pnl_pct']:+.2f}%`){quota_s}"
        )
        if valuation.get("triggers"):
            lines.append("**🚨 守护线触发警报**: " + "；".join(valuation["triggers"]))
        if analysis.get("meow_diary"):
            lines.append(f"> 🚀🐱 {analysis['meow_diary']}")
        lines.append(
            f"💬 *执行官快捷：军令 {order_ttl_minutes} 分钟内回 `已执行`（或批量报成交价），也可直接用大白话报单；平时可发 `持仓` / `行情` / `潜伏线` / `撤回` 喵~*"
        )

        return self.send_card(title, "\n".join(lines), template=template, chat_id=chat_id, action_buttons=action_buttons)

    def send_eod_review_card(
        self,
        review_stats: Dict[str, Any],
        valuation: Dict[str, Any],
        indices_markdown: str,
        eod_summary: Optional[Dict[str, Any]] = None,
        pace_stats: Optional[Dict[str, Any]] = None,
        memory_change: str = "",
        chat_id: Optional[str] = None,
    ) -> bool:
        """发送 15:05【盘后收盘总结】卡片（AI 盘后复盘 + 明日关注 + 7 日信号胜率统计）。"""
        date_str = review_stats.get("date", "")
        today_st = review_stats.get("today_stats", {})
        roll_st = review_stats.get("rolling_stats", {})
        today_sigs = review_stats.get("today_signals") or []
        today_execs = review_stats.get("today_executions") or []
        days = int(review_stats.get("days", 7))

        title = f"📊🐾 火箭喵喵·盘后收盘总结 | {date_str}"
        lines: List[str] = [
            f"**📈 今日收盘大盘**: {indices_markdown.lstrip('- ')}",
        ]
        if eod_summary:
            lines.extend(
                [
                    f"**🐾 盘面复盘**: {eod_summary.get('market_summary', '-')}",
                    f"**📦 持仓诊断**: {eod_summary.get('holding_review', '-')}",
                    f"**🔭 明日观察**: {eod_summary.get('tomorrow_plan', '-')}",
                    "---",
                ]
            )
        lines.extend(
            [
                (
                    f"**🎯 今日推荐信号验证**: 共 `{today_st.get('count', 0)}` 笔 | "
                    f"命中 `{today_st.get('wins', 0)}` 笔 | 胜率 `{today_st.get('win_rate_pct', 0.0):.1f}%` | "
                    f"理论均收益 `{today_st.get('avg_ret_pct', 0.0):+.2f}%`"
                ),
                (
                    f"**📅 近 {days} 日成熟波段战绩(满1交易日·扣摩擦)**: 共 `{roll_st.get('count', 0)}` 笔 | "
                    f"命中 `{roll_st.get('wins', 0)}` 笔 | 胜率 `{roll_st.get('win_rate_pct', 0.0):.1f}%` | "
                    f"净均收益 `{roll_st.get('avg_ret_pct', 0.0):+.2f}%`"
                ),
            ]
        )

        if today_sigs:
            lines.append("---")
            lines.append("**🔎 今日推送信号收盘对照**：")
            for s in today_sigs[:8]:
                mark = "✅" if s["win"] else "❌"
                lines.append(
                    f"- {mark} `{s['time']}` **{s['name']}**(`{s['symbol']}`) `{s['action']}` "
                    f"建议价 `{s['ref_price']:.3f}` → 收盘 `{s['close_price']:.3f}` (`{s['effective_ret_pct']:+.2f}%`)"
                )
        else:
            lines.append("- 今日未发出主动买卖信号（低频波段稳健观望，护住小鱼干喵~）")

        if today_execs:
            lines.append("---")
            lines.append(f"**🧾 今日你实际成交汇报（共 {len(today_execs)} 笔）**：")
            for e in today_execs:
                act = "买入" if e.get("event") == "MANUAL_BUY" else "卖出"
                pnl_s = f" | 落袋 `{e['realized_pnl']:+.2f}` 元" if "realized_pnl" in e else ""
                lines.append(
                    f"- `{str(e.get('timestamp', ''))[11:16]}` {act} **{e.get('name', '')}**(`{e.get('symbol', '')}`) "
                    f"`{e.get('quantity', 0)}` 份 @ `{float(e.get('price', 0)):.3f}`{pnl_s}"
                )

        pace_s = ""
        if pace_stats:
            pace_s = f" | 本周实盘 `{pace_stats.get('executed_this_week', 0)}` 笔(参考约{pace_stats.get('weekly_target', 5)}笔/周)"
        lines.append("---")
        lines.append(
            f"**🐟 收盘账本总览**: 总资产 `{valuation['total_assets']:.2f}` 元 | 可用现金 `{valuation['cash_available']:.2f}` 元 | "
            f"持仓 `{len(valuation['positions'])}` 只 | 累计盈亏 `{valuation['total_pnl']:+.2f}` (`{valuation['total_pnl_pct']:+.2f}%`){pace_s}"
        )
        if memory_change:
            lines.append(f"**🧠 模型备忘录已演进**: {memory_change}（发 `备忘录` 可随时查看）")
        diary = (eod_summary or {}).get("meow_diary") or "收盘收工啦！发 `笔记 xxx` 记下今天的心得，明天 09:10 早报见喵~"
        lines.append(f"> 🚀🐱 {diary}")
        return self.send_card(title, "\n".join(lines), template="purple", chat_id=chat_id)

    # ------------------------------------------------------------------
    # WebSocket 长连接监听（免公网 IP 实时接收用户飞书消息）
    # ------------------------------------------------------------------
    def _extract_plain_text(self, raw_content: str) -> str:
        try:
            obj = json.loads(raw_content or "{}")
            text = str(obj.get("text", "") or "")
        except Exception:
            text = str(raw_content or "")
        # 去除群聊里 @机器人 的占位符（如 @_user_1）
        text = re.sub(r"@_user_\d+\s*", "", text).strip()
        return text

    def _is_duplicate_msg(self, msg_id: str) -> bool:
        now = time.time()
        with self._state_lock:
            self._seen_msg_ids = {k: v for k, v in self._seen_msg_ids.items() if now - v < 600}
            if msg_id in self._seen_msg_ids:
                return True
            self._seen_msg_ids[msg_id] = now
            return False

    def start_ws_listener(
        self,
        on_user_message: Callable[[str, str], Union[str, Tuple[str, str, str]]],
        on_card_action: Optional[Callable[[Dict[str, Any], str], Tuple[str, str]]] = None,
    ) -> bool:
        """在后台线程启动飞书官方 WebSocket 长连接，支持文本消息与交互卡片按钮回调。"""
        if not self.enabled or not self.enable_ws_listener:
            return False
        if not (self.app_id and self.app_secret):
            logger.warning("未配置 FEISHU_APP_ID / FEISHU_APP_SECRET，跳过飞书双向长连接监听")
            return False

        try:
            import lark_oapi as lark
        except ImportError:
            logger.warning("未安装 lark-oapi，无法启用飞书双向长连接（请运行 pip install lark-oapi）")
            return False

        def _process_async(msg_id: str, chat_id: str, text: str) -> None:
            try:
                reply = on_user_message(text, chat_id)
                if not reply:
                    return
                if isinstance(reply, tuple) and len(reply) == 3:
                    r_title, r_body, r_tpl = reply
                    self.reply_text(msg_id, str(r_body), chat_id=chat_id, title=str(r_title), template=str(r_tpl))
                else:
                    self.reply_text(msg_id, str(reply), chat_id=chat_id)
            except Exception as exc:
                logger.exception("异步处理飞书消息异常: %s", exc)
                self.reply_text(msg_id, f"😿 处理指令时遇到小抖动（{str(exc)[:50]}），请稍后再试喵~", chat_id=chat_id)

        def _handle_p2_message(data: Any) -> None:
            try:
                event = getattr(data, "event", None)
                msg = getattr(event, "message", None)
                if not msg:
                    return
                msg_id = str(getattr(msg, "message_id", "") or "")
                chat_id = str(getattr(msg, "chat_id", "") or "")
                msg_type = str(getattr(msg, "message_type", "") or "")
                create_time_raw = str(getattr(msg, "create_time", "") or "").strip()
                # 丢弃早于 10 分钟前的离线积压旧消息，防止断网重连后补发刷屏
                if create_time_raw.isdigit():
                    msg_ts = int(create_time_raw) / 1000.0 if len(create_time_raw) >= 13 else float(create_time_raw)
                    if time.time() - msg_ts > 600:
                        logger.info("忽略离线积压超过 10 分钟的旧消息: msg_id=%s", msg_id)
                        return
                if msg_id and self._is_duplicate_msg(msg_id):
                    return
                if msg_type != "text":
                    self._msg_executor.submit(
                        self.reply_text,
                        msg_id,
                        "目前仅支持文字指令哦，发送 `帮助` 查看支持格式~",
                        chat_id,
                    )
                    return

                text = self._extract_plain_text(str(getattr(msg, "content", "") or ""))
                if not text:
                    return

                was_quiet = self.mark_user_active(clear_manual_quiet=(text.lower() in {"恢复推送", "解除静音", "取消静音", "开播", "/unmute"}))
                if was_quiet:
                    logger.info("主人已重新上线，自动退出低打扰静音模式！")

                # 首次收到消息自动绑定 chat_id
                bound_id, _ = self.get_bound_target()
                if chat_id and (not bound_id or text in {"绑定", "bind", "/bind"}):
                    self.bind_chat(chat_id, "chat_id")
                    if text in {"绑定", "bind", "/bind"}:
                        self._msg_executor.submit(
                            self.reply_text,
                            msg_id,
                            f"🚀🐾 绑定成功喵！本喵已经把当前窗口 (`{chat_id}`) 记进小本本啦，盘前早报和 2 分钟盯盘预警都会第一时间冲过来找你！\n\n{HELP_TEXT}",
                            chat_id,
                            "🚀🐾 火箭喵喵·绑定成功",
                            "green",
                        )
                        return

                logger.info("收到飞书用户消息 [%s]: %s", chat_id, text)
                self._msg_executor.submit(_process_async, msg_id, chat_id, text)
            except Exception as exc:
                logger.exception("接收飞书消息异常: %s", exc)

        def _handle_card_action(data: Any) -> Any:
            toast_type = "info"
            toast_msg = "已收到操作"
            try:
                event = getattr(data, "event", None)
                action_obj = getattr(event, "action", None)
                ctx_obj = getattr(event, "context", None)
                val_raw = getattr(action_obj, "value", None) or {}
                if isinstance(val_raw, str):
                    try:
                        val_raw = json.loads(val_raw)
                    except Exception:
                        val_raw = {}
                cid = str(getattr(ctx_obj, "open_chat_id", "") or "")
                if on_card_action is not None and isinstance(val_raw, dict):
                    toast_type, toast_msg = on_card_action(val_raw, cid)
            except Exception as exc:
                logger.exception("处理飞书卡片按钮回调异常: %s", exc)
                toast_type, toast_msg = "error", f"处理异常: {str(exc)[:30]}"
            try:
                from lark_oapi.event.callback.model.p2_card_action_trigger import (
                    CallBackToast,
                    P2CardActionTriggerResponse,
                )

                resp = P2CardActionTriggerResponse()
                toast = CallBackToast()
                toast.type = toast_type
                toast.content = toast_msg
                resp.toast = toast
                return resp
            except Exception:
                return {"toast": {"type": toast_type, "content": toast_msg}}

        def _ws_runner() -> None:
            while True:
                try:
                    builder = lark.EventDispatcherHandler.builder("", "").register_p2_im_message_receive_v1(
                        _handle_p2_message
                    )
                    if on_card_action is not None and hasattr(builder, "register_p2_card_action_trigger"):
                        try:
                            builder = builder.register_p2_card_action_trigger(_handle_card_action)
                        except Exception as cb_exc:
                            logger.warning("注册飞书卡片按钮回调失败（保留文本监听）: %s", cb_exc)
                    event_handler = builder.build()
                    cli = lark.ws.Client(
                        self.app_id,
                        self.app_secret,
                        event_handler=event_handler,
                        log_level=lark.LogLevel.WARNING,
                    )
                    logger.info("飞书 WebSocket 长连接已启动，正在实时监听你的下单、按钮回调与查询指令...")
                    cli.start()
                except Exception as exc:
                    logger.error("飞书 WebSocket 长连接中断，10 秒后重连: %s", exc)
                    time.sleep(10)

        self._ws_thread = threading.Thread(target=_ws_runner, name="feishu-ws-listener", daemon=True)
        self._ws_thread.start()
        return True
