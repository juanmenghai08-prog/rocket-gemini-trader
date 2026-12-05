"""Project Rocket-Meow — 首次启动与交互式基础信息配置向导。

在启动脚本时引导用户输入：
1. 模型供应商 API URL、模型名称、API Key（内置 DeepSeek / 阿里百炼 / OpenAI / 硅基流动预设及自定义端点）
2. 飞书自建应用 App ID、App Secret（及可选默认会话 ID / Webhook 兜底）

所有敏感凭证仅保存在本地 `.env`（已被 `.gitignore` 忽略），不会写入代码或提交到 GitHub。
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Dict, List, Tuple

PROVIDER_PRESETS: List[Tuple[str, str, str, str]] = [
    ("1", "DeepSeek 官方（国内直连，推荐）", "https://api.deepseek.com", "deepseek-chat"),
    ("2", "阿里云百炼 DashScope（OpenAI 兼容）", "https://dashscope.aliyuncs.com/compatible-mode/v1", "deepseek-v3"),
    ("3", "硅基流动 SiliconFlow", "https://api.siliconflow.cn/v1", "deepseek-ai/DeepSeek-V3"),
    ("4", "OpenAI 官方", "https://api.openai.com/v1", "gpt-4o-mini"),
    ("5", "自定义 OpenAI 兼容端点（百炼专属空间 / OneAPI / OpenRouter / Ollama 等）", "", ""),
]


def read_env_file(env_path: Path) -> Dict[str, str]:
    values: Dict[str, str] = {}
    if not env_path.exists():
        return values
    try:
        for raw in env_path.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            k = k.strip()
            v = v.strip().strip('"').strip("'")
            if k:
                values[k] = v
    except OSError:
        pass
    return values


def write_env_file(env_path: Path, values: Dict[str, str]) -> None:
    lines = [
        "# ======================================================================",
        "# Project Rocket-Meow 本地敏感配置文件（已在 .gitignore 中忽略，切勿上传）",
        "# 重新配置请运行: python main.py --setup 或启动脚本时输入 r",
        "# ======================================================================",
        "",
        "# --- 模型供应商配置（OpenAI 兼容协议） ---",
        f"LLM_BASE_URL={values.get('LLM_BASE_URL', '')}",
        f"LLM_MODEL={values.get('LLM_MODEL', '')}",
        f"LLM_API_KEY={values.get('LLM_API_KEY', '')}",
        "",
        "# --- 飞书自建应用双向机器人配置（推荐，免公网 IP） ---",
        f"FEISHU_APP_ID={values.get('FEISHU_APP_ID', '')}",
        f"FEISHU_APP_SECRET={values.get('FEISHU_APP_SECRET', '')}",
        "# 留空即可：启动后在飞书给机器人发一句「绑定」自动记住会话 ID",
        f"FEISHU_CHAT_ID={values.get('FEISHU_CHAT_ID', '')}",
        "",
        "# --- 可选：普通群 Webhook 单向推送兜底（若未配置自建应用） ---",
        f"FEISHU_WEBHOOK_URL={values.get('FEISHU_WEBHOOK_URL', '')}",
        "",
        "# --- 账户初始本金与券商费率（回车即可使用默认值） ---",
        f"INITIAL_CAPITAL={values.get('INITIAL_CAPITAL', '10000')}",
        f"MIN_COMMISSION={values.get('MIN_COMMISSION', '0.10')}",
        "",
    ]
    env_path.write_text("\n".join(lines), encoding="utf-8")


def _mask_secret(val: str) -> str:
    s = (val or "").strip()
    if not s:
        return "（未设置）"
    if len(s) <= 8:
        return "*" * len(s)
    return f"{s[:4]}...{s[-4:]}"


def _normalize_url(raw_url: str) -> str:
    url = (raw_url or "").strip().rstrip("/")
    if not url:
        return ""
    if not url.startswith(("http://", "https://")):
        url = "https://" + url
    return url


def _prompt_input(label: str, default: str = "", mask_default: bool = False, required: bool = False) -> str:
    while True:
        if default:
            shown = _mask_secret(default) if mask_default else default
            tip = f" [回车沿用: {shown}]"
        else:
            tip = " [必填]" if required else " [可选，回车跳过]"
        try:
            ans = input(f"{label}{tip}: ").strip()
        except EOFError:
            ans = ""
        val = ans if ans else default
        if required and not val:
            print("  ⚠️  该项不能为空，请重新输入。")
            continue
        return val


def is_config_complete(values: Dict[str, str]) -> bool:
    has_llm = bool(
        (values.get("LLM_API_KEY") or os.environ.get("LLM_API_KEY") or os.environ.get("DEEPSEEK_API_KEY"))
        and (values.get("LLM_BASE_URL") or os.environ.get("LLM_BASE_URL"))
        and (values.get("LLM_MODEL") or os.environ.get("LLM_MODEL"))
    )
    has_feishu = bool(
        (
            (values.get("FEISHU_APP_ID") or os.environ.get("FEISHU_APP_ID"))
            and (values.get("FEISHU_APP_SECRET") or os.environ.get("FEISHU_APP_SECRET"))
        )
        or (values.get("FEISHU_WEBHOOK_URL") or os.environ.get("FEISHU_WEBHOOK_URL"))
    )
    return has_llm and has_feishu


def run_setup_wizard(base_dir: Path, force: bool = False, interactive_prompt_if_exists: bool = False) -> Dict[str, str]:
    """运行交互式基础配置向导并写入 .env，同时刷新当前进程环境变量。"""
    env_path = base_dir / ".env"
    existing = read_env_file(env_path)
    complete = is_config_complete(existing)

    if not force and complete:
        if interactive_prompt_if_exists and sys.stdin.isatty():
            print("------------------------------------------------------------")
            print("  检测到本地已存在 .env 配置：")
            print(f"  - 模型接口 URL : {existing.get('LLM_BASE_URL') or os.environ.get('LLM_BASE_URL', '-')}")
            print(f"  - 模型名称     : {existing.get('LLM_MODEL') or os.environ.get('LLM_MODEL', '-')}")
            print(f"  - 模型 API Key : {_mask_secret(existing.get('LLM_API_KEY') or os.environ.get('LLM_API_KEY', ''))}")
            print(f"  - 飞书 App ID  : {existing.get('FEISHU_APP_ID') or os.environ.get('FEISHU_APP_ID') or '（未配，使用Webhook）'}")
            print("------------------------------------------------------------")
            try:
                choice = input("直接按 [Enter] 使用当前配置启动，输入 r 重新填写基础信息: ").strip().lower()
            except EOFError:
                choice = ""
            if choice not in {"r", "reconfig", "y", "yes"}:
                return existing
        else:
            return existing

    print("\n============================================================")
    print("  🚀🐾 Project Rocket-Meow 启动配置向导")
    print("  所有密钥仅保存在本地 .env 文件，不会上传至 GitHub")
    print("============================================================\n")

    # 1. 模型供应商配置
    print("\n【第一步 / 3】配置大模型供应商（支持所有 OpenAI 兼容接口）")
    for idx, title, url, model in PROVIDER_PRESETS:
        hint = f" ({url} | {model})" if url else ""
        print(f"  {idx}. {title}{hint}")

    cur_url = existing.get("LLM_BASE_URL") or os.environ.get("LLM_BASE_URL", "")
    cur_model = existing.get("LLM_MODEL") or os.environ.get("LLM_MODEL", "")
    cur_key = existing.get("LLM_API_KEY") or os.environ.get("LLM_API_KEY") or os.environ.get("DEEPSEEK_API_KEY", "")

    default_choice = "5" if cur_url else "1"
    preset_choice = _prompt_input("请选择供应商编号 (1-5)", default=default_choice)
    preset_map = {p[0]: (p[2], p[3]) for p in PROVIDER_PRESETS}
    p_url, p_model = preset_map.get(preset_choice, ("", ""))

    llm_base_url = _normalize_url(
        _prompt_input("请输入模型接口 Base URL", default=p_url or cur_url, required=True)
    )
    llm_model = _prompt_input("请输入模型名称 (Model ID)", default=p_model or cur_model, required=True)
    llm_api_key = _prompt_input("请输入模型 API Key", default=cur_key, mask_default=True, required=True)

    # 2. 飞书机器人配置
    print("\n【第二步 / 3】配置飞书机器人（推荐填写自建应用 App ID & Secret 开启双向长连接）")
    cur_app_id = existing.get("FEISHU_APP_ID") or os.environ.get("FEISHU_APP_ID", "")
    cur_app_secret = existing.get("FEISHU_APP_SECRET") or os.environ.get("FEISHU_APP_SECRET", "")
    cur_chat_id = existing.get("FEISHU_CHAT_ID") or os.environ.get("FEISHU_CHAT_ID", "")
    cur_webhook = existing.get("FEISHU_WEBHOOK_URL") or os.environ.get("FEISHU_WEBHOOK_URL", "")

    feishu_app_id = _prompt_input("请输入飞书 App ID (如 cli_xxxxxxxx)", default=cur_app_id, required=False)
    feishu_app_secret = ""
    feishu_webhook = cur_webhook
    if feishu_app_id:
        feishu_app_secret = _prompt_input(
            "请输入飞书 App Secret", default=cur_app_secret, mask_default=True, required=True
        )
        feishu_chat_id = _prompt_input(
            "飞书默认 Chat ID（推荐留空，启动后在飞书给机器人发「绑定」即可自动记住）",
            default=cur_chat_id,
            required=False,
        )
    else:
        print("  ℹ️  未填 App ID，将改为单向 Webhook 模式（不支持飞书发消息记账）。")
        feishu_webhook = _prompt_input("请输入飞书群 Webhook URL", default=cur_webhook, required=False)
        feishu_chat_id = ""

    # 3. 账户本金与券商最低佣金配置（去个人化，任意资金规模开箱即用）
    print("\n【第三步 / 3】账户初始本金与佣金设置（均可直接回车采用默认值）")
    cur_cap = existing.get("INITIAL_CAPITAL") or os.environ.get("INITIAL_CAPITAL", "10000")
    cur_min_comm = existing.get("MIN_COMMISSION") or os.environ.get("MIN_COMMISSION", "0.10")
    initial_capital = _prompt_input("初始记账本金（元，如 1000 / 10000 / 50000）", default=cur_cap, required=False)
    min_commission = _prompt_input("ETF 单笔最低佣金（免五券商填 0.10，普通券商填 5.0）", default=cur_min_comm, required=False)

    new_values = {
        "LLM_BASE_URL": llm_base_url,
        "LLM_MODEL": llm_model,
        "LLM_API_KEY": llm_api_key,
        "FEISHU_APP_ID": feishu_app_id,
        "FEISHU_APP_SECRET": feishu_app_secret,
        "FEISHU_CHAT_ID": feishu_chat_id,
        "FEISHU_WEBHOOK_URL": feishu_webhook,
        "INITIAL_CAPITAL": initial_capital or "10000",
        "MIN_COMMISSION": min_commission or "0.10",
    }
    write_env_file(env_path, new_values)

    # 立即写入当前进程环境变量，便于紧接着启动主程序
    for k, v in new_values.items():
        if v:
            os.environ[k] = v

    print(f"\n✅ 配置已保存至本地 {env_path.name}！后续启动可直接按回车跳过。\n")
    return new_values


if __name__ == "__main__":
    run_setup_wizard(Path(__file__).resolve().parent, force=True)
