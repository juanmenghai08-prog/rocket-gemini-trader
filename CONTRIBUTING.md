# Contributing to Project Rocket-Meow

欢迎提交 Issue 和 Pull Request！

## 贡献方向
- 新增更多消息通道适配器（如企业微信、钉钉、Telegram）
- 优化波段技术指标或盘中触发策略
- 补充实盘飞书卡片截图或更多券商费率模板
- 编写单元测试提升核心模块覆盖率

## 提交规范
1. Fork 本仓库并创建特性分支：`git checkout -b feat/your-feature`
2. 请确保**不要提交** `.env`、`data/*.json`、`logs/*`、`memo/*.md` 等个人隐私或运行时文件
3. 提交前请运行 `python -m py_compile main.py setup_wizard.py core/*.py` 确认无语法错误
4. 发起 Pull Request 并简述修改目的与验证方式
