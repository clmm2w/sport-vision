# 项目协作约定

- 所有新增或修改的用户可见文案默认使用简体中文，包括窗口标题、操作提示、动作反馈、结果页、错误说明、命令行帮助、终端输出和语音。
- 与用户交流默认使用中文。
- Avoid unnecessary secondary labels and descriptions. Let the layout do the explaining.
- 内部状态码、数据库字段、JSON/CSV 键名、命令行选项、文件路径和第三方协议保持兼容；展示内部状态时通过 `ui_text.status_name` 转换为中文。
- 摄像头画面、录像标注及校准图片使用 `ui_text.put_text` 绘制文字；不要用不支持中文的 `cv2.putText` 绘制用户提示。中文长句使用 `ui_text.wrap_text` 换行。
- 命令行入口使用 `ui_text.ChineseArgumentParser`，让帮助和参数错误默认显示中文。
- 修改提示时同步更新相关断言，验证中文字体可见、长句换行，以及既有计数和保存流程。

## 工程组织

- 业务实现放入 `src/sport_vision/`，按 application、desktop、camera、vision、exercises、media、storage、speech、common、cli 分包。根目录五个 Python 文件仅为兼容启动入口。
- 包内使用完整的 `sport_vision.…` 导入；不修改 `sys.path`，不依赖当前工作目录。测试放在 `tests/`，共用工具放在 `tests/helpers/`，测试文件之间不互相导入。
- 运动规则不得依赖 vision、桌面或命令行，纯数学跟踪放在 `exercises/tracking.py`；模型工作进程不得依赖桌面或命令行。模型工具放在 `vision/pose.py`，中文画面绘制放在 `common/overlay.py`，旧窗口事件放在 `cli/preview.py`。
- 默认路径统一由 `common/paths.py` 解析；资源通过 `importlib.resources` 读取。保留原有模型、录像和记录，不在源码整理中迁移或清理用户数据。
- Qt 主线程不执行阻塞推理、录像收尾或语音等待。推理子进程目标和跨进程类型置于可导入模块顶层；入口使用主模块保护，打包入口调用 `multiprocessing.freeze_support()`。
- 新增依赖维护 `pyproject.toml`；既有固定版本同步保留在 `requirements.txt`。格式使用 Ruff，行宽 100；提交前运行 `scripts/check.ps1`。完整约定见 `docs/development.md`。
