# 开发约定

## 安装与运行

使用 Python 3.11 或更新版本，当前 Windows 开发环境是 Python 3.12。项目采用 `src` 包布局，首次拉取以及修改依赖后，必须在仓库根目录安装可编辑包：

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -e ".[desktop,dev]"
.venv\Scripts\python.exe -m sport_vision
```

`desktop` 提供 PySide6-Essentials，`dev` 提供 Ruff。原有 `requirements.txt` 保留固定版本依赖，并安装基础可编辑包；只运行旧命令行流程时无需桌面扩展。根目录五个 Python 文件是兼容入口，继续接受原有参数，实际代码位于包中。从其他工作目录运行时使用入口的绝对路径，或者使用包模块入口。

## 目录职责

| 目录 | 职责 |
| --- | --- |
| `src/sport_vision/application/` | 机位控制、测试生命周期和诊断 |
| `src/sport_vision/desktop/` | Qt 窗口、控件和界面任务适配 |
| `src/sport_vision/camera/` | 设备地址、凭据、采集和网络解码 |
| `src/sport_vision/vision/` | 姿态模型、隔离推理、视频观测及机位校准 |
| `src/sport_vision/exercises/` | 纯动作规则、计数、目标跟踪和测试状态机 |
| `src/sport_vision/media/` | 录像、编码、时间记录与播放 |
| `src/sport_vision/storage/` | 客户端记录、配置、历史格式与导出 |
| `src/sport_vision/speech/` | 中文语音和播报队列 |
| `src/sport_vision/common/` | 中文文字、路径、画面绘制和原子文件发布 |
| `src/sport_vision/cli/` | 旧命令行、Tk 连接窗口及 HighGUI 适配 |
| `src/sport_vision/resources/` | 随包分发的 C# 语音程序和标记图片 |
| `tests/`、`tests/helpers/` | 回归测试与共享测试工具 |
| `docs/`、`scripts/` | 开发及验证文档、检查脚本 |

根目录只保留说明、开发配置、启动脚本和兼容入口。新增业务模块按上述职责归位；不要再往根目录增加实现文件。包内部统一使用 `sport_vision.…` 绝对导入，不修改 `sys.path`，不依赖启动时的工作目录。

桌面和命令行可以调用应用服务，应用服务组合相机、运动规则、媒体和存储。运动规则与模型工作进程不得反向导入桌面或命令行。模型构建和识别统一放在 `vision/pose.py`；共享中文画面绘制放在 `common/overlay.py`；旧预览窗口事件放在 `cli/preview.py`。纯数学目标跟踪放在 `exercises/tracking.py`；海康地址生成统一使用 `camera/camera_source.py` 的 `hikvision_url`，桌面不得导入 CLI 入口。资源使用 `importlib.resources` 定位，并同步声明包数据。

## 路径与已有数据

所有默认位置由 `common/paths.py` 解析。源码或可编辑安装时，模型继续使用根目录 `models/`，旧录像和记录继续使用 `output/`、`gym-data/`，客户端默认使用 `output/client/`。普通安装时，默认根目录为 Windows 当前用户的 `LocalAppData/SportVision`；非 Windows 环境使用用户数据目录。用户选择的显式模型、数据和输出参数保持优先。

整理源码时不迁移或清理本地模型、录像、数据库、凭据和用户配置。数据目录、虚拟环境、构建结果及缓存不纳入版本控制。旧命令行记录与客户端记录各自保留，首次运行客户端不会自动导入旧结果。

## 并发与行为边界

- Qt 主线程只处理界面事件和画面展示，不等待模型、录像收尾或语音播放。计数读取采集时间；断流判断读取接收时间；不可用界面刷新时间替代它们。
- 推理目标函数和跨进程数据类型放在可导入模块顶层；进程入口使用主模块保护，打包入口调用 `multiprocessing.freeze_support()`。模块导入不得自动连接相机、创建窗口或启动后台任务。
- 新轮次和断流重连丢弃旧一代识别结果；截止前已提交的结果按原有规则完成处理。绘制在独立图像上进行，不改变提交给推理的原始帧。
- 客户端正式测试的计时独立于采集、推理、录像和记录写入；异常只标记复核，不修改测试起点或截止时间。无视频帧或识别进程时仍须到时归档，主动结束按点击时刻截断；截止前识别只允许短暂排空，不延长计分窗口。
- 海康网络录像复用已连接视频源；录像收尾成功后才能显示已保存。成绩、录像及复核状态分别反馈。未开测无成绩，重测不覆盖旧记录。
- 连接设备时按语音开关预热播报进程，轮次之间复用。单人倒数结束后可使用仍在有效期内的就位确认直接开测，不额外等待下一次推理；就位缺失或过期仍需等待。换人保留已加载模型的就绪状态，但新轮次清空旧识别结果和就位确认。
- Windows 倒数数字单独使用较快语速，避免单个数字的播报及尾音超过一秒而触发同步开测前取消；预备、开始、计数和结果保持原语速。同步自动取消须记录具体原因和测试编号，将原因写入各机位复核记录，并在保存后的组提示中保留；语音确实卡住时仍取消，不能静默开测或延长正式计分窗口。
- 保存完成后允许在结果播报期间进入下一位或下一组，当前播报继续；主动准备新轮次时切换到新口令。多人结束钟声期间可换组，新轮次的预备口令等钟声结束再播放。关闭应用仍等待结果播报和钟声完成，保存失败仍禁止换人。
- 用户可见文案使用简体中文。画面使用 `common.ui_text.put_text` 和 `wrap_text`，状态使用 `status_name`，CLI 使用 `ChineseArgumentParser`。密码只通过现有系统凭据与进程环境传递，不写入配置、命令行或日志。

## 检查与提交

客户端异常诊断写入数据目录下的 `logs/client.log`，按大小轮转并保留三份备份。
排查断流时，先按测试编号查找“测试结束”事件，再按流标识对应摄像头连接、取流及解码异常。
日志保留原始异常类型、错误码、堆栈、最近的 FFmpeg 信息和断流前的包/帧、队列状态；
摄像头地址中的账号、密码及敏感查询参数统一脱敏。主动关闭与异常断流分别记录，
不逐帧写诊断日志。录像旁的 `.timeline.jsonl` 还会保存录像失败诊断，便于对应具体文件。
已有记录只保留当时写入的信息，补充诊断不会恢复过去丢失的底层异常。

原生 FFmpeg 警告由 `common/ffmpeg_logging.py` 在进程内一次性启用；
线程局部采集保留最近的脱敏消息，未被局部采集覆盖的原生线程输出也先脱敏再转发，
不在逐帧操作中切换全局日志级别。网络视频启动先校准预读缓存与单调时钟的映射，
再执行未来时间戳检查；同步完成后的跳变、回退与正式测试截止保护保持有效。

独立“录像测试”由 `application/recording_test.py` 协调采集与分段录像，
`desktop/recording_test.py` 仅显示状态和发送操作，不初始化模型或学生记录库。
可选的 `application/recording_test_load.py` 循环解码历史实拍录像，复用单人配置的
`QueuedPoseWorker` 执行真实推理；仅录像模式不创建模型，普通回放推理模式不执行运动计数或写成绩。
推理素材可为单个视频或 JSON 清单（`label` 和 `videos` 路径列表），清单依序无限循环，
切换视频时复用同一模型并保持递增时间戳。默认素材由设置
`recording_test_inference_video` / `recording_test_inference_label` 指定，
私有清单及录像保留在用户数据目录，不在源码中写入班级标识、测试日期或私有文件路径。
每次测试创建独立目录，将事件写入 `events.jsonl`，定期原子更新 `summary.json`；
原始视频使用现有共享取流与录像组件，正常分段和断流重连分别记录。
组合模式保留 `frame` 作为摄像头预览，另用 `inference_frame` 发送已绘制的素材推理预览，
两路独立限速并分别使用最新帧邮箱，不向 Qt 事件队列累积图像。
摄像头重连等待期间仍更新推理画面；`camera_connected` 用于清除已失效的实时画面，
两路画面不会拼接后写入原始录像。
正式压力模式由 `application/recording_test_formal.py` 驱动真实 `StationController`，
仅替换输入设备、隔离存储和自动操作边界，保留单人模型配置、绘制、计数、检查点及保存流程。
`camera/playlist_feed.py` 在独立线程按素材 PTS 连续送帧，跨素材和循环保持单调时钟，
只保留最新帧；过期解码帧与 `QueuedPoseWorker` 替换待处理帧分别统计，不能等推理再推进素材。
每轮自动准备后调用正式同步开测时钟（跳过真人就位），60 秒后正常保存再进入下一轮，
不启用语音。记录库和每轮录像放在当前测试目录的 `formal-flow/`，不初始化全局学生库或第二份实例锁。
每轮摄像头录像复用父控制器连接，推理素材的 PTS 不得写成摄像头 PTS；识别事件通过单调时钟对齐。
停止时先收尾正式轮次再关闭真实摄像头，后台资源未退出时禁止开始新测试。
相关自动验证使用假设备、可控时钟及本地合成视频，不连接现场摄像头。
Windows 录像期间通过 `common/awake.py` 临时申请系统唤醒，结束后在原后台线程恢复；
实现遵循 [SetThreadExecutionState](https://learn.microsoft.com/en-us/windows/win32/api/winbase/nf-winbase-setthreadexecutionstate) 的线程范围要求，不修改电源计划。

运行完整检查：

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\check.ps1
```

对应的单独命令：

```powershell
.venv\Scripts\python.exe -X utf8 -m unittest discover -s tests -t .
.venv\Scripts\python.exe -m ruff check .
.venv\Scripts\python.exe -m ruff format --check .
.venv\Scripts\python.exe -m compileall -q src tests
.venv\Scripts\python.exe -m pip check
```

公共姿态、相机场景、媒体生成工具放在 `tests/helpers/`，测试文件之间不互相导入。Mock 必须替换实现使用的真实包模块，不能替换根目录兼容入口。对时间、计数、保存、收尾和异常恢复的变更应提供可控时钟与假设备测试；实际摄像头验收独立记录。不要在自动回归测试中连接现场摄像头。

修改按职责保持小步提交；提交前检查差异、运行相关测试及以上静态检查。不要把格式化、模型变更、用户数据或无关重构混入功能提交。新增依赖以 `pyproject.toml` 为准，固定的识别与媒体依赖同步保留在 `requirements.txt`。

## 可选真实模型与客户端烟测

已下载两个官方模型时，可以运行不占用摄像头的检查：

```powershell
.venv\Scripts\python.exe -X utf8 scripts\smoke_models.py
.venv\Scripts\python.exe -X utf8 scripts\smoke_client.py
.venv\Scripts\python.exe -X utf8 scripts\smoke_quad.py
.venv\Scripts\python.exe -X utf8 scripts\smoke_quad.py --class-flow --fps 20 --require-gpu
```

`smoke_models.py` 用空白图像分别初始化人体与引体向上识别子进程，执行一次推理并清理进程。

`smoke_client.py` 使用临时目录和本地合成视频，经过共享取流、真实模型、两项准备录像、未开测取消、独立 SQLite 归档、录像回看和后台清理，检查整条客户端链路。

`smoke_quad.py` 同时运行四路本地空画面视频和四个真实模型进程，验证并行解码、缺位时按口令开测、四份原码流录像、倒数中取消归档、回放、复位、下一组预热与进程清理。空画面的吞吐量只用于检查资源调度，不代表四人动作实测性能。

`benchmark_dual.py` 使用本地有人录像按原速运行真实同步控制器，支持一路基线与两路对比。
每轮保留五秒倒数、六十秒计数、共享原包录像、独立成绩保存和换组；素材应长于
`轮次数 × 65 + 30` 秒，运行前校验长度。默认模式不连接摄像头或读取凭据。
报告与配套数据目录必须使用新路径，秒级采样、成绩库和录像均写入配套目录。

```powershell
.venv\Scripts\python.exe -X utf8 scripts\benchmark_dual.py --video-a "D:\录像\一路长录像.mp4" --lanes 1 --rounds 1 --report output/validation/新的单路报告.json
.venv\Scripts\python.exe -X utf8 scripts\benchmark_dual.py --video-a "D:\录像\一路长录像.mp4" --video-b "D:\录像\二路长录像.mp4" --rounds 3 --report output/validation/新的双路报告.json
```

报告保留真实推理后端、解码后端、队列替换帧数、运行期延迟分位数、连续结果最大间隔，
并核对共同开测时间、完整测试、分路录像首尾回看和后台资源退出。
这是本机离线处理能力检查；真实网络传输、摄像头断流、Qt 窗口刷新和计数准确性须另行验证。

双路命令可追加 `--live-hosts` 和两个已配置的摄像头 IP，运行真实取流录像与素材推理的组合测试。
设备参数从客户端设置匹配，密码只在进程内读取 Windows 已存凭据；不在命令行传递密码。
真实相机按正式双人配置使用显卡解码及 960 输入，各机位录像订阅对应相机原包，
回放素材的 PTS 不写成真实摄像头 PTS。开始前应释放客户端中的空闲相机连接。
组合报告另外记录真实相机帧率、连接代数、解码队列和退出状态；它额外解码两路素材，
并不包含 Qt 显示负载。使用已人工标注受测者和动作窗口的素材，检查每路计数时刻、
旁人入镜时的跟踪反馈和识别间隔。

可选 `--class-flow` 追加五人名单导入、首四人倒数中取消、重测队列、未测学生优先及连续换组检查，再用独立单人班验证末组空机位不参与和独立录像归档。班级流程在倒数期间取消，保留未开测记录且不人工确认为完成；同班四加一正常完成、完整60秒和计数规则由真实控制器配合可控时钟及假设备回归覆盖。烟测不连接现场摄像头，全部记录与录像在临时目录。

两人、四人同步均由 `application/quad_controller.py` 管理屏障和共享单调时钟起点。两人页面默认启用 1、3 号机位，断开后可改选任意两个不同机位，复用四路配置，班级按两人分组。各机位设备准备确认后立即进入五秒倒数，以 `require_ready=False` 预置共同起点；不检查运动员是否就位或缺位，倒数结束统一播报开始并计时，迟到者仍使用原截止时间。运动员识别和动作参考建立由各子机位独立完成，不阻塞全组开测。两种模式均可提前结束本轮并独立保存结果。子 `StationController` 通过受管理模式共享记录库，不重复获取应用实例锁或执行中断恢复；主窗口等待所有同步页面的子机位退出后才关闭持锁的单人控制器。组记录在同一事务中按实际人数分配一至四条，每条保留各自机位与原始成绩，迁移只追加数据库列和名单表。末组空位不参与准备、计时屏障或归档。换组等待各参与机位确认清理成功后才分配下一组，复位期间不能交叉换组。


`storage/class_roster.py` 读取中文 CSV 并持久保存名单，进度按同班同编号最新测试记录计算，不保存容易失真的界面游标。未测试学生优先、需重测学生随后；已开测且人工确认的中断成绩也可完成，未开测不得完成。班级与成绩通过 `class_id` 关联，同名不同班或手动测试不会改变该班进度；导入与分配均使用事务，重测保留 `retry_of`。名单刷新保留复位后的当前分组，不会因查看名单或页面切换而重排。

## 引体向上录像计数训练

将 RepCount-A 引体向上子集放在 `videos/datasets/RepCount-A/`。特征提取保留原始帧索引和视频时间戳，训练读取原始训练标注，并按验证集平均绝对误差选权重。测试命令读取冻结的权重和原测试标注，报告逐片次数、完全正确率、误差不超过一次的比例和平均绝对误差。模型用于离线录像的重复次数估计。正式体测的下巴过杠、开测和落杠仍需独立标注验证。

```powershell
.venv\Scripts\python.exe -X utf8 scripts\extract_pullup_features.py
.venv\Scripts\python.exe -X utf8 scripts\train_pullup_counter.py train
.venv\Scripts\python.exe -X utf8 scripts\train_pullup_counter.py evaluate
.venv\Scripts\python.exe -X utf8 scripts\train_pullup_counter.py predict --video videos\pullup.mp4
```

模型和逐片评估默认写到 `output/training/pullup-repcount/`。配置了 DirectML 的机器可在提取和训练时分别加 `--dml-fallback`，比较低覆盖片段补点后的验证集结果。用训练命令的 `--model` 参数将两种方案保存到不同文件，再用选定的文件评估和预测。

## 人工标注录像的逐次回归

本机私人录像与标注放在 `output/validation/`，不纳入版本控制。清单含 `attempts` 列表，每项提供 `station_id`、原始 `video_path`、记录中的 `started_at`、人工标注的 `cycle_windows`（原捕获单调时钟的起止区间）。时间日志与录像位于同一目录，采用原 `.timeline.jsonl` 后缀。

```powershell
.venv\Scripts\python.exe -X utf8 scripts\validate_situp_recordings.py --manifest output/validation/situp-20-20261108/manifest.json --report output/validation/situp-20-20261108/新的报告.json
```

脚本不连接摄像头、不读取凭据、不写成绩库；从原始录像重新执行真实显卡推理，按现场日志的观测 PTS 送入真实测试状态机，保留准备、截止前后及做完后的休息段，不以更密集采样提高结果。报告校验每个人工窗口恰好加一次，记录漏计、重复、窗口外计数、未匹配观测、视频和时间日志的 SHA-256、模型哈希及真实后端。总数相同但一次漏计抵消一次重复仍判失败。原文件及已存在报告不覆盖；起点按录像请求墙钟与记录开始时间近似对齐，摄像头曝光仍未硬件同步。自动单元测试使用合成姿态验证这一核对方法，不依赖私人录像。

执行前确保已完成可编辑安装并下载两个模型。本轮 Windows 开发环境已通过两项烟测。它们不连接现场摄像头，只检查运行和生命周期；不验证海康网络连接、真实运动计数准确度或长时间现场稳定性。
