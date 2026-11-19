# 显卡识别与帧率

仰卧起坐的单人、双人、四人测试和录像压力回放统一使用最长推理边 960 的 BlazePose Full 管线，每机位最多输出四个人体候选。推理优先 DirectML，初始化不可用时回退 MediaPipe 多候选 CPU。默认选择专用显存最多的 DXGI 图形适配器，在这台电脑上为 NVIDIA GeForce RTX 3050 Laptop GPU。旧命令行中显式使用多候选的仰卧起坐入口保持原参数语义。

引体向上的人体检测和 Full 关键点同样优先 DirectML。标定测试区后，人体模型处理带边距的测试区，最长边 960，输出还原到原图坐标。每帧检测最多三个人体候选，只有唯一候选与上帧位置吻合时才复用关键点跟踪区域。显卡初始化失败时回退原 MediaPipe 三候选 CPU。握杠时从原图裁剪头部，面部模型在原像素上确认下巴，并按标记的杠线上沿判断过杠。原码流录像继续由独立的压缩包队列写入。

引体向上的旧命令行入口使用默认模型且提供 `--test-region` 时优先显卡。沿用全画面检测或指定自定义人体模型时，使用原 MediaPipe CPU 路径。大幅原图通过单帧共享内存传给识别子进程，供面部与机位检查使用。

## 安装与模型来源

Windows 源码安装：

```powershell
.venv\Scripts\python.exe -m pip install -e ".[desktop,gpu,dev]"
.venv\Scripts\python.exe -X utf8 scripts\setup_gpu.py
```

显卡依赖为 `onnxruntime-directml==1.20.1`。当前机器实测 1.23.0、1.24.4 的动态库初始化失败，1.20.1 可加载并运行 DirectML，故固定已验证版本；不需要改系统安全设置或安装 CUDA。首次升级后重启客户端。

模型仍存放在根目录 `models/`。下载脚本校验 SHA-256，原有文件不覆盖；客户端运行时不联网下载。原 `.task` 模型不修改。


| 文件 | 来源 | SHA-256 |
| --- | --- | --- |
| `person_detection_mediapipe_2023mar.onnx` | [OpenCV Zoo](https://github.com/opencv/opencv_zoo/tree/48b10fa505aeb51fbd127fc60a5c660040e823b7/models/person_detection_mediapipe)，固定提交 | `47fd5599d6fa17608f03e0eb0ae230baa6e597d7e8a2c8199fe00abea55a701f` |
| `pose_landmark_full.onnx` | [ailia 的 BlazePose Full](https://github.com/ailia-ai/ailia-models/tree/master/pose_estimation_3d/blazepose-fullbody)，[模型下载](https://storage.googleapis.com/ailia-models/blazepose-fullbody/pose_landmark_full.onnx) | `347593d498d779228495e9d3d19b0f5fd36ae94e38d56d12193a9a05559926e1` |

OpenCV 的检测与几何参考使用 Apache-2.0，许可原文保留在随包分发的 [许可证](../src/sport_vision/resources/licenses/OpenCV-Zoo-Apache-2.0.txt)。Full 关键点模型由 ailia 从 Google MediaPipe 模型转换发布，原始模型与说明见 [MediaPipe](https://github.com/google-ai-edge/mediapipe/blob/master/docs/solutions/models.md#pose)。本项目只使用 ONNX Runtime 执行模型，不引入 ailia SDK。DirectML 配置遵循 [微软执行后端说明](https://onnxruntime.ai/docs/execution-providers/DirectML-ExecutionProvider.html)，使用顺序执行并关闭内存模式优化。

## 运行方式与回退

- 仰卧起坐逐帧更新人体候选，关键点输出保持原图坐标、原有 33 点编号和可见度。通过仿射变换直接生成 256×256 的人体区域，候选位置对应明确时复用取景区域。
- 单人预览仍保留原始采集尺寸，推理缩放后按宽、高分别还原坐标。双人和四人保留原有 960 最长边解码优化；统一模型配置不会改写原始录像。
- 仰卧起坐从唯一满足低位准备姿势的人体建立位置参考。锁定后根据原位与相邻观测的下肢几何关系确认目标，无法确认时暂停计数。多人同时在同一机位就位、完全遮挡或在同一位置互换时，姿态信息可能不足以区分身份。
- 人体区域按辅助圆半径再扩展 1.25 倍，保留模型训练时要求的裁剪边距，坐标还原使用同一仿射变换。依据 [MediaPipe 的区域转换配置](https://github.com/google-ai-edge/mediapipe/blob/master/mediapipe/modules/pose_landmark/pose_landmarks_to_roi.pbtxt)。先前漏掉这一扩展，会造成手脚接近裁剪边缘、骨架跳变和跟踪丢失；此修复保持模型文件、显卡后端和原始录像不变。
- 单人、双人和四人的网络采集均优先使用 NVIDIA 硬件解码。双人、四人在 YUV 转 BGR 时直接将识别画面的最长边限制为 960，避免生成和复制完整 2K BGR；单人保持完整采集尺寸和标杠坐标。USB 采集仍走原流程。原始录像仍来自独立的压缩包队列，保持原码流、原分辨率与源时间戳。硬件解码初始化失败时明确回退 CPU；开测中解码失败仍中断该路，不拼接继续测试。
- 普通录像压力回放在转 BGR 时直接按原比例下采样至最长边 960，小画面不放大；避免先生成完整 2K BGR 再缩放和传输。此步骤只影响推理预览，素材文件和原码流录像不修改。
- 显卡初始化失败或缺少显卡模型时，回退对应的 MediaPipe CPU 模式，并记录诊断日志。开测中的模型故障按原规则中断该路并保存。
- 接收、推理和预览独立：采集继续接收全部可解码画面；待推理队列只保留最新待处理帧；四宫格最多每路 30 次/秒绘制。预览缩到最长 800×600 范围，避免反复复制和绘制完整 2K 画面；Qt 直接接收 BGR 图像，减少颜色转换和复制。单人标杠坐标不受四路缩略图影响。

## 页面数字的含义

“接收”统计实际完成解码的帧事件，不读取标称帧率，也不按界面刷新次数计数。“识别”统计当前后端返回成功结果的帧事件。两者都采用两秒短窗口，停止输出后过期为零。接收数值包含网络与解码因素，不能单独作为网络包接收速率。

“显卡／CPU”来自实际模型工作进程上报的执行后端；鼠标停留在状态文字上可查看适配器名称和回退原因。不是按电脑是否装有显卡推测。接收 50 帧而识别低于 50 帧时，仍可能是推理、进程传输、调度或解码竞争；源画面不会为等推理而逐帧积压。

状态文字的鼠标提示还显示“显卡硬解／CPU 解码”，区分视频解码和姿态推理。

## 本机验证与边界

- 同一段有人录像，四路各 100 帧同时运行，旧 CPU 四人候选检测平均每路约 17.31 帧/秒；单人 Full 显卡后端平均约 68.88 帧/秒。此数字只包含推理调用及其进程传输，不包括现场网络解码与界面，不能承诺实机识别达到该数值。
- ONNX Runtime 运行剖析已确认检测器和关键点模型使用 DirectML 执行分区；DXGI 选中 RTX 3050。第一次候选轻量模型已放弃，交付版本使用 Full 模型。
- 四路本地 640×360、50 帧/秒合成视频，实际接收约 50.0～50.4，识别约 46.0～48.0 帧/秒，四路均报告 RTX 3050。准备录像、取消、口令开测、复位、八条独立归档、回放和进程退出通过。
- 完整取流优化后，同一段真实 2560×1440 HEVC、约 50 帧/秒录像四路按原速回放，NVDEC 硬解和 DirectML 均启用，接收约 49～50、识别约 31～35 帧/秒，没有解码队列满错误。此结果包含实际解码、BGR 缩放和控制器预览，仍未包含现场网络波动与真实 Qt 渲染。比纯推理数字更接近四路实机场景。
- 新旧关键点管线不保证逐点数值完全相同。有人录像的 100 帧片段中，新后端有 97 帧返回人体，原后端 100 帧；性能提升不是准确度等价证明。另两段历史短录像新旧都未形成有效计数，不能作为有效动作计数验收。四台实机、真实仰卧起坐仍需老师逐次人工对照。
- 此前单人页和普通录像压力回放使用 `num_poses=4` 的 CPU 路径，与双人、四人不同。MediaPipe 0.10.35 的[官方图配置](https://github.com/google-ai-edge/mediapipe/blob/v0.10.35/mediapipe/tasks/cc/vision/pose_landmarker/pose_landmarker_graph.cc#L285)仅在单人视频模式启用关键点时间平滑；未跟踪到配置人数时还会重新执行人体检测。统一路径消除了按页面人数选择不同推理配置的差异，具体动作准确度仍以同一原始 PTS 的逐次人工对照为准。

相关检查：`tests/test_frame_rate.py`、`tests/test_single_pose.py`、`tests/test_network_feed.py` 和桌面测试。显卡链路可用以下命令验证：

```powershell
.venv\Scripts\python.exe -X utf8 scripts\smoke_quad.py --fps 50 --require-gpu
.venv\Scripts\python.exe -X utf8 scripts\benchmark_quad.py --video "本地录像.mp4" --frames 100 --report "output/新的性能报告.json"
.venv\Scripts\python.exe -X utf8 scripts\benchmark_capture.py --video "至少十秒的原始录像.mp4" --report "output/新的取流报告.json"
```
