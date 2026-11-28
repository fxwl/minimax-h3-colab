# H3 Toybox · 智能生产工作台（Colab）

[![在 Colab 打开](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/fxwl/minimax-h3-colab/blob/quality-colab/H3_Toybox.ipynb)

保留原版素材库、首尾帧、参考素材、视频续写、图片生成、短片智能体和提示词改写。在网页直接选择生产模式，无需重新运行笔记本。

## 生产模式

| 模式 | 视频主模型 | 文字编码器 | 视频 VAE |
|---|---|---|---|
| 极致画质（资源允许时默认） | TriPRISM BF16 | Qwen3-VL 32B BF16 | FP16 |
| 高质量生产 | TriPRISM INT8 ConvRot | Qwen3-VL 32B 量化版 | FP16 |
| 高速生产 | FastH3 Omni NVFP4（Blackwell）或 FP8（其他架构） | Qwen3-VL 32B 量化版 | FP16 |

三种模式均使用 FP32 音频 VAE、原生分辨率采样，8 步为初始实验配方。高质量模式不自动降低精度、分辨率或时长。

## 智能并发与批量生成

- 提交任务时记录模式、规格、模型和参考素材；切换模式不会影响已提交的任务。
- 页面可一次提交 1、2、4、6、8 个视频或图片任务。相同提示词使用不同随机种子；指定种子时依次递增。
- 调度器先采集同类任务的显存、系统内存、GPU 利用率与耗时，再按资源情况决定是否启用额外推理进程。
- 初版最多 2 个独立 Worker；资源不足、监测失败、吞吐下降或不同模型时保守串行。确认并行 OOM 时降为串行重试一次，不降低画质。依赖上一个片段的视频续写保持独占执行。
- 独立 Worker 共享磁盘权重文件，但不能共享显存中的模型参数，因此不保证并发一定更快。网页实时显示执行、排队、进程和显存状态。

## 第一次：预下载所有模型到云盘

[**打开独立模型预下载 Notebook**](https://colab.research.google.com/github/fxwl/minimax-h3-colab/blob/quality-colab/H3_Model_Download.ipynb)

预下载不要求 GPU，不安装 ComfyUI，默认一次性把三种生产模式（包括 Blackwell NVFP4 和其他架构 FP8 版本）、低显存兼容模型、图片生成和提示词改写模型最终存入谷歌云盘 `MyDrive/H3_models`。默认智能加速：按本地磁盘空间暂存模型，下载与归档重叠执行，校验归档后释放下载器创建的本地副本；也可选择直接写入云盘。复用已完成文件并保留旧暂存文件；模型清单记录文件大小和远端版本。首次需要足够的 Google Drive 配额，准确总量以程序检查为准。云盘挂载、网络带宽、磁盘速度及服务限流仍可能影响速度。智能加速自动预留 12 GiB 本地空间，恢复上游的单文件下载方式，由 Hugging Face Xet 按默认设置并行下载数据块，不再并发多个文件或人为调整 Xet 性能参数。云盘归档独立单线程执行，下载完成即可继续下载下一文件，旧的本地或云盘暂存文件优先继续。进度面板保留文件字节进度、总进度、实时速度、预计剩余时间、归档状态及内存和磁盘占用。

每次启动先恢复归档清单、查找已知旧下载路径中的完整模型并去重，再下载缺失文件。默认对完整重复副本做 SHA-256 内容核对，确认一致才删除；不同版本和未归档的断点文件保留。新归档写入同步、大小校验及清单保存后释放本地暂存。已归档模型对应的旧本地 ComfyUI 副本可转换为云盘链接。去重仅限已知模型路径，请停止旧下载与推理进程后执行。默认在整轮结束、下载子进程报错或手动停止且子进程退出后调用 Colab `drive.flush_and_unmount()`，完成同步后再关闭运行环境，另开生产 Notebook；无需为了下载模型等待 G4。

## 三步启动

1. 在 Colab 选择 G4 96GB、高内存运行环境（推荐），运行环境检查与安装。
2. 挂载当前 GPU 兼容的已缓存模型。默认「智能按需缓存」，启动时只建立链接；任务执行前才缓存所需权重，也可选「仅云盘（节省磁盘）」。L4 兼容模式仍使用原版 PRISM INT8。
3. 启动网页，在「生产模式」选择所需配置。作品默认保存到谷歌云盘。

第②、③步的用户参数均使用简体中文。低显存或低系统内存时，极致画质不可选，不会偷偷替换已提交任务的模型。

| 谷歌云盘目录 | 内容 |
|---|---|
| `MyDrive/H3_models` | 视频、图片、文字编码器、VAE、改写模型权重缓存 |
| `MyDrive/H3Toybox` | 素材、生成的视频和图片、任务历史与配置 |

云盘缓存与 GPU 无关，预下载阶段可把全部版本准备好。推理阶段只引用当前硬件允许的模式；模型实际加载由网页提交的工作流决定。默认使用任务级本地缓存，容量上限为本地磁盘总量的 60%，并预留至少 20 GiB 或磁盘总量 15%（取较大者）。只在两个推理进程空闲时按最近使用时间回收托管权重，空间不足自动直接读取云盘；不修改模型精度，不删除云盘模型、素材、作品或未知文件。旧的已核实相同的本地模型可以纳入托管缓存。网页显示缓存进度和剩余磁盘。其他程序及云盘挂载内部缓存仍可能占用本地空间。云盘挂载失败时停止，避免作品丢失。

## 网页访问和视频播放优化

- 使用 Colab 官方网页入口；账号不同时，在 Chrome 或 Edge 新建个人资料登录运行 Colab 的 Google 账号，再打开笔记本和工作台。
- 第③-b步恢复原 Cloudflare 备用访问入口，仅在运行平台允许外部隧道时使用。临时网址不具备登录认证，不要公开分享。
- 成品、素材和静态文件按块传输，支持单段 HTTP Range、HEAD、ETag 和 Last-Modified；视频不再要求后端先读入整个文件。历史视频默认不预下载，图片延迟加载。
- 此优化同样可用于自己控制的独立 GPU 服务器。使用自有反向代理前须确认运行平台允许外部接入并配置 HTTPS、认证与访问权限；托管 Colab 请遵守[官方使用限制](https://research.google.com/colaboratory/faq.html)。

## 验证与授权

- 建议先以 720P、5 秒生成，再尝试更高分辨率和长视频。三种模式、并发吞吐及画质仍需真实 GPU 对照测试。
- 模型来源：[TriPRISM](https://huggingface.co/OliviaRossi/Minimax-H3-Sulphur3-10Erosmax-SingularityV2-TriPrism)、[FastH3 Omni](https://huggingface.co/FastVideo)、[Comfy-Org H3](https://huggingface.co/Comfy-Org/MiniMax-H3)、[P-H3-Image](https://huggingface.co/PrunaAI/P-H3-Image-Comfy)。请遵守模型各自的授权。
- 重新生成笔记本：`python tools/build_notebooks.py`。
- CPU 回归测试：`python -m unittest discover -s tests -v`。
- 原版与经典智能并发版保留在 [main](https://github.com/fxwl/minimax-h3-colab/tree/main) 和 [adaptive-colab](https://github.com/fxwl/minimax-h3-colab/tree/adaptive-colab)，其他原始用法请见[上游项目](https://github.com/dseditor/minimax-h3-colab)。
