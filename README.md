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

## 三步启动

1. 在 Colab 选择 G4 96GB、高内存运行环境（推荐），运行环境检查与安装。
2. 自动下载当前可用的视频模型，默认安装 P-H3-Image 和本地提示词改写模型，启用谷歌云盘缓存。低显存环境自动使用原版 PRISM INT8 兼容配方，不下载不可用的新模型。
3. 启动网页，在「生产模式」选择所需配置。作品默认保存到谷歌云盘。

第②、③步的用户参数均使用简体中文。低显存或低系统内存时，极致画质不可选，不会偷偷替换已提交任务的模型。

| 谷歌云盘目录 | 内容 |
|---|---|
| `MyDrive/H3_models` | 视频、图片、文字编码器、VAE、改写模型权重缓存 |
| `MyDrive/H3Toybox` | 素材、生成的视频和图片、任务历史与配置 |

首次模型缓存大小随 GPU 和所选功能变化，准确大小由下载前检查给出。L4 不下载 BF16 和其他高显存视频模型；G4 满足资源条件时才准备全部三种模式。模型权重复用，空间不足时直接下载至云盘并链接，无需先在本地存放整个大文件。第②步也可明确选择「仅云盘（节省磁盘）」。云盘本身必须有足够空间，已有权重不自动删除。云盘挂载失败时默认停止，避免作品悄悄存入临时目录。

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
