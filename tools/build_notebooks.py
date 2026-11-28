# -*- coding: utf-8 -*-
"""產生兩本 Colab 筆記本（在 repo 根目錄執行：python tools/build_notebooks.py）
  H3_Basic_ComfyUI.ipynb   基礎：ComfyUI＋H3 模型組，不帶工作流
  H3_Digital_Human.ipynb   數字人：基礎＋工作流＋上傳照片／貼提示詞／生成
筆記本是產物，要改請改這支再重新產生。"""
import json, io, os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
api = json.load(io.open('workflows/H3_digital_human_api.json', encoding='utf-8'))
fix_src = io.open('tools/userdata_slash_fix.py', encoding='utf-8').read()
ui_wf = io.open('workflows/H3_digital_human.json', encoding='utf-8').read()
sample_prompt = api['7']['inputs']['prompt']
api['7']['inputs']['prompt'] = ''


def md(s):
    return {'cell_type': 'markdown', 'metadata': {}, 'source': s}


def code(s):
    return {'cell_type': 'code', 'metadata': {'cellView': 'form'}, 'execution_count': None, 'outputs': [], 'source': s}


TQ = '"' * 3
cells = [
    md("""# MiniMax H3 數字人｜Colab 版（一張照片＋一段提示詞 → 會說話的影片）

由上往下依序執行。**執行階段請選 L4 GPU**（A100 也可以但很耗點數；T4 跑不動）。

| 步驟 | 做什麼 | 時間（主人 L4 實測） |
|---|---|---|
| ① 檢查＋安裝 | GPU／驅動不符就停下，不安裝；通過才裝 ComfyUI＋節點 | 約 1 分鐘 |
| ② 啟動 | 背景啟動 ComfyUI，工作流放進清單 | 約 1 分鐘 |
| ③ 開介面 | Colab 內建代理（推薦）；③-b 是 cloudflare 備援 | 數秒 |
| ④ 下載模型 | 約 37 GB（ComfyUI 確定正常才下載） | 約 1 分鐘 |
| ⑤ 上傳照片 | 人物照一張 | — |
| ⑥ 貼提示詞 | 用 H3 提示詞 skill 產生後整段貼上 | — |
| ⑦ 生成 | 10 秒影片 | 約 4 分鐘 |

只想用介面操作節點：跑 ①②③④ 就好。只想用表單生成影片：③ 可以跳過。

**Hugging Face 權杖（建議）**：左側欄「🔑 密鑰」新增 `HF_TOKEN`（請用**唯讀**權杖），並開啟「筆記本存取權」。

**交給桌面版 AI 生成**：跑 ①②③-b④，把 ③-b 的網址交給裝了 `h3-colab-digital-human` skill 的 AI（skill 在 repo 的 `skills/`）。

模型：`Minimax-h3_Singularity_x_10Eros-Max_PRISM`（int8，加速已融合，6 步）＋官方 Qwen3-VL 文字編碼器與 VAE。授權依照各來源模型。

最新版：<https://github.com/dseditor/minimax-h3-colab>"""),
    code("#@title ① 檢查環境＋安裝 ComfyUI（GPU 或驅動不符就停下，不會安裝）\nFIX_SRC = " + repr(fix_src) + """
import torch, shutil, subprocess, sys, os
from pathlib import Path
if not torch.cuda.is_available():
    raise RuntimeError('沒有 GPU：請到「執行階段 → 變更執行階段類型」選 L4 GPU，再重跑這格')
cap = torch.cuda.get_device_capability(0)
drv = subprocess.run(['nvidia-smi', '--query-gpu=driver_version', '--format=csv,noheader'], capture_output=True, text=True).stdout.strip()
print('GPU:', torch.cuda.get_device_name(0), '| capability', cap, '| VRAM', round(torch.cuda.get_device_properties(0).total_memory / 2**30, 1), 'GiB')
print('驅動:', drv, '| 目前 PyTorch CUDA:', torch.version.cuda, '| 可用磁碟', round(shutil.disk_usage('/content').free / 2**30, 1), 'GiB')
if cap < (8, 0):
    raise RuntimeError(f'這張卡（capability {cap}）跑不動 int8 模型，沒有安裝任何東西。請換 L4（或 A100）再重跑。')
if int(drv.split('.')[0]) < 580:
    raise RuntimeError(f'驅動 {drv} 不支援 CUDA 13（需要 580 以上），沒有安裝任何東西。請換一台執行階段（L4）再試。')
print('✅ 環境檢查通過，開始安裝')
# HF 權杖先放進環境變數：之後啟動的 ComfyUI（含 ListHelper 的模型下載節點）都會沿用
try:
    from google.colab import userdata
    os.environ['HF_TOKEN'] = userdata.get('HF_TOKEN'); print('已讀到 HF_TOKEN')
except Exception:
    print('沒有設定 HF_TOKEN，之後改用匿名下載（人多時可能被限速）')
COMFY = Path('/content/ComfyUI')
if not COMFY.exists():
    subprocess.run(['git', 'clone', '--depth', '1', 'https://github.com/Comfy-Org/ComfyUI.git', str(COMFY)], check=True)
if not (torch.version.cuda or '').startswith('13'):
    print('安裝 CUDA 13 版 PyTorch（int8 ConvRot 權重需要）…')
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'torch', 'torchvision', 'torchaudio',
                    '--index-url', 'https://download.pytorch.org/whl/cu130'], check=True)
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '-r', str(COMFY / 'requirements.txt'), 'huggingface_hub', 'hf_xet'], check=True)
# 預裝 ListHelper 節點組（含 ModelDownloader：在介面裡從 Hugging Face 抓模型）
LH = COMFY / 'custom_nodes' / 'ComfyUI-ListHelper'
if not LH.exists():
    subprocess.run(['git', 'clone', '--depth', '1', 'https://github.com/dseditor/ComfyUI-ListHelper.git', str(LH)], check=True)
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '-r', str(LH / 'requirements.txt')], check=True)
# Colab 內建代理（③）會把網址的 %2F 解開，工作流清單點開會 404 → 裝一個補路由的小節點
FIX = COMFY / 'custom_nodes' / 'colab_userdata_slash_fix'
FIX.mkdir(parents=True, exist_ok=True)
(FIX / '__init__.py').write_text(FIX_SRC, encoding='utf-8')
# 節點管理器（ComfyUI-Manager 已併入官方，用 pip 套件＋啟動旗標 --enable-manager）
if (COMFY / 'manager_requirements.txt').exists():
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '-r', str(COMFY / 'manager_requirements.txt')], check=True)
out = subprocess.run([sys.executable, '-c', 'import torch;print(torch.__version__, torch.version.cuda, torch.cuda.is_available())'],
                     capture_output=True, text=True)
print('ComfyUI 會用的 PyTorch：', out.stdout.strip(), out.stderr[-300:])
"""),
    code("#@title ② 啟動 ComfyUI（背景執行）＋把 H3 數字人工作流放進清單\nUI_WORKFLOW = " + repr(ui_wf) + """
import subprocess, time, urllib.request, sys
# --enable-cors-header：經 cloudflare 通道開介面時，瀏覽器的 Origin（trycloudflare 網址）
# 跟轉進來的 Host（127.0.0.1）對不上，ComfyUI 預設會回 403「存取遭拒」；開這個旗標才放行。
if 'server' in globals() and server.poll() is None:
    server.terminate(); server.wait(); print('已關閉舊的 ComfyUI，重新啟動')
# --enable-compress-response-body：介面要抓一大包節點清單和前端檔案，壓縮後走通道快很多。
# 節點管理器安全等級：normal- ＝可從清單裝節點，也可用 Git 網址安裝（本機模式下）。
# 這台 Colab 用完即丟；但 HF_TOKEN 在環境變數裡，自訂節點讀得到 → HF 權杖請用「唯讀」的。
cfg = COMFY / 'user' / '__manager' / 'config.ini'
cfg.parent.mkdir(parents=True, exist_ok=True)
if not cfg.exists():
    cfg.write_text('[default]\\nsecurity_level = normal-\\n', encoding='utf-8')
# 工作流放進清單（③、③-b 都看得到）；檔名用英文，避免網址編碼在代理上出問題
wf_dir = COMFY / 'user' / 'default' / 'workflows'
wf_dir.mkdir(parents=True, exist_ok=True)
(wf_dir / 'H3_digital_human.json').write_text(UI_WORKFLOW, encoding='utf-8')
old_cn = wf_dir / 'H3數字人.json'
if old_cn.exists(): old_cn.unlink()
Path('/content/H3_digital_human.json').write_text(UI_WORKFLOW, encoding='utf-8')
log = open('/content/comfyui.log', 'w')
server = subprocess.Popen([sys.executable, 'main.py', '--listen', '127.0.0.1', '--port', '8188', '--enable-cors-header', '--enable-manager', '--enable-compress-response-body'],
                          cwd=str(COMFY), stdout=log, stderr=subprocess.STDOUT)
for i in range(180):
    try:
        urllib.request.urlopen('http://127.0.0.1:8188/system_stats', timeout=2)
        print('ComfyUI 已啟動'); break
    except Exception:
        time.sleep(2)
else:
    print(open('/content/comfyui.log').read()[-3000:])
    raise RuntimeError('ComfyUI 沒有啟動成功，看上面的紀錄')
"""),
    code("""#@title ③ 開啟 ComfyUI 介面（推薦：Colab 內建代理，快、穩、網址不外流）
# 執行後下面會出現一個連結；顯示成 localhost 也沒關係，直接點它就會開新分頁。
# ⚠️ 開分頁的瀏覽器必須登入「跟這本 Colab 同一個 Google 帳號」；帳號不同就改用下一格 ③-b。
from google.colab import output
output.serve_kernel_port_as_window(8188)
# 如果左側工作流清單打不開（404），按下面下載 JSON，直接拖進 ComfyUI 畫面就好
from google.colab import files
files.download('/content/H3_digital_human.json')
"""),
    code("""#@title ③-b（備援）用 cloudflare 網址開介面：瀏覽器登入的 Google 帳號和 Colab 不同時用這格
# 會產生一個 trycloudflare 網址，點開就是 ComfyUI；也是交給桌面版 AI 操作時要給的網址。
# ⚠️ 網址沒有密碼，拿到的人都能用你的 GPU —— 不要貼到公開的地方。
import subprocess, re, time, json, urllib.request
if not Path('/content/cloudflared').exists():
    subprocess.run(['wget', '-q', '-O', '/content/cloudflared',
                    'https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64'], check=True)
    subprocess.run(['chmod', '+x', '/content/cloudflared'], check=True)
# 通道的輸出寫進檔案，不要接 PIPE：PIPE 沒人讀會塞滿，通道就卡住，網頁停在載入畫面
if 'tun' in globals() and tun.poll() is None:
    tun.terminate(); tun.wait()
open('/content/cloudflared.log', 'w').close()
tun = subprocess.Popen(['/content/cloudflared', 'tunnel', '--no-autoupdate', '--url', 'http://127.0.0.1:8188'],
                       stdout=open('/content/cloudflared.log', 'a'), stderr=subprocess.STDOUT)
url = None
for i in range(60):
    time.sleep(1)
    m = re.search(r'https://[a-z0-9-]+\.trycloudflare\.com', open('/content/cloudflared.log').read())
    if m:
        url = m.group(0); break
print('👉 ComfyUI 介面：', url or '（沒拿到網址，看 /content/cloudflared.log）')
"""),
    code("""#@title ④ 下載模型（約 37 GB）
# 預設直接從 Hugging Face 下載（最快）。HF 權杖已在 ① 讀入。
# 只有在 Hugging Face 撞到流量上限時，才勾選 USE_DRIVE_CACHE：
#   勾選後會從「我的雲端硬碟/H3_models」複製（比 HF 慢），雲端硬碟沒有的檔案才去 HF 抓並順便存一份。
USE_DRIVE_CACHE = False  #@param {type:"boolean"}
from huggingface_hub import hf_hub_download
import shutil, os
CACHE = None
if USE_DRIVE_CACHE:
    from google.colab import drive
    drive.mount('/content/drive')
    CACHE = Path('/content/drive/MyDrive/H3_models'); CACHE.mkdir(parents=True, exist_ok=True)
files = [
    ('OliviaRossi/Minimax-h3_Singularity-x-10Eros-Max_PRISM', 'Minimax-h3_Singularity_x_10Eros-Max_PRISM_int8.safetensors', 'diffusion_models'),
    ('Comfy-Org/MiniMax-H3', 'text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors', 'text_encoders'),
    ('Comfy-Org/MiniMax-H3', 'vae/minimax_h3_video_vae_int8_convrot.safetensors', 'vae'),
    ('Comfy-Org/MiniMax-H3', 'vae/minimax_h3_audio_vae_fp32.safetensors', 'vae'),
]
for repo, name, folder in files:
    target = COMFY / 'models' / folder / Path(name).name
    target.parent.mkdir(parents=True, exist_ok=True)
    cached = CACHE / Path(name).name if CACHE else None
    if not target.is_file():
        if cached and cached.is_file():
            print('從雲端硬碟複製', cached.name); shutil.copy(str(cached), str(target))
        else:
            got = Path(hf_hub_download(repo_id=repo, filename=name, local_dir='/content/hf'))
            shutil.move(str(got), str(target))
    if cached and not cached.is_file():
        print('存一份到雲端硬碟', cached.name); shutil.copy(str(target), str(cached))
    print(folder, target.name, f'{target.stat().st_size / 2**30:.1f} GiB')
"""),
    code("""#@title ⑤ 上傳人物照（一張）
from google.colab import files
from IPython.display import Image as _Img, display
up = files.upload()
IMAGE_NAME = list(up)[0]
(COMFY / 'input').mkdir(exist_ok=True)
(COMFY / 'input' / IMAGE_NAME).write_bytes(up[IMAGE_NAME])
display(_Img(data=up[IMAGE_NAME], width=320))
"""),
    code("#@title ⑥ 貼上提示詞＋設定（執行後下方會出現輸入框）\n"
         "# 執行這格後，下面會出現一個大的輸入框：把 skill 產生的整段提示詞直接貼進去就好，\n"
         "# 不用管引號、換行。貼完不用再執行這格，直接執行 ⑦。\n"
         "import ipywidgets as W\n"
         "from IPython.display import display\n"
         "SAMPLE_PROMPT = " + repr(sample_prompt) + "\n"
         """_keep = prompt_box.value if 'prompt_box' in globals() else SAMPLE_PROMPT   # 重跑這格不會洗掉已貼的內容
prompt_box = W.Textarea(value=_keep, placeholder='把整段提示詞貼在這裡',
                        layout=W.Layout(width='100%', height='320px'))
dur_box = W.IntSlider(value=10, min=5, max=15, step=1, description='秒數')
mp_box = W.FloatText(value=0.4, description='百萬像素')
seed_box = W.IntText(value=-1, description='seed（-1 隨機）')
clear_btn = W.Button(description='清空輸入框')
clear_btn.on_click(lambda _: setattr(prompt_box, 'value', ''))
count = W.HTML()
def _count(change=None):
    n = len(prompt_box.value.split())
    count.value = f'<b>{n}</b> 個英文字（官方建議 350～500）'
prompt_box.observe(_count, names='value'); _count()
display(W.VBox([W.HBox([clear_btn, count]), prompt_box, dur_box, mp_box, seed_box]))
"""),
    code("#@title ⑦ 生成影片\n"
         "import json, random, time, urllib.request\n"
         "from IPython.display import Video, display\n"
         "WORKFLOW = json.loads(" + repr(json.dumps(api, ensure_ascii=False)) + ")\n"
         """p = json.loads(json.dumps(WORKFLOW))
PROMPT = prompt_box.value.strip()
assert PROMPT, '⑥ 的輸入框是空的，請先貼上提示詞'
print('這次送出的提示詞開頭：', PROMPT[:160].replace(chr(10), ' '), '…（共', len(PROMPT.split()), '字）')
DURATION_SECONDS, MEGAPIXELS, SEED = dur_box.value, mp_box.value, seed_box.value
p['7']['inputs']['prompt'] = PROMPT
p['5']['inputs']['image'] = IMAGE_NAME
p['56']['inputs']['value'] = int(DURATION_SECONDS)
p['61']['inputs']['megapixels'] = float(MEGAPIXELS)
p['54']['inputs']['seed'] = SEED if SEED >= 0 else random.randint(0, 2**50)
req = urllib.request.Request('http://127.0.0.1:8188/prompt', data=json.dumps({'prompt': p}).encode(),
                             headers={'Content-Type': 'application/json'})
try:
    pid = json.loads(urllib.request.urlopen(req).read())['prompt_id']
except urllib.error.HTTPError as e:
    raise RuntimeError(e.read().decode()[:2000])
t0 = time.time(); print('已送出，生成中…（seed', p['54']['inputs']['seed'], '）')
while True:
    time.sleep(10)
    h = json.loads(urllib.request.urlopen('http://127.0.0.1:8188/history/' + pid).read())
    if pid in h:
        st = h[pid]['status']
        if st.get('status_str') == 'error':
            print(json.dumps(st, ensure_ascii=False)[:3000]); raise RuntimeError('生成失敗')
        break
    print(f'  {int(time.time() - t0)} 秒', end='\\r')
vids = [v for o in h[pid]['outputs'].values() for v in o.get('images', []) + o.get('videos', []) if v['filename'].endswith('.mp4')]
out = COMFY / 'output' / vids[0]['subfolder'] / vids[0]['filename']
print(f'完成，{(time.time() - t0) / 60:.1f} 分鐘：', out)
display(Video(str(out), embed=True, width=640))
from google.colab import files; files.download(str(out))
"""),
    code("""#@title 🔍 出問題時跑這格：看 GPU 與 ComfyUI 紀錄
import subprocess
print(subprocess.run(['nvidia-smi'], capture_output=True, text=True).stdout)
log = open('/content/comfyui.log', encoding='utf-8', errors='ignore').read()
keys = ('error', 'Error', 'int8', 'quant', 'fallback', 'out of memory', 'loaded', 'Prompt executed')
print('\\n'.join(l for l in log.splitlines() if any(k in l for k in keys))[-4000:])
"""),
]


def without(cell, *snippets):
    """從共用格子拿掉數字人專用的片段；片段找不到就報錯，避免改了上面卻靜默沒拿掉。"""
    src = cell['source']
    for s in snippets:
        assert s in src, '找不到要拿掉的片段：' + s[:60]
        src = src.replace(s, '')
    return dict(cell, source=src)


HEAD_BASIC = md("""# MiniMax H3｜ComfyUI 基礎版（Colab）

在 Colab 上裝好 ComfyUI 與 MiniMax H3 模型組，**不帶任何工作流**——開好介面後自己拉節點、或拖入自己的工作流學習。
由上往下依序執行。**執行階段請選 L4 GPU**（A100 也可以但很耗點數；T4 跑不動）。

| 步驟 | 做什麼 | 時間（L4 實測） |
|---|---|---|
| ① 檢查＋安裝 | GPU／驅動不符就停下，不安裝；通過才裝 ComfyUI＋節點管理器＋ListHelper | 約 1 分鐘 |
| ② 啟動 | 背景啟動 ComfyUI | 約 1 分鐘 |
| ③ 開介面 | Colab 內建代理（推薦）；③-b 是 cloudflare 備援 | 數秒 |
| ④ 下載模型 | 約 37 GB（ComfyUI 確定正常才下載） | 約 1 分鐘 |

想直接做「會說話的數字人」：改開同一個 repo 的 `H3_Digital_Human.ipynb`。

**Hugging Face 權杖（建議）**：左側欄「🔑 密鑰」新增 `HF_TOKEN`（請用**唯讀**權杖），並開啟「筆記本存取權」。

模型：`Minimax-h3_Singularity_x_10Eros-Max_PRISM`（int8，加速已融合，6 步）＋官方 Qwen3-VL 文字編碼器與 VAE。授權依照各來源模型。

最新版：<https://github.com/dseditor/minimax-h3-colab>""")

C2_BASIC = without(cells[2],
    '＋把 H3 數字人工作流放進清單\nUI_WORKFLOW = ' + repr(ui_wf),
    """# 工作流放進清單（③、③-b 都看得到）；檔名用英文，避免網址編碼在代理上出問題
wf_dir = COMFY / 'user' / 'default' / 'workflows'
wf_dir.mkdir(parents=True, exist_ok=True)
(wf_dir / 'H3_digital_human.json').write_text(UI_WORKFLOW, encoding='utf-8')
old_cn = wf_dir / 'H3數字人.json'
if old_cn.exists(): old_cn.unlink()
Path('/content/H3_digital_human.json').write_text(UI_WORKFLOW, encoding='utf-8')
""")
C3_BASIC = without(cells[3], """# 如果左側工作流清單打不開（404），按下面下載 JSON，直接拖進 ComfyUI 畫面就好
from google.colab import files
files.download('/content/H3_digital_human.json')
""")

# ---------------------------------------------------------------- H3 Toybox（網頁前端）
# ComfyUI 只當背景引擎、不開它的介面；瀏覽器只開 toybox/ 這個前端（Colab 內建代理）。
TOYBOX = [
    md("# H3 Toybox｜智能生产工作台（Colab）\n\n**默认使用极致画质，支持智能并发。** 打开网页后直接选择生产模式，无需重新运行 Colab。\n\n| 生产模式 | 视频模型 | 文字编码器 | 特点 |\n|---|---|---|---|\n| 极致画质 | TriPRISM BF16 | Qwen3-VL 32B BF16 | 高精度、原生分辨率、优先成片质量 |\n| 高质量生产 | TriPRISM INT8 ConvRot | 32B 量化版 | 兼顾画质和吞吐量 |\n| 高速生产 | FastH3 Omni NVFP4（Blackwell）或 FP8（其他架构） | 32B 量化版 | 适合批量生成和预览 |\n\n三种模式共用 FP16 视频 VAE 和 FP32 音频 VAE；图片生成默认安装 P-H3-Image。智能调度会先测量同类任务的资源占用，再决定是否并行，显存不足时自动串行，不降低画质。建议 G4 96GB、高内存运行环境；资源不足时，自动隐藏或禁用未安装的生产模式，低显存环境提供兼容模式。\n\n## 首次准备（只需要一次）\n\n[**模型云盘预下载 Notebook**](https://colab.research.google.com/github/fxwl/minimax-h3-colab/blob/quality-colab/H3_Model_Download.ipynb)：可以使用 CPU 或 L4，将所有模式的权重、生图和改写模型直接下载到云盘。此步骤不安装推理环境，也不根据显卡筛掉高精度模型。已缓存的权重以后自动复用。\n\n## 三步启动\n\n1. 检查环境并安装程序。\n2. 挂载模型：默认使用「智能按需缓存」。启动时只建立云盘权重链接，不复制整套模型；实际生成、图片或本地改写任务执行前才尝试缓存所需权重。低显存环境提供原版 PRISM INT8 兼容模式。\n3. 启动网页：默认将图片、视频、素材、任务记录保存到 `我的云端硬盘/H3Toybox`。首次需要授权挂载云盘。\n\n网页保留文生视频、首尾帧、参考素材、视频续写、图片生成、短片智能体和提示词改写功能。\n\n建议先用 720P、5 秒测试，再提高分辨率和时长。三种模式均为待真实 GPU 验证的工作流；不承诺新模型在所有任务中一定优于旧模型。\n\n在 Colab 左侧「密钥」中配置只读 Hugging Face Token（名称必须是 `HF_TOKEN`）。模型授权遵循各原始来源。仓库：[fxwl/minimax-h3-colab](https://github.com/fxwl/minimax-h3-colab/tree/quality-colab)。\n\n## 网页访问与播放优化\n\n默认使用 Colab 官方端口访问入口，保留第③-b步 Cloudflare 备用入口（仅在运行平台允许外部隧道时使用）。同一 Google 账号可通过独立浏览器个人资料登录，不需要切换其他网页的账号。视频采用 HTTP Range 分段读取、按需加载，减少历史作品占用的网络流量。托管 Colab 请遵守 [使用限制](https://research.google.com/colaboratory/faq.html)。\n\n## 本地磁盘智能保护\n\n本地模型缓存上限为磁盘总容量的 60%，并保留至少 20 GiB 或磁盘总容量的 15%（取较大值）。仅在推理进程空闲、没有生成任务时按最近使用时间回收不需要的托管缓存；两个 Worker 共用同一份本地权重。空间不足或复制失败时直接引用云盘模型，不降低模型精度。首次任务可能需要等待本地缓存复制，网页调度面板显示缓存状态。已核实与云盘一致的旧本地副本可纳入托管缓存；不同内容的文件不会覆盖。云盘模型、素材、作品始终保留。若其他程序或云盘挂载自身使用本地磁盘，安全余量无法保证全系统绝对不会耗尽空间。首次升级请在新运行环境中执行①②③，不要在旧推理任务运行中修改模型链接。\n"),
    code("#@title ① 检查环境＋安装 ComfyUI、节点与 H3 Toybox（GPU 或驅动不符就停下，不会安装）\nimport torch, shutil, subprocess, sys, os\nfrom pathlib import Path\nif not torch.cuda.is_available():\n    raise RuntimeError('没有 GPU：请到「执行階段 → 变更执行階段類型」选择 G4（推荐）或其他兼容显卡，再重跑这格')\ncap = torch.cuda.get_device_capability(0)\ndrv = subprocess.run(['nvidia-smi', '--query-gpu=driver_version', '--format=csv,noheader'], capture_output=True, text=True).stdout.strip()\nprint('GPU：', torch.cuda.get_device_name(0), '| 计算能力', cap, '| 显存', round(torch.cuda.get_device_properties(0).total_memory / 2**30, 1), 'GiB')\nprint('驅动:', drv, '| 可用磁盘', round(shutil.disk_usage('/content').free / 2**30, 1), 'GiB')\nif cap < (8, 0):\n    raise RuntimeError(f'这张卡（capability {cap}）跑不动 int8 模型，没有安装任何东西。请換 L4（或 A100）再重跑。')\nif int(drv.split('.')[0]) < 580:\n    raise RuntimeError(f'驅动 {drv} 不支援 CUDA 13（需要 580 以上），没有安装任何东西。请換一台符合驅动需求的执行階段再試。')\nif shutil.disk_usage('/content').free < 16 * 2**30:\n    raise RuntimeError('可用磁盘不足 16 GiB，请选择磁盘更大的运行环境。')\nprint('✅ 环境检查通过，开始安装')\ntry:\n    from google.colab import userdata\n    os.environ['HF_TOKEN'] = userdata.get('HF_TOKEN'); print('已读到 HF_TOKEN')\nexcept Exception:\n    print('没有设定 HF_TOKEN，之后改用匿名下载（人多时可能被限速）')\n\ndef clone(url, dest):\n    if not Path(dest).exists():\n        subprocess.run(['git', 'clone', '--depth', '1', url, str(dest)], check=True)\n    else:\n        subprocess.run(['git', '-C', str(dest), 'pull', '--ff-only'], check=False)\n\nCOMFY = Path('/content/ComfyUI')\nclone('https://github.com/Comfy-Org/ComfyUI.git', COMFY)\nif not (torch.version.cuda or '').startswith('13'):\n    print('安装 CUDA 13 版 PyTorch（int8 ConvRot 權重需要）…')\n    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'torch', 'torchvision', 'torchaudio',\n                    '--index-url', 'https://download.pytorch.org/whl/cu130'], check=True)\nsubprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '-r', str(COMFY / 'requirements.txt'), 'huggingface_hub', 'hf_xet'], check=True)\n# 工作流用到的三个节点组（都不会动到 PyTorch）\nNODES = {\n    'minimax-h3-audio-t8': 'https://github.com/T8mars/comfyui-minimax-h3-audio-T8',        # 語意橋 Semantic Bridge\n    'comfyui-SelfLift': 'https://github.com/facok/comfyui-SelfLift',                      # 低解析度→潜空间放大→高解析度\n    'ComfyUI-H3-Motion-Context': 'https://github.com/NikoDemon80/ComfyUI-H3-Motion-Context',  # 延伸视频（氣鎖）\n}\nfor name, url in NODES.items():\n    clone(url, COMFY / 'custom_nodes' / name)\n# 导演 Skill 只是文字档：放在 custom_nodes 外面，不载入它的节点\nclone('https://github.com/T8mars/comfyui-minimax-h3-prompt-enhancer-T8', '/content/t8-enhancer')\n# H3 Toybox 本体\n# Use the fork and its selected branch, not the upstream checkout.\nAPP_REPO = 'https://github.com/fxwl/minimax-h3-colab.git'\nAPP_BRANCH = 'quality-colab'\nAPP_DIR = Path('/content/minimax-h3-colab')\nif APP_DIR.exists():\n    subprocess.run(['git', '-C', str(APP_DIR), 'remote', 'set-url', 'origin', APP_REPO], check=True)\n    subprocess.run(['git', '-C', str(APP_DIR), 'fetch', '--depth', '1', 'origin', APP_BRANCH], check=True)\n    subprocess.run(['git', '-C', str(APP_DIR), 'checkout', '--detach', 'FETCH_HEAD'], check=True)\nelse:\n    subprocess.run(['git', 'clone', '--depth', '1', '--branch', APP_BRANCH, APP_REPO, str(APP_DIR)], check=True)\nAPP = Path('/content/minimax-h3-colab/toybox')\nprint('ffmpeg:', shutil.which('ffmpeg') or '没有（延伸视频会失败）')\nout = subprocess.run([sys.executable, '-c', 'import torch;print(torch.__version__, torch.version.cuda, torch.cuda.is_available())'],\n                     capture_output=True, text=True)\nprint('ComfyUI 会用的 PyTorch：', out.stdout.strip(), out.stderr[-300:])\nprint('✅ 安装完成')\n"),
    code("#@title ② 挂载已缓存的云盘模型（按当前硬件选择） { display-mode: \"form\" }\n#@markdown 首次请先运行独立的[模型云盘预下载](https://colab.research.google.com/github/fxwl/minimax-h3-colab/blob/quality-colab/H3_Model_Download.ipynb)。此步骤不重复下载已缓存权重。\n使用云盘缓存 = True #@param {type:\"boolean\"}\n#@markdown 默认按实际任务缓存模型，自动回收闲置本地权重；磁盘至少预留 20 GiB 或 15%。仅云盘模式不创建本地权重副本。\n模型存储方式 = \"智能按需缓存\" #@param [\"智能按需缓存\", \"仅云盘（节省磁盘）\"]\n#@markdown 如尚未预下载，可以开启补充缺失模型；只下载当前环境需要的权重，不下载全量。\n补充缺失模型 = False #@param {type:\"boolean\"}\n安装图片模型 = True #@param {type:\"boolean\"}\n安装提示词改写模型 = True #@param {type:\"boolean\"}\n\nimport sys, os, json, subprocess, socket\nfrom pathlib import Path\n模型准备完成 = False\nif 'APP' not in globals() or not APP.is_dir():\n    raise RuntimeError('请先运行第①步安装推理环境。')\n# Updating links while ComfyUI has an open workflow is unsafe.\nfor 端口 in (8188, 8189, 8190):\n    with socket.socket() as 检查:\n        检查.settimeout(0.5)\n        if 检查.connect_ex(('127.0.0.1', 端口)) == 0:\n            raise RuntimeError('已有推理服务运行。请先停止生成任务并关闭工作台，或换一个新运行环境后再运行第②步。')\nif not 使用云盘缓存:\n    raise RuntimeError('本版本使用谷歌云盘模型仓库，请启用「使用云盘缓存」。')\nfrom google.colab import drive\ndrive.mount('/content/drive')\n云盘模型目录 = Path('/content/drive/MyDrive/H3_models')\n云盘模型目录.mkdir(parents=True, exist_ok=True)\n\n# Use the installed inference interpreter, not a potentially stale notebook torch import.\n显卡信息 = json.loads(subprocess.check_output([sys.executable, '-c',\n    'import json, torch; print(json.dumps({\"cap\":torch.cuda.get_device_capability(0),\"vram\":torch.cuda.get_device_properties(0).total_memory/2**30}))'], text=True))\n是否Blackwell = 显卡信息['cap'][0] >= 10\n显存GiB = 显卡信息['vram']\n可用内存GiB = int(next(line for line in Path('/proc/meminfo').read_text().splitlines() if line.startswith('MemAvailable:')).split()[1]) / 2**20\nsys.path.insert(0, str(APP))\nimport importlib, quality_profile\nimportlib.reload(quality_profile)\n可用生产模式 = list(quality_profile.supported_modes(显存GiB, 可用内存GiB))\n默认生产模式 = 可用生产模式[0]\n模式名称 = {\"quality\": \"极致画质\", \"balanced\": \"高质量生产\", \"speed\": \"高速生产\", \"classic\": \"低显存兼容\"}\nprint(f'显存 {显存GiB:.1f} GiB；可用内存 {可用内存GiB:.1f} GiB')\nprint('本次运行可用：' + '、'.join(模式名称[mode] for mode in 可用生产模式))\nprint('只挂载当前可用模型；不提前复制权重，不加载显存。')\n脚本 = (\n    'import json,sys; from colab_models import prepare_runtime_models; '\n    'prepare_runtime_models(sys.argv[1],sys.argv[2],sys.argv[3]==\"1\",json.loads(sys.argv[4]),'\n    'include_image=sys.argv[5]==\"1\",include_rewriter=sys.argv[6]==\"1\",'\n    'prefer_local=sys.argv[7]==\"1\",download_missing=sys.argv[8]==\"1\",'\n    'guides_dir=sys.argv[9])'\n)\n环境变量 = dict(os.environ, HF_HUB_DISABLE_XET='0',\n               HF_HUB_ETAG_TIMEOUT='30', HF_HUB_DOWNLOAD_TIMEOUT='120')\n# 使用官方 Xet 默认参数；下载器保留旧版缓存目录以便复用。\nfor 参数 in ('HF_XET_CHUNK_CACHE_SIZE_BYTES', 'HF_XET_HIGH_PERFORMANCE',\n             'HF_XET_RECONSTRUCT_WRITE_SEQUENTIALLY'):\n    环境变量.pop(参数, None)\nsubprocess.run([sys.executable, '-u', '-c', 脚本, str(COMFY), str(云盘模型目录),\n                '1' if 是否Blackwell else '0', json.dumps(可用生产模式),\n                '1' if 安装图片模型 else '0', '1' if 安装提示词改写模型 else '0',\n                '1' if 模型存储方式 in ('智能按需缓存', '智能本地加速') else '0',\n                '1' if 补充缺失模型 else '0', str(APP / 'guides')], cwd=str(APP), env=环境变量, check=True)\n模型准备完成 = True\nprint('✅ 模型已挂载。运行第③步，网页选择模式即可生成。')\n"),
    code("#@title ③ 启动智能生产工作台 { display-mode: \"form\" }\n# 执行后下面会出现一个连结；顯示成 localhost 也没关系，直接点它就会开新分頁。\n# 优先使用与 Colab 相同 Google 账号的浏览器个人资料；运行平台允许外部隧道时，可使用第③-b步备用入口。\n#@markdown **作品存到雲端硬碟**：素材库、文件夹、生成的视频、生成紀錄都放在「我的雲端硬碟/H3Toybox」，\n#@markdown 斷线或不小心关掉执行階段，重开后再跑一次 ①②③ 东西都还在。第一次会跳出授權視窗，按同意即可。\n作品保存到云盘 = True  #@param {type:\"boolean\"}\n#@markdown API 密钥也存到雲端硬碟（下次不用重贴；但雲端硬碟里会有一份密钥档）\n密钥保存到云盘 = False  #@param {type:\"boolean\"}\nimport subprocess, time, urllib.request, json, sys, os, shutil\nif not globals().get('模型准备完成'):\n    raise RuntimeError('请先完整运行第②步，准备当前环境的模型。')\ndef wait_http(url, name, log, tries=180):\n    for i in range(tries):\n        try:\n            urllib.request.urlopen(url, timeout=2); print(name, '已启动'); return\n        except Exception:\n            time.sleep(2)\n    print(open(log, encoding='utf-8', errors='ignore').read()[-3000:])\n    raise RuntimeError(name + ' 没有启动成功，看上面的紀錄')\n\nfor proc in ('toybox', 'server'):\n    if proc in globals() and globals()[proc].poll() is None:\n        globals()[proc].terminate(); globals()[proc].wait()\n# 作品放哪里：雲端硬碟（授權成功）或这台执行階段的暫存空间\nDATA = Path('/content/h3toybox_data')\nif 作品保存到云盘:\n    try:\n        from google.colab import drive\n        drive.mount('/content/drive')\n        DATA = Path('/content/drive/MyDrive/H3Toybox')\n    except Exception as e:\n        raise RuntimeError('谷歌云盘挂载失败，未启动工作台。请授权后重试，避免作品丢失。') from e\nDATA.mkdir(parents=True, exist_ok=True)\n# ComfyUI 的输出文件夹直接设在 DATA/output。不能用连结把 output/H3Toybox 接过去：\n# ComfyUI 存档与 /view 都会解开连结检查真实位置，指到 output 外面就報\n# 「Saving image outside the output folder is not allowed」。\noutput_root = DATA / 'output'\nvideos, out_dir = output_root / 'H3Toybox', COMFY / 'output' / 'H3Toybox'\nvideos.mkdir(parents=True, exist_ok=True)\n# 旧版留下的东西搬过来，以前生成的视频才看得到：DATA/videos、旧连结指向的文件夹、机器上的 output/H3Toybox\nold_dirs = [DATA / 'videos']\nif out_dir.is_symlink():\n    old_dirs.append(out_dir.resolve())\n    out_dir.unlink()\nelif out_dir.is_dir():\n    old_dirs.append(out_dir)\nfor old in old_dirs:\n    if old.is_dir() and old.resolve() != videos.resolve():\n        for f in old.iterdir():\n            if f.is_file() and not (videos / f.name).exists():\n                shutil.move(str(f), str(videos / f.name))\n# ComfyUI 只当引擎：只聽 127.0.0.1，不对外开介面\nserver = subprocess.Popen([sys.executable, 'main.py', '--listen', '127.0.0.1', '--port', '8188',\n                           '--output-directory', str(output_root)],\n                          cwd=str(COMFY), stdout=open('/content/comfyui.log', 'w'), stderr=subprocess.STDOUT)\nwait_http('http://127.0.0.1:8188/system_stats', 'ComfyUI', '/content/comfyui.log')\nprint('🎬 视频写到：', videos)\n# H3 Toybox 的 Colab 设定（保留使用者在网頁设定頁改过的内容，只覆写这台机器的路徑）\n(COMFY / 'input').mkdir(exist_ok=True)\ncfg_path = DATA / 'config.json'\ncfg = json.loads(cfg_path.read_text(encoding='utf-8')) if cfg_path.exists() else {}\ncfg.update({\n    'comfy_url': 'http://127.0.0.1:8188',\n    'comfy_input_dir': str(COMFY / 'input'),\n    'skills_dir': '/content/t8-enhancer/directional_skills',\n    'video_profile': 默认生产模式,\n    'free_after_rewrite': True,   # Colab 记憶体比较小：改写完就把 9B 模型卸载\n})\ncfg.pop('guides', None)\n# 🖼 图片分頁：Colab 用 P-H3-Image（掛在 PRISM 上）；有没有装，看档案是不是真的在\nPH3 = ('diffusion_models/Minimax-h3_Singularity_x_10Eros-Max_PRISM_int8.safetensors', 'loras/p-h3-image_lora_bf16.safetensors', 'text_encoders/p-h3-image_text_encoder_int8_convrot.safetensors',\n       'vae/p-h3-image_vae_int8_convrot.safetensors')\n# 🤖 短片 Agent：Colab 上没有本地大模型，预设改走 Gemini（密钥在网頁 ⚙ 设定填）\ncfg['agent'] = dict(cfg.get('agent') or {}, provider=(cfg.get('agent') or {}).get('provider', 'gemini'))\ncfg['image'] = dict(cfg.get('image') or {}, engine='ph3',\n                    installed=all((COMFY / 'models' / f).is_file() for f in PH3))\nprint('🖼 图片模型：', '已安装' if cfg['image']['installed'] else '未安装（第②步勾选安装图片模型）')\ncfg_path.write_text(json.dumps(cfg, ensure_ascii=False, indent=1), encoding='utf-8')\nsecrets = DATA / 'secrets.json' if 密钥保存到云盘 else Path('/content/h3toybox_secrets.json')\ntoybox = subprocess.Popen([sys.executable, 'server.py'], cwd=str(APP),\n                          env=dict(os.environ, H3TOYBOX_PORT='8190', H3TOYBOX_DATA=str(DATA), H3TOYBOX_SECRETS=str(secrets),\n                                   H3TOYBOX_ADAPTIVE='1', H3TOYBOX_VIDEO_PROFILE=默认生产模式,\n                                   H3TOYBOX_AVAILABLE_PROFILES=json.dumps(可用生产模式),\n                                   H3TOYBOX_BLACKWELL='1' if 是否Blackwell else '0',\n                                   H3TOYBOX_MODEL_DRIVE=str(云盘模型目录),\n                                   H3TOYBOX_SMART_LOCAL_CACHE='1' if 模型存储方式 in ('智能按需缓存', '智能本地加速') else '0',\n                                   H3TOYBOX_COMFY_DIR=str(COMFY), H3TOYBOX_OUTPUT_DIR=str(output_root)),\n                          stdout=open('/content/toybox.log', 'w'), stderr=subprocess.STDOUT)\nwait_http('http://127.0.0.1:8190/api/config', 'H3 Toybox', '/content/toybox.log', tries=30)\nprint('📁 作品存放位置：', DATA)\nfrom google.colab import output\noutput.serve_kernel_port_as_window(8190, anchor_text='🧸 打开 H3 Toybox')\n"),
    code("#@title ③-b（备用）使用 Cloudflare 网址打开 H3 Toybox { display-mode: \"form\" }\n#@markdown 仅在运行平台允许外部隧道时使用；网址没有密码，请勿分享，否则他人可能访问素材、任务和 GPU。\nimport subprocess, re, time\nfrom pathlib import Path\nif not Path('/content/cloudflared').exists():\n    subprocess.run(['wget', '-q', '-O', '/content/cloudflared',\n                    'https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64'], check=True)\n    subprocess.run(['chmod', '+x', '/content/cloudflared'], check=True)\n# 将隧道日志写入文件，避免管道缓冲区占满。\nif 'tun' in globals() and tun.poll() is None:\n    tun.terminate(); tun.wait()\nopen('/content/cloudflared.log', 'w').close()\ntun = subprocess.Popen(['/content/cloudflared', 'tunnel', '--no-autoupdate', '--url', 'http://127.0.0.1:8190'],\n                       stdout=open('/content/cloudflared.log', 'a'), stderr=subprocess.STDOUT)\nurl = None\nfor i in range(60):\n    time.sleep(1)\n    m = re.search(r'https://[a-z0-9-]+\\.trycloudflare\\.com', open('/content/cloudflared.log').read())\n    if m:\n        url = m.group(0); break\nprint('👉 H3 Toybox：', url or '（未获取网址，请检查 /content/cloudflared.log）')\n"),
    code("#@title 🔍 出问题时跑这格：看 GPU、ComfyUI 与 H3 Toybox 的紀錄\nimport subprocess\nprint(subprocess.run(['nvidia-smi'], capture_output=True, text=True).stdout)\nprint(subprocess.run(['free', '-g'], capture_output=True, text=True).stdout)\nlog = open('/content/comfyui.log', encoding='utf-8', errors='ignore').read()\nkeys = ('error', 'Error', 'Traceback', 'out of memory', 'SelfLift timing] high_resolution total', 'Prompt executed', 'IMPORT FAILED')\nprint('\\n'.join(l for l in log.splitlines() if any(k in l for k in keys))[-4000:])\nprint('---- H3 Toybox ----')\nprint(open('/content/toybox.log', encoding='utf-8', errors='ignore').read()[-2000:])\n"),
]

MODEL_DOWNLOAD = [
    md("# H3 Toybox｜模型云盘预下载\n\n这个笔记本**只下载模型，不安装 ComfyUI，不启动推理，不需要 GPU**。CPU、L4 或其他运行环境均可使用。默认预下载所有三种生产模式（含 Blackwell 和非 Blackwell 对应权重）、低显存兼容模式、图片生成模型和提示词改写模型。\n\n所有权重最终保存到 `MyDrive/H3_models`。默认智能加速：有足够空间时先下载到本地，然后归档到云盘；一边归档一边下载下一份。磁盘不足时直接写云盘。重复运行时复用已完成文件；下载中断后可继续。已存在的模型不会自动删除。云盘配额必须足够，具体总量由程序根据远端实际文件大小计算。\n\n下载完成后，可以关闭这个运行环境。切换到 G4 或其他可用显卡后，打开 [H3 Toybox 智能生产工作台](https://colab.research.google.com/github/fxwl/minimax-h3-colab/blob/quality-colab/H3_Toybox.ipynb)，执行①②③。第②步默认只挂载已缓存模型；在网页选择生产模式后才由推理引擎加载对应权重。\n\n如遇 Hugging Face 访问限制，请在 Colab 左侧「密钥」中添加只读 `HF_TOKEN` 并授权给此笔记本。请遵守模型和运行平台的使用条款。\n\n超过 50GB 的文件使用 Hugging Face Xet 下载；失败时会显示具体模型和原始异常，并保存本地诊断日志 `/content/h3_model_download.log`。请勿公开含有凭据或签名下载地址的日志。\n\n## 下载速度\n\n默认「智能加速」沿用上游单文件下载机制：一次只向 Hugging Face 下载一个文件，使用 Xet 默认内部数据块并行。云盘归档由独立线程处理，保持单路写入，不占用下载线程，并预留 12 GiB 本地磁盘。确认归档大小后删除下载器创建的本地权重副本；原有文件和云盘完整模型不会删除。Xet 使用官方默认下载参数，不强制修改数据块并行、重建方式和高性能设置，下载器显示总进度、每个活动文件的真实字节进度、实时速度、预计剩余时间及云盘归档状态。若想完全不使用本地模型暂存，选择「直接写入云盘」。旧下载的云盘暂存文件优先继续，避免无故从头下载；Xet 是否能精确续传取决于客户端及原下载状态。\n\n进度面板区分已准备的权重字节（包括本地下载完成的模型）和已校验归档的云盘文件。Xet 采用文件重建字节数，网络压缩字节数不作为模型完成进度；速度可能阶段性停顿，预计时间仅供参考。\n\n## 重启恢复与自动清理\n\n每次启动先扫描正式模型、已知旧下载目录和重复副本，恢复归档清单，再下载缺失的模型。默认开启去重：完整重复副本按 SHA-256 核对后删除；已确认归档的模型所对应的残留断点文件也会清理。尚未归档的模型、内容不同的文件、其他个人文件均保留。旧 ComfyUI 模型文件如与云盘内容完全相同，会改为指向云盘的链接，不保留第二份权重。核对大文件时需要读取数据，可能耗费一些时间。\n\n归档完成后先写入、同步并核对文件大小，再保存清单并释放下载器本地副本。默认在整轮任务完成、报错或手动停止且下载子进程退出后调用 Colab 云盘同步并卸载，避免直接重置运行环境导致尚未同步的文件丢失。挂载文件系统的写入成功并非独立的 Google Drive 服务端校验，只有最终同步成功才显示本轮全部完成。请勿在其他下载任务或推理任务运行期间执行去重。\n"),
    code("#@title ① 将全部模型预下载到谷歌云盘（无需 GPU） { display-mode: \"form\" }\n#@markdown 不检查 GPU，不安装推理环境，包含所有视频生产模式及低显存兼容配方。\n#@markdown 生图和改写模型默认一并下载；全部最终存入云盘。\n#@markdown 智能加速：原生 Xet 单文件高速下载，独立归档线程同时保存上一份模型；磁盘不足自动等待或直接写入云盘。\n下载方式 = \"智能加速\" #@param [\"智能加速\", \"直接写入云盘\"]\n安装图片模型 = True #@param {type:\"boolean\"}\n安装提示词改写模型 = True #@param {type:\"boolean\"}\n#@markdown 启动时核对并清理已归档模型的重复副本，保留未完成且尚未归档的文件。请先停止旧下载及推理任务。\n自动恢复并去重 = True #@param {type:\"boolean\"}\n#@markdown 完成或手动停止下载后，主动同步谷歌云盘并卸载；需要继续使用云盘时可重新挂载。\n完成后同步云盘 = True #@param {type:\"boolean\"}\nimport os, sys, subprocess\nfrom pathlib import Path\nfrom google.colab import drive, userdata\n\ndrive.mount('/content/drive')\n云盘模型目录 = Path('/content/drive/MyDrive/H3_models')\n云盘模型目录.mkdir(parents=True, exist_ok=True)\nAPP_REPO = 'https://github.com/fxwl/minimax-h3-colab.git'\nAPP_BRANCH = 'quality-colab'\n代码目录 = Path('/content/h3toybox_model_tools')\nif 代码目录.exists():\n    subprocess.run(['git', '-C', str(代码目录), 'fetch', '--depth', '1', 'origin', APP_BRANCH], check=True)\n    subprocess.run(['git', '-C', str(代码目录), 'checkout', '--detach', 'FETCH_HEAD'], check=True)\nelse:\n    subprocess.run(['git', 'clone', '--depth', '1', '--branch', APP_BRANCH, APP_REPO, str(代码目录)], check=True)\nsubprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '-U', 'huggingface_hub', 'hf_xet'], check=True)\n环境变量 = dict(os.environ, HF_HUB_DISABLE_XET='0',\n               HF_HUB_ETAG_TIMEOUT='30', HF_HUB_DOWNLOAD_TIMEOUT='120')\n# 使用官方 Xet 默认参数；下载器保留旧版缓存目录以便复用。\nfor 参数 in ('HF_XET_CHUNK_CACHE_SIZE_BYTES', 'HF_XET_HIGH_PERFORMANCE',\n             'HF_XET_RECONSTRUCT_WRITE_SEQUENTIALLY'):\n    环境变量.pop(参数, None)\ntry:\n    环境变量['HF_TOKEN'] = userdata.get('HF_TOKEN')\n    print('已读取 HF_TOKEN（不显示密钥内容）')\nexcept Exception:\n    print('未配置 HF_TOKEN，将尝试匿名下载。')\n# 在独立进程中启用原生 Xet，文件按顺序下载，云盘归档独立执行。\n脚本 = (\n    'import sys; from colab_models import prefetch_cache; '\n    'prefetch_cache(sys.argv[1], include_image=sys.argv[2]==\"1\", '\n    'include_rewriter=sys.argv[3]==\"1\", local_models=\"/content/ComfyUI/models\", '\n    'accelerate=sys.argv[4]==\"1\", show_progress=True, '\n    'cleanup_duplicates=sys.argv[5]==\"1\", legacy_local_dir=\"/content/hf\")'\n)\n# 合并输出，保存实际错误；不再只显示 CalledProcessError。\nfrom collections import deque\nfrom html import escape\nfrom IPython.display import HTML, display\nimport json\n\ndef 容量(n):\n    return f'{n/2**30:.2f} GiB'\n\ndef 剩余时间(n):\n    if n is None:\n        return '计算中'\n    return f'{n//3600}小时 {n%3600//60}分 {n%60}秒' if n >= 3600 else f'{n//60}分 {n%60}秒'\n\ndef 进度条(n, total, color):\n    p = max(0, min(100, 100*n/total)) if total else 0\n    return ('<div style=\"height:9px;border-radius:5px;background:#dedede;overflow:hidden\">'\n            f'<div style=\"height:9px;width:{p:.2f}%;background:{color}\"></div></div>')\n\ndef 渲染进度(data):\n    total = data['total']\n    completed = data['completed']\n    prepared = data['prepared']\n    stored = data['stored']\n    active = [r for r in data['rows'] if r['stage'] not in ('queued','cached','complete')]\n    remaining = sum(r['stage']=='queued' for r in data['rows'])\n    labels = {'downloading':'下载 / 重建','waiting_archive':'等待归档','archiving':'写入云盘',\n              'waiting_drive':'等待云盘','verifying':'校验','error':'失败'}\n    html = ['<div style=\"font:14px system-ui;max-width:900px;padding:14px;border:1px solid #9995;border-radius:10px\">',\n            f'<strong>模型下载进度 · {completed}/{data[\"count\"]} 个文件已归档</strong>',\n            f'<div style=\"margin-top:10px\">已准备权重：{容量(prepared)} / {容量(total)}（{100*prepared/max(1,total):.1f}%）</div>',\n            进度条(prepared,total,'#4285f4'),\n            f'<div style=\"margin-top:9px\">已归档至云盘：{容量(stored)} / {容量(total)}（{100*stored/max(1,total):.1f}%）</div>',\n            进度条(stored,total,'#34a853'),\n            f'<div style=\"margin:8px 0\">活动任务 {len(active)} · 排队 {remaining} · 已运行 {剩余时间(data[\"elapsed\"])}</div>']\n    resources = data.get('resources', {})\n    if resources:\n        html.append(\n            f'<div style=\"margin:8px 0;padding:8px;border-radius:6px;background:#8881\">'\n            f'下载线程：{resources.get(\"downloading\",0)}/{resources.get(\"download_limit\",1)}'\n            f' · 云盘归档：{resources.get(\"archive_jobs\",0)} 个（单路执行）'\n            f'<div style=\"margin-top:5px\">可用内存：{容量(resources.get(\"available_ram\",0))} / {容量(resources.get(\"total_ram\",0))}'\n            f' · 本地剩余：{容量(resources.get(\"free_disk\",0))}'\n            f' · 下载预留：{容量(resources.get(\"reserved_disk\",0))}</div>'\n            f'<div style=\"margin-top:5px\">下载策略：原生 Xet 单文件并行分块 · 云盘归档独立执行</div>'\n            f'<div>累计清理重复与本地暂存：{容量(resources.get(\"cleaned_bytes\",0))}</div></div>')\n    for row in active:\n        stage = row['stage']\n        value = row['archive'] if stage == 'archiving' else row['done']\n        rate = row['rate']\n        html.extend([\n            '<div style=\"border-top:1px solid #9994;padding-top:10px;margin-top:10px\">',\n            f'<div style=\"overflow-wrap:anywhere;font-weight:600\">{escape(row[\"name\"])}</div>',\n            f'<div>{labels.get(stage,escape(stage))} · {容量(value)} / {容量(row[\"size\"])} · {rate/1e6:.1f} MB/s · 剩余 {剩余时间(row[\"eta\"])}</div>',\n            进度条(value,row['size'],'#34a853' if stage=='archiving' else '#4285f4'),\n            '</div>'])\n    if not active and completed == data['count']:\n        html.append('<div style=\"margin-top:10px;color:#16803c;font-weight:600\">全部模型已就绪</div>')\n    return HTML(''.join(html)+'</div>')\n\n进度面板 = display(HTML('<strong>正在检查模型清单，请稍候…</strong>'), display_id=True)\n下载日志 = Path('/content/h3_model_download.log')\n最近日志 = deque(maxlen=35)\ndef 同步已归档文件():\n    print('正在同步并卸载谷歌云盘，请不要重置运行环境…', flush=True)\n    drive.flush_and_unmount()\n\ntry:\n    with 下载日志.open('w', encoding='utf-8') as 日志:\n        with subprocess.Popen([sys.executable, '-u', '-c', 脚本, str(云盘模型目录),\n                               '1' if 安装图片模型 else '0', '1' if 安装提示词改写模型 else '0',\n                               '1' if 下载方式 == '智能加速' else '0',\n                               '1' if 自动恢复并去重 else '0'],\n                              cwd=str(代码目录 / 'toybox'), env=环境变量,\n                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT,\n                              text=True, errors='replace', bufsize=1) as 下载进程:\n            try:\n                for 行 in 下载进程.stdout:\n                    if 行.startswith('@@H3_PROGRESS@@'):\n                        try:\n                            进度面板.update(渲染进度(json.loads(行[len('@@H3_PROGRESS@@'):])))\n                            continue\n                        except (ValueError, KeyError, TypeError):\n                            pass\n                    print(行, end='', flush=True)\n                    日志.write(行)\n                    日志.flush()\n                    最近日志.append(行)\n            except BaseException:\n                if 下载进程.poll() is None:\n                    下载进程.terminate()\n                    try:\n                        下载进程.wait(timeout=15)\n                    except subprocess.TimeoutExpired:\n                        下载进程.kill()\n                        下载进程.wait()\n                raise\n            返回码 = 下载进程.wait()\nexcept KeyboardInterrupt:\n    print('下载已停止。保留尚未归档的本地暂存和断点文件。', flush=True)\n    if 完成后同步云盘:\n        try:\n            同步已归档文件()\n            print('已同步当前云盘文件；重新运行会先恢复归档记录。')\n        except Exception as 同步错误:\n            print(f'云盘同步失败：{同步错误}。不要重置运行环境，请手动重试同步。')\n    raise\nif 返回码 != 0:\n    if 完成后同步云盘:\n        try:\n            同步已归档文件()\n        except Exception as 同步错误:\n            print(f'云盘同步失败：{同步错误}。不要重置运行环境，请手动重试同步。')\n    print('\\n下载失败，最近日志：\\n' + ''.join(最近日志), flush=True)\n    raise RuntimeError(f'模型预下载失败（退出码 {返回码}）。请查看上方具体错误；完整日志：{下载日志}。已完成模型保留，无需清空云盘。')\nif 完成后同步云盘:\n    同步已归档文件()\n    print('✅ 模型已归档，云盘同步完成。现在可以关闭运行环境。')\nelse:\n    print('✅ 模型已归档。请手动确认云盘同步完成后，再关闭运行环境。')\n"),
]

NOTEBOOKS = {
    'H3_Digital_Human.ipynb': cells,
    'H3_Basic_ComfyUI.ipynb': [HEAD_BASIC, cells[1], C2_BASIC, C3_BASIC, cells[4], cells[5], cells[9]],
    'H3_Toybox.ipynb': TOYBOX,
    'H3_Model_Download.ipynb': MODEL_DOWNLOAD,
}
for fname, cs in NOTEBOOKS.items():
    nb = {'cells': cs,
          'metadata': {'accelerator': 'GPU', 'colab': {'provenance': [], 'gpuType': 'G4' if fname == 'H3_Toybox.ipynb' else 'L4'},
                       'kernelspec': {'name': 'python3', 'display_name': 'Python 3'}},
          'nbformat': 4, 'nbformat_minor': 0}
    if fname == 'H3_Model_Download.ipynb':
        nb['metadata'].pop('accelerator', None)
        nb['metadata']['colab'].pop('gpuType', None)
    io.open(fname, 'w', encoding='utf-8', newline='\n').write(json.dumps(nb, ensure_ascii=False, indent=1) + '\n')
    # 自檢：每個 code cell 都要能編譯
    for i, c in enumerate(cs):
        if c['cell_type'] == 'code':
            compile(c['source'], f'{fname}:cell{i}', 'exec')
    print('ok', fname, 'cells =', len(cs))
