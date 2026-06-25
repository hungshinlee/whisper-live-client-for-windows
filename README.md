# Whisper Live Client for Windows

專為 Windows + NVIDIA GPU 設計的即時語音轉文字工具。使用 [faster-whisper](https://github.com/SYSTRAN/faster-whisper)（CTranslate2 後端）讓 Whisper 模型在本地 CUDA GPU 上執行，搭配 Silero VAD 偵測語音段落，完全離線、延遲極低。支援轉錄與翻譯成英文，辨識結果自動轉換為臺灣繁體中文，並提供可浮在全螢幕上方的即時字幕視窗。

![Windows](https://img.shields.io/badge/Windows-11-0078D4?logo=windows&logoColor=white)
![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![CUDA](https://img.shields.io/badge/NVIDIA-CUDA-76B900?logo=nvidia&logoColor=white)
![License](https://img.shields.io/badge/license-MIT-22c55e)

---

## 目錄

- [功能特色](#功能特色)
- [系統需求](#系統需求)
- [快速開始](#快速開始)
- [參數說明](#參數說明)
- [自動簡繁轉換](#自動簡繁轉換)
- [浮動字幕視窗](#浮動字幕視窗)
- [模型選擇建議](#模型選擇建議)
- [轉換自訂模型](#轉換自訂模型)
- [疑難排解](#疑難排解)
- [目錄結構](#目錄結構)
- [授權](#授權)

---

## 功能特色

- 即時語音轉文字（Transcribe）
- 即時語音翻譯成英文（Translate）
- **NVIDIA CUDA GPU 加速**（faster-whisper + CTranslate2）
- **自動轉換成臺灣繁體中文**（使用內建模型時）
- 支援 HuggingFace 上的任何 Whisper 模型
- **浮動字幕視窗** — 適用於全螢幕簡報（PowerPoint、Google Slides 等）
- **多螢幕支援** — 可指定字幕顯示在哪個螢幕

---

## 系統需求

- Windows 11
- NVIDIA GPU（本機配置：RTX 5050 8GB VRAM）
- NVIDIA 顯示驅動程式 ≥ 525.x（支援 CUDA 12.x）
- CUDA Toolkit **12.x**（12.9 推薦）+ cuDNN 9（見[安裝步驟](#1-安裝-cuda-toolkit--cudnn)；官方下載頁已更新至 13.x，請從[封存頁](https://developer.nvidia.com/cuda-toolkit-archive)下載 12.x）
- Python 3.10+
- [uv](https://github.com/astral-sh/uv) 套件管理工具

---

## 快速開始

> 所有指令請在 **Windows Terminal**（Win + X → 終端機）的 PowerShell 分頁中執行。
> 避免使用舊版「命令提示字元」（cmd），否則彩色輸出無法正常顯示。

### 1. 安裝 CUDA Toolkit + cuDNN

faster-whisper 需要 cuBLAS 和 cuDNN，兩者都包含在 CUDA Toolkit 內。

1. 前往 [CUDA Toolkit 封存頁](https://developer.nvidia.com/cuda-toolkit-archive) 下載 **CUDA 12.9**（或其他 12.x）並安裝
   > NVIDIA 官方下載頁目前提供的是 CUDA 13.x，但 faster-whisper 底層的 CTranslate2 尚未支援 CUDA 13，請務必使用 **12.x**。
2. 前往 [NVIDIA cuDNN](https://developer.nvidia.com/cudnn-downloads) 下載 **cuDNN 9.x for CUDA 12.x** 並安裝

安裝完成後重新開啟 Terminal，確認 CUDA Toolkit 版本：

```powershell
nvcc --version
```

應顯示 `release 12.x`。（`nvidia-smi` 右上角顯示的是驅動支援的最高版本，不代表已安裝的 Toolkit 版本，可忽略。）

### 2. 安裝 Python

```powershell
winget install Python.Python.3.12
```

安裝完後重新開啟 Terminal，確認：

```powershell
python --version
```

### 3. 安裝 Git

```powershell
winget install Git.Git
```

安裝完後重新開啟 Terminal。

### 4. 安裝 uv

```powershell
powershell -c "irm https://astral.sh/uv/install.ps1 | iex"
```

安裝完後重新開啟 Terminal，確認：

```powershell
uv --version
```

> 若仍顯示「找不到指令」，手動加入 PATH 後再試：
> ```powershell
> $env:PATH += ";$env:USERPROFILE\.local\bin"
> ```

### 5. 下載專案

選一個你想放專案的目錄（例如 `Documents`）：

```powershell
cd "$env:USERPROFILE\Documents"
git clone https://github.com/hungshinlee/whisper-live-client-for-windows.git
cd whisper-live-client-for-windows
```

clone 完會在當前目錄下建立 `whisper-live-client-for-windows` 資料夾。**後續所有指令都要在這個資料夾內執行。**

### 6. 安裝相依套件

`pysilero-vad` 需要 C/C++ 編譯工具才能建置，請先執行（約需幾分鐘）：

```powershell
winget install Microsoft.VisualStudio.2022.BuildTools --override "--wait --quiet --add ProductLang En-us --add Microsoft.VisualStudio.Workload.VCTools --includeRecommended"
```

安裝完後重新開啟 Terminal，回到專案目錄，再安裝相依套件：

```powershell
cd "$env:USERPROFILE\Documents\whisper-live-client-for-windows"
uv venv
uv pip install faster-whisper pyaudio numpy pysilero-vad opencc-python-reimplemented pywin32 screeninfo
```

> **PyAudio 安裝失敗？** 先安裝 Visual C++ 執行環境再重試：
> ```powershell
> winget install Microsoft.VCRedist.2015+.x64
> uv pip install pyaudio
> ```

安裝完成後，確認 CUDA 與 cuDNN 正常：

```powershell
uv run python -c "from ctranslate2 import get_cuda_device_count; print('CUDA devices:', get_cuda_device_count())"
```

回傳 `CUDA devices: 1`（或以上）即表示一切正常。若回傳 `0` 或報錯，請見[疑難排解 - CUDA 找不到](#cuda-找不到--無法使用-gpu)。

### 7. 開始使用

```powershell
# 最簡單：直接執行（預設模型 large-v3，首次自動下載約 3 GB）
uv run python realtime.py

# 翻譯成英文
uv run python realtime.py --task translate

# 指定辨識語言為中文（提高準確度）
uv run python realtime.py --language zh

# 使用較小的模型（約 1.5 GB，速度更快）
uv run python realtime.py --model medium

# 列出可用模型
uv run python realtime.py --list
```

---

## 參數說明

### 基本參數

| 參數 | 簡寫 | 說明 | 預設值 |
|------|------|------|--------|
| `--model` | `-m` | 模型名稱（如 `large-v3`、`medium`）或本地模型目錄名稱 | `large-v3` |
| `--task` | `-t` | `transcribe`（轉錄）或 `translate`（翻譯成英文） | `transcribe` |
| `--language` | `-l` | 語言代碼（`zh`、`en`、`ja`…），不指定則自動偵測 | 自動偵測 |
| `--list` | | 列出可用的本地模型 | |
| `--device` | | `cuda` 或 `cpu` | `cuda` |
| `--compute-type` | | `float16`、`int8_float16`、`int8`、`float32` | `float16` |

### VAD 參數（語音活動偵測）

| 參數 | 說明 | 預設值 |
|------|------|--------|
| `--speech-threshold` | 語音偵測門檻（0.0–1.0），越高越嚴格 | `0.5` |
| `--silence-duration` | 語音結束後的靜音時長（秒） | `0.6` |
| `--min-speech-duration` | 最短語音長度（秒），太短會被忽略 | `0.2` |
| `--speech-pad-duration` | 語音前後的緩衝（秒），避免截斷開頭 | `0.1` |

### VAD 調整建議

| 情境 | 建議調整 |
|------|----------|
| 說話較快 | `--silence-duration 0.4` |
| 環境吵雜 | `--speech-threshold 0.6` |
| 短句被忽略 | `--min-speech-duration 0.1` |
| 開頭被截斷 | `--speech-pad-duration 0.2` |

```powershell
# 組合多個參數
uv run python realtime.py --silence-duration 0.4 --speech-threshold 0.6
```

---

## 自動簡繁轉換

使用內建模型（如 `large-v3`）時，辨識結果會自動轉換成**臺灣繁體中文**：

- 簡體字 → 繁體字（「开放」→「開放」）
- 大陸用語 → 臺灣用語（「鼠标」→「滑鼠」、「内存」→「記憶體」）

使用 [OpenCC](https://github.com/BYVoid/OpenCC) 的 `s2twp` 配置。使用本地轉換的自訂模型（如臺灣客語模型）時，不會進行簡繁轉換，以保留原始輸出。

---

## 浮動字幕視窗

適用於全螢幕簡報時顯示即時字幕，視窗始終顯示在最上層（包括全螢幕應用上方）。

```powershell
# 基本使用
uv run python subtitle/subtitle.py

# 翻譯成英文
uv run python subtitle/subtitle.py --task translate

# 使用較小的模型
uv run python subtitle/subtitle.py --model medium

# 顯示在延伸螢幕（外接螢幕，螢幕編號從 0 開始）
uv run python subtitle/subtitle.py --screen 1

# 調整 VAD 參數
uv run python subtitle/subtitle.py --silence-duration 0.4
```

**特色：**
- 可拖動調整位置
- 支援多行顯示，最新字幕在最下方
- 支援多螢幕（需安裝 `screeninfo`，已包含在預設安裝中）
- 使用 `pywin32` 強制最上層，可穿透全螢幕簡報視窗

### 自訂樣式

編輯 `subtitle/subtitle.py` 開頭的設定區塊：

```python
# 視窗設定
WINDOW_WIDTH_RATIO = 0.8      # 視窗寬度佔螢幕比例
WINDOW_BOTTOM_MARGIN = 60     # 距離螢幕底部的距離（px）
WINDOW_OPACITY = 0.85         # 透明度（0.0–1.0）

# 文字設定
FONT_SIZE = 32                # 字體大小（px）
FONT_NAME = "Microsoft JhengHei"  # 字體名稱（微軟正黑體）
MAX_LINES = 3                 # 顯示行數
TEXT_COLOR = "white"          # 文字顏色：white / yellow / cyan / #00ff00
```

| 需求 | 設定 |
|------|------|
| 字更大 | `FONT_SIZE = 48` |
| 字更小 | `FONT_SIZE = 24` |
| 顯示更多行 | `MAX_LINES = 5` |
| 只顯示一行 | `MAX_LINES = 1` |
| 視窗更窄 | `WINDOW_WIDTH_RATIO = 0.6` |
| 黃色字幕 | `TEXT_COLOR = "yellow"` |
| 更透明 | `WINDOW_OPACITY = 0.7` |

---

## 模型選擇建議

RTX 5050 8GB 顯示記憶體建議使用 `large-v3`（約佔 4 GB VRAM），效果最佳。

| 模型 | 下載大小 | VRAM 使用 | 支援翻譯 | 說明 |
|------|---------|----------|:--------:|------|
| `large-v3` | ~3 GB | ~4 GB | ✅ | 最高準確度，**RTX 推薦** |
| `large-v2` | ~3 GB | ~4 GB | ✅ | 同上，舊版 |
| `medium` | ~1.5 GB | ~2 GB | ✅ | 速度與準確度的平衡 |
| `small` | ~488 MB | ~1 GB | ✅ | 適合 VRAM 有限時 |
| `base` | ~145 MB | ~0.5 GB | ✅ | 很快，準確度較低 |
| `tiny` | ~75 MB | ~0.3 GB | ✅ | 最快，適合初次測試 |

### 計算精度選擇

| `--compute-type` | VRAM 使用 | 速度 | 說明 |
|-----------------|---------|------|------|
| `float16` | 基準 | 快 | RTX GPU 預設，推薦 |
| `int8_float16` | 較低 | 相近 | 節省 VRAM，幾乎不影響準確度 |
| `int8` | 最低 | 相近 | VRAM 嚴重不足時使用 |
| `float32` | 兩倍 | 較慢 | 準確度提升有限，一般不需要 |

---

## 轉換自訂模型

如需使用 HuggingFace 上的其他 Whisper 模型（如特定語言的微調模型），可以轉換為 CTranslate2 格式供 faster-whisper 使用。

```powershell
# 先安裝轉換工具（只需做一次）
uv pip install ctranslate2 transformers torch

# 轉換模型（從專案根目錄執行，--output-dir 指向 models/）
uv run python convert/convert.py formospeech/whisper-large-v2-taiwanese-hakka-v1

# 強制重新轉換（模型已存在時）
uv run python convert/convert.py formospeech/whisper-large-v2-taiwanese-hakka-v1 --force

# 使用 int8 量化（更省 VRAM）
uv run python convert/convert.py formospeech/whisper-large-v2-taiwanese-hakka-v1 --quantization int8
```

也可以在 convert/ 目錄內用批次檔執行：

```powershell
cd convert
convert.bat formospeech/whisper-large-v2-taiwanese-hakka-v1
cd ..
```

轉換後的模型會存在 `models/` 目錄下，目錄名稱加上 `-ct2` 後綴。

```powershell
# 確認模型已出現
uv run python realtime.py --list

# 使用轉換後的模型
uv run python realtime.py --model whisper-large-v2-taiwanese-hakka-v1-ct2
```

> 首次轉換需從 HuggingFace 下載原始模型，large 系列約 3 GB，請確認磁碟空間充足。

---

## 疑難排解

### 麥克風沒有反應

1. 設定 → 隱私權與安全性 → 麥克風 → **允許桌面應用程式存取麥克風** 開啟
2. 設定 → 系統 → 音效 → 輸入 → 確認選對麥克風

### CUDA 找不到 / 無法使用 GPU

```powershell
# 確認驅動正常
nvidia-smi
```

若輸出中看不到 CUDA Version，表示驅動過舊，請至 [NVIDIA 驅動程式下載](https://www.nvidia.com/zh-tw/drivers/) 更新。

確認 CUDA 與 cuDNN 安裝路徑已加入環境變數 `PATH`（CUDA Toolkit 安裝程式通常會自動加入）。

暫時改用 CPU 測試：

```powershell
uv run python realtime.py --device cpu --compute-type float32
```

### 確認 GPU 確實被使用

```powershell
# 執行程式後，另開一個 Terminal 視窗查看 GPU 使用率
nvidia-smi dmon -s u
```

或開啟工作管理員 → 效能 → GPU，應可看到使用率上升。

### pysilero-vad 安裝失敗（找不到 nmake / C++ 編譯器）

`pysilero-vad` 需要從原始碼編譯，安裝失敗通常是缺少 C/C++ 編譯工具。請安裝 Visual Studio Build Tools：

```powershell
winget install Microsoft.VisualStudio.2022.BuildTools --override "--wait --quiet --add ProductLang En-us --add Microsoft.VisualStudio.Workload.VCTools --includeRecommended"
```

安裝完後重新開啟 Terminal，再重新執行步驟 6 的 `uv pip install`。

### PyAudio 安裝失敗

現代版本的 PyAudio（0.2.14+）已內建 Windows 預編譯的 wheel，通常直接安裝即可：

```powershell
uv pip install pyaudio
```

若仍失敗，先確認已安裝 Visual C++ 執行環境：

```powershell
winget install Microsoft.VCRedist.2015+.x64
```

然後再試一次 `uv pip install pyaudio`。

若以上都失敗，改用 pipwin：

```powershell
uv pip install pipwin
uv run pipwin install pyaudio
```

### 輸出沒有顏色（顯示亂碼）

請使用 **Windows Terminal**（Win + X → 終端機），不要使用舊版「命令提示字元」。

Windows Terminal 在 Windows 11 已預設安裝，若找不到：

```powershell
winget install Microsoft.WindowsTerminal
```

### 辨識品質不佳

- 說話清晰、語速適中，減少背景噪音
- 嘗試使用更大的模型：`uv run python realtime.py --model large-v3`
- 明確指定語言：`uv run python realtime.py --language zh`

### VAD 偵測不準確

```powershell
# 環境吵雜（提高語音門檻）
uv run python realtime.py --speech-threshold 0.6

# 說話較快（縮短靜音等待）
uv run python realtime.py --silence-duration 0.4

# 短句被忽略（降低最短語音要求）
uv run python realtime.py --min-speech-duration 0.1
```

### `uv` 指令找不到

重新開啟 Terminal。若仍找不到，手動加入 PATH（僅當前會話有效）：

```powershell
$env:PATH += ";$env:USERPROFILE\.local\bin"
```

永久加入：系統 → 進階系統設定 → 環境變數 → 在 `Path` 中新增 `%USERPROFILE%\.local\bin`

---

## 目錄結構

```
whisper-live-client-for-windows/
├── realtime.py           # 即時語音辨識（主程式）
├── vad.py                # Silero VAD 模組
├── pyproject.toml        # 專案設定與依賴
├── convert/              # 模型轉換工具（HF Whisper -> CTranslate2）
│   ├── convert.bat       # Windows 批次檔（在 convert/ 目錄內執行）
│   ├── convert.py
│   └── pyproject.toml
├── models/               # 轉換後的本地模型（CTranslate2 格式）
│   └── <model-name>-ct2/
│       ├── model.bin
│       ├── config.json
│       └── vocabulary.json
└── subtitle/             # 浮動字幕視窗
    ├── subtitle.py
    └── pyproject.toml
```

---

## 授權

[MIT License](LICENSE)
