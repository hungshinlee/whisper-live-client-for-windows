"""
即時字幕浮動視窗 - Windows 版本
使用 tkinter + pywin32 確保在全螢幕簡報上方也能顯示

使用方式（從專案根目錄執行）:
  # 使用預設模型
  uv run python subtitle/subtitle.py

  # 指定模型
  uv run python subtitle/subtitle.py --model large-v3

  # 翻譯成英文
  uv run python subtitle/subtitle.py --task translate

  # 指定語言
  uv run python subtitle/subtitle.py --language zh

  # 顯示在第二個螢幕（延伸螢幕）
  uv run python subtitle/subtitle.py --screen 1

  # 列出可用模型
  uv run python subtitle/subtitle.py --list
"""
import argparse
import sys
import threading
import queue
import time
from collections import deque
import numpy as np
import pyaudio
import tkinter as tk
from pathlib import Path
from opencc import OpenCC
from faster_whisper import WhisperModel

# 加入父目錄到 path 以便 import vad
sys.path.insert(0, str(Path(__file__).parent.parent))
from vad import SileroVAD, VADConfig

# pywin32 讓視窗能蓋在 DirectX 全螢幕應用上方（可選）
try:
    import win32gui
    import win32con
    HAS_WIN32 = True
except ImportError:
    HAS_WIN32 = False

# ===========================================
# 視窗設定（可自行調整）
# ===========================================
WINDOW_WIDTH_RATIO = 0.8      # 視窗寬度佔螢幕比例 (0.0 ~ 1.0)
WINDOW_BOTTOM_MARGIN = 60     # 視窗距離螢幕底部的距離（像素）
WINDOW_OPACITY = 0.85         # 視窗透明度 (0.0 ~ 1.0)

# ===========================================
# 文字設定（可自行調整）
# ===========================================
FONT_SIZE = 32                # 字體大小（像素）
FONT_NAME = "Microsoft JhengHei"  # 微軟正黑體（支援繁體中文）
MAX_LINES = 3                 # 顯示行數（最新的文字在最下面）
LINE_HEIGHT = 1.4             # 行高倍率

# ===========================================
# 顏色設定（可自行調整）
# ===========================================
BACKGROUND_COLOR = "#1a1a1a"  # 深灰色背景
TEXT_COLOR = "white"          # white / yellow / #00ff00 / cyan

# ===========================================
# 錄音設定
# ===========================================
FORMAT = pyaudio.paInt16
CHANNELS = 1
RATE = 16000
CHUNK = 512  # Silero VAD 需要特定大小

# ===========================================
# 預設設定
# ===========================================
DEFAULT_MODEL = "large-v3"
MODELS_DIR = Path(__file__).parent.parent / "models"

# ===========================================
# 簡繁轉換（臺灣繁體）
# ===========================================
cc = OpenCC('s2twp')

# 全域狀態
running = True
model_path: str = ""
task: str = "transcribe"
language: str | None = None
vad_config: VADConfig | None = None
do_convert_tw: bool = False
screen_index: int = 0

# 全域模型快取
_model_instance: WhisperModel | None = None
_model_key: str | None = None


def get_model(path: str, device: str, compute_type: str) -> WhisperModel:
    global _model_instance, _model_key
    key = f"{path}|{device}|{compute_type}"
    if _model_instance is None or _model_key != key:
        _model_instance = WhisperModel(path, device=device, compute_type=compute_type)
        _model_key = key
    return _model_instance


def list_local_models() -> list[str]:
    if not MODELS_DIR.exists():
        return []
    models = []
    for path in MODELS_DIR.iterdir():
        if path.is_dir():
            if (path / "model.bin").exists() and (path / "config.json").exists():
                models.append(path.name)
    return sorted(models)


def resolve_model(model_name: str | None) -> tuple[str, bool]:
    if model_name is None:
        local_models = list_local_models()
        if local_models:
            return str(MODELS_DIR / local_models[0]), True
        return DEFAULT_MODEL, False

    model_p = MODELS_DIR / model_name
    if model_p.exists():
        return str(model_p), True

    if not model_name.endswith("-ct2"):
        model_p = MODELS_DIR / f"{model_name}-ct2"
        if model_p.exists():
            return str(model_p), True

    return model_name, False


def transcribe_audio(audio_data: bytes, device: str, compute_type: str) -> str:
    global model_path, task, language, do_convert_tw

    audio_np = np.frombuffer(audio_data, dtype=np.int16).astype(np.float32) / 32768.0
    whisper = get_model(model_path, device, compute_type)

    kwargs: dict = {"task": task, "beam_size": 5}
    if language:
        kwargs["language"] = language

    segments, _ = whisper.transcribe(audio_np, **kwargs)
    text = "".join(segment.text for segment in segments).strip()

    if do_convert_tw and text:
        text = cc.convert(text)

    return text


class SubtitleWindow:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.text_history: deque[str] = deque(maxlen=MAX_LINES)

        # 取得目標螢幕資訊
        screen_info = self._get_screen_info()
        screen_x, screen_y, screen_w, screen_h = screen_info

        window_w = int(screen_w * WINDOW_WIDTH_RATIO)
        line_px = int(FONT_SIZE * LINE_HEIGHT)
        window_h = line_px * MAX_LINES + 30  # 加上 padding

        x = screen_x + (screen_w - window_w) // 2
        y = screen_y + screen_h - window_h - WINDOW_BOTTOM_MARGIN

        root.overrideredirect(True)          # 無標題列
        root.wm_attributes("-topmost", True)  # 永遠在最上層
        root.wm_attributes("-alpha", WINDOW_OPACITY)
        root.configure(bg=BACKGROUND_COLOR)
        root.geometry(f"{window_w}x{window_h}+{x}+{y}")

        # 使用 win32gui 強制最上層（可穿透 DirectX 全螢幕）
        if HAS_WIN32:
            root.update_idletasks()
            hwnd = root.winfo_id()
            win32gui.SetWindowPos(
                hwnd, win32con.HWND_TOPMOST, 0, 0, 0, 0,
                win32con.SWP_NOMOVE | win32con.SWP_NOSIZE,
            )

        # 文字標籤
        self.label = tk.Label(
            root,
            text="[mic]  Waiting...",
            font=(FONT_NAME, FONT_SIZE, "bold"),
            fg=TEXT_COLOR,
            bg=BACKGROUND_COLOR,
            wraplength=window_w - 40,
            justify="center",
        )
        self.label.place(relx=0.5, rely=0.5, anchor="center")

        # 拖曳支援
        root.bind("<ButtonPress-1>", self._start_drag)
        root.bind("<B1-Motion>", self._do_drag)
        self.label.bind("<ButtonPress-1>", self._start_drag)
        self.label.bind("<B1-Motion>", self._do_drag)

        self._drag_x = 0
        self._drag_y = 0

    def _get_screen_info(self) -> tuple[int, int, int, int]:
        """返回目標螢幕的 (x, y, width, height)"""
        try:
            import ctypes
            # 列舉所有顯示器
            monitors = []

            def monitor_enum_proc(hmonitor, hdc, rect, data):
                monitors.append((rect.left, rect.top, rect.right - rect.left, rect.bottom - rect.top))
                return True

            MONITORENUMPROC = ctypes.WINFUNCTYPE(
                ctypes.c_bool,
                ctypes.c_ulong, ctypes.c_ulong,
                ctypes.POINTER(ctypes.c_long * 4), ctypes.c_double,
            )

            # 用 tkinter 取得螢幕列表（更簡單）
            self.root.update_idletasks()
        except Exception:
            pass

        # fallback: 使用 tkinter 螢幕資訊
        screen_w = self.root.winfo_screenwidth()
        screen_h = self.root.winfo_screenheight()

        if screen_index == 0:
            return 0, 0, screen_w, screen_h

        # 多螢幕：使用 screeninfo 套件（若已安裝）
        try:
            from screeninfo import get_monitors
            monitors = get_monitors()
            if screen_index < len(monitors):
                m = monitors[screen_index]
                return m.x, m.y, m.width, m.height
        except ImportError:
            pass

        # 無法取得多螢幕資訊，回傳主螢幕
        print(f"Warning: cannot get screen {screen_index} info, using primary screen.")
        return 0, 0, screen_w, screen_h

    def _start_drag(self, event: tk.Event):
        self._drag_x = event.x_root - self.root.winfo_x()
        self._drag_y = event.y_root - self.root.winfo_y()

    def _do_drag(self, event: tk.Event):
        x = event.x_root - self._drag_x
        y = event.y_root - self._drag_y
        self.root.geometry(f"+{x}+{y}")

    def add_text(self, text: str):
        """新增一行字幕並更新顯示"""
        self.text_history.append(text)
        combined = "\n".join(self.text_history)
        self._update_label(combined)

    def update_status(self, text: str):
        """更新狀態訊息（不加入歷史）"""
        self._update_label(text)

    def _update_label(self, text: str):
        """執行緒安全地更新標籤"""
        self.root.after(0, lambda: self.label.configure(text=text))

    def close(self):
        self.root.after(0, self.root.destroy)


# 建立執行緒安全佇列
transcription_queue: queue.Queue[bytes] = queue.Queue()


def transcription_thread_func(subtitle_window: SubtitleWindow, device: str, compute_type: str):
    global running

    print("Loading model...")
    try:
        dummy = np.zeros(RATE, dtype=np.float32)
        whisper = get_model(model_path, device, compute_type)
        warmup_kwargs: dict = {"task": task, "beam_size": 5}
        if language:
            warmup_kwargs["language"] = language
        list(whisper.transcribe(dummy, **warmup_kwargs)[0])
        print("Model ready! Listening...")
        subtitle_window.update_status("[mic]  Ready — start speaking")
    except Exception as e:
        print(f"Warning: model warmup failed: {e}")

    while running:
        try:
            audio_data = transcription_queue.get(timeout=0.5)
        except queue.Empty:
            continue

        q_size = transcription_queue.qsize()
        if q_size > 0:
            print(f"Transcribing... ({q_size} queued)")

        try:
            text = transcribe_audio(audio_data, device, compute_type)
            if text and running:
                subtitle_window.add_text(text)
            elif not text and running:
                combined = "\n".join(subtitle_window.text_history)
                subtitle_window._update_label(combined or "[mic]  Waiting...")
        except Exception as e:
            print(f"Transcription error: {e}")
            subtitle_window.update_status(f"Error: {e}")
        finally:
            transcription_queue.task_done()


def capture_thread_func(subtitle_window: SubtitleWindow):
    global running

    audio = pyaudio.PyAudio()
    stream = audio.open(
        format=FORMAT,
        channels=CHANNELS,
        rate=RATE,
        input=True,
        frames_per_buffer=CHUNK,
    )

    vad = SileroVAD(vad_config)

    try:
        while running:
            try:
                data = stream.read(CHUNK, exception_on_overflow=False)
            except Exception:
                break

            if not running:
                break

            audio_data = vad.process(data)

            if audio_data is not None and len(audio_data) > CHUNK * 10:
                transcription_queue.put(audio_data)

    except Exception as e:
        if running:
            subtitle_window.update_status(f"Error: {e}")
    finally:
        stream.stop_stream()
        stream.close()
        audio.terminate()


def main():
    global running, model_path, task, language, vad_config, do_convert_tw, screen_index

    parser = argparse.ArgumentParser(
        description="即時字幕浮動視窗（NVIDIA CUDA GPU 加速）",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
範例:
  # 基本使用
  uv run python subtitle/subtitle.py

  # 翻譯成英文
  uv run python subtitle/subtitle.py --task translate

  # 使用較小的模型
  uv run python subtitle/subtitle.py --model medium

  # 顯示在延伸螢幕（第二螢幕）
  uv run python subtitle/subtitle.py --screen 1

  # 調整 VAD 參數
  uv run python subtitle/subtitle.py --silence-duration 0.4
"""
    )
    parser.add_argument("--model", "-m", type=str, default=None,
                        help="模型名稱（如 large-v3、medium）或本地模型名稱")
    parser.add_argument("--task", "-t", type=str,
                        choices=["transcribe", "translate"], default="transcribe",
                        help="任務：transcribe（轉錄）或 translate（翻譯成英文）")
    parser.add_argument("--language", "-l", type=str, default=None,
                        help="語言代碼（如 zh, en, ja）")
    parser.add_argument("--list", action="store_true",
                        help="列出可用的模型")
    parser.add_argument("--screen", "-s", type=int, default=0,
                        help="顯示字幕的螢幕編號（0=主螢幕），預設 0")
    parser.add_argument("--device", type=str, choices=["cuda", "cpu"],
                        default="cuda", help="計算裝置（預設 cuda）")
    parser.add_argument("--compute-type", type=str,
                        choices=["float16", "float32", "int8", "int8_float16"],
                        default="float16", help="計算精度（預設 float16）")
    parser.add_argument("--speech-threshold", type=float, default=0.5)
    parser.add_argument("--silence-duration", type=float, default=0.6)
    parser.add_argument("--min-speech-duration", type=float, default=0.2)
    parser.add_argument("--speech-pad-duration", type=float, default=0.1)

    args = parser.parse_args()

    if args.list:
        local_models = list_local_models()
        print("本地模型 (CTranslate2 格式):")
        if local_models:
            for m in local_models:
                print(f"  * {m}")
        else:
            print("  （無）")
        print()
        print("内建模型（會自動下載）:")
        print("  * large-v3     ~3GB   翻譯✓")
        print("  * large-v2     ~3GB   翻譯✓")
        print("  * medium       ~1.5GB 翻譯✓")
        print("  * small        ~488MB 翻譯✓")
        return

    resolved, is_local = resolve_model(args.model)
    model_path = resolved
    task = args.task
    language = args.language
    screen_index = args.screen
    do_convert_tw = not is_local and task == "transcribe"

    if task == "translate" and not language:
        language = "zh"
        print("i  translate 任務自動設定語言為 zh（可用 --language 覆蓋）")

    vad_config = VADConfig(
        speech_threshold=args.speech_threshold,
        min_silence_duration=args.silence_duration,
        min_speech_duration=args.min_speech_duration,
        speech_pad_duration=args.speech_pad_duration,
        sample_rate=RATE,
    )

    task_display = "轉錄" if task == "transcribe" else "翻譯成英文"
    lang_display = language if language else "自動偵測"
    model_display = Path(model_path).name if is_local else model_path
    model_source = "本地" if is_local else "HuggingFace"

    print("=" * 50)
    print("即時字幕浮動視窗")
    print("NVIDIA CUDA GPU 加速")
    print("=" * 50)
    print(f"模型: {model_display} ({model_source})")
    print(f"任務: {task_display}")
    print(f"語言: {lang_display}")
    print(f"裝置: {args.device.upper()}  精度: {args.compute_type}")
    if do_convert_tw:
        print(f"簡繁轉換: 臺灣繁體")
    print("-" * 50)
    print(f"視窗設定:")
    print(f"  螢幕: 第 {screen_index} 個（0=主螢幕）")
    print(f"  寬度: 螢幕的 {int(WINDOW_WIDTH_RATIO * 100)}%")
    print(f"  顯示行數: {MAX_LINES} 行")
    print(f"  字體: {FONT_NAME} {FONT_SIZE}px")
    print(f"  顏色: {TEXT_COLOR}")
    print("\n操作說明:")
    print("  * 拖動字幕視窗可移動位置")
    print("  * 按 Ctrl+C 關閉程式")
    print("  * 字幕會顯示在全螢幕簡報上方")
    print("  * 最新的字幕會在最下方")
    print("\n正在啟動...\n")
    if not HAS_WIN32:
        print("Tip: install pywin32 for better fullscreen support:")
        print("  pip install pywin32\n")

    # 建立 tkinter 視窗
    root = tk.Tk()
    subtitle_window = SubtitleWindow(root)

    # 啟動背景執行緒
    capture_t = threading.Thread(
        target=capture_thread_func, args=(subtitle_window,), daemon=True
    )
    transcribe_t = threading.Thread(
        target=transcription_thread_func,
        args=(subtitle_window, args.device, args.compute_type),
        daemon=True,
    )
    capture_t.start()
    transcribe_t.start()

    def on_close():
        global running
        running = False
        root.destroy()

    root.protocol("WM_DELETE_WINDOW", on_close)

    try:
        root.mainloop()
    except KeyboardInterrupt:
        pass
    finally:
        running = False
        print("\nClosed.")


if __name__ == "__main__":
    main()
