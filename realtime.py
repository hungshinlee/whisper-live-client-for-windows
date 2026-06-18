"""
Faster Whisper 即時語音辨識（使用 NVIDIA CUDA GPU）

使用方式:
  # 最簡單：使用預設模型（首次自動下載約 3 GB）
  uv run python realtime.py

  # 翻譯成英文
  uv run python realtime.py --task translate

  # 指定語言
  uv run python realtime.py --language zh

  # 使用較小的模型
  uv run python realtime.py --model medium

  # 使用本地轉換的模型
  uv run python realtime.py --model whisper-large-v2-taiwanese-hakka-v1-ct2

  # 列出本地模型
  uv run python realtime.py --list
"""
import argparse
import sys
import threading
import queue
import time
import numpy as np
import pyaudio
from faster_whisper import WhisperModel
from pathlib import Path
from opencc import OpenCC

from vad import SileroVAD, VADConfig

# ===========================================
# 預設設定
# ===========================================
DEFAULT_MODEL = "large-v3"
MODELS_DIR = Path(__file__).parent / "models"
DEFAULT_DEVICE = "cuda"
DEFAULT_COMPUTE_TYPE = "float16"

# ===========================================
# 錄音設定
# ===========================================
FORMAT = pyaudio.paInt16
CHANNELS = 1
RATE = 16000
CHUNK = 512  # Silero VAD 需要特定大小，512 是 16kHz 下的標準值

# ===========================================
# 簡繁轉換（臺灣繁體）
# ===========================================
# s2twp: 簡體中文 -> 繁體中文（台灣），包含常用詞轉換
cc = OpenCC('s2twp')

# 全域模型快取（只載入一次）
_model_instance: WhisperModel | None = None
_model_key: str | None = None


def get_model(model_path: str, device: str, compute_type: str) -> WhisperModel:
    global _model_instance, _model_key
    key = f"{model_path}|{device}|{compute_type}"
    if _model_instance is None or _model_key != key:
        _model_instance = WhisperModel(model_path, device=device, compute_type=compute_type)
        _model_key = key
    return _model_instance


def should_convert_to_tw(is_local: bool) -> bool:
    """本地自訂模型不轉換（保留原始輸出），HF 模型才轉換"""
    return not is_local


def convert_to_tw(text: str) -> str:
    return cc.convert(text)


def list_local_models() -> list[str]:
    """列出所有可用的本地模型（CTranslate2 格式）"""
    if not MODELS_DIR.exists():
        return []

    models = []
    for path in MODELS_DIR.iterdir():
        if path.is_dir():
            # CTranslate2 格式：model.bin + config.json
            if (path / "model.bin").exists() and (path / "config.json").exists():
                models.append(path.name)

    return sorted(models)


def resolve_model(model_name: str | None) -> tuple[str, bool]:
    """
    解析模型名稱，返回 (模型路徑或名稱, 是否為本地模型)
    """
    if model_name is None:
        local_models = list_local_models()
        if local_models:
            return str(MODELS_DIR / local_models[0]), True
        return DEFAULT_MODEL, False

    # 嘗試在本地 models 目錄找
    model_path = MODELS_DIR / model_name
    if model_path.exists():
        return str(model_path), True

    # 嘗試加上 -ct2 後綴
    if not model_name.endswith("-ct2"):
        model_path = MODELS_DIR / f"{model_name}-ct2"
        if model_path.exists():
            return str(model_path), True

    # 假設是 faster-whisper 內建模型名稱（如 large-v3, medium, small）
    return model_name, False


def transcribe_audio(
    audio_data: bytes,
    model_path: str,
    language: str | None,
    task: str,
    do_convert_tw: bool,
    device: str,
    compute_type: str,
) -> str:
    """使用 Faster Whisper 辨識"""
    audio_np = np.frombuffer(audio_data, dtype=np.int16).astype(np.float32) / 32768.0

    whisper = get_model(model_path, device, compute_type)

    kwargs = {
        "task": task,
        "beam_size": 5,
    }

    if language:
        kwargs["language"] = language

    segments, _ = whisper.transcribe(audio_np, **kwargs)
    text = "".join(segment.text for segment in segments).strip()

    if do_convert_tw and text:
        text = convert_to_tw(text)

    return text


def main():
    parser = argparse.ArgumentParser(
        description="Faster Whisper 即時語音辨識（NVIDIA CUDA GPU 加速）",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
範例:
  # 最簡單：使用預設模型，自動偵測語言
  uv run python realtime.py

  # 翻譯成英文
  uv run python realtime.py --task translate

  # 指定語言為中文
  uv run python realtime.py --language zh

  # 使用較小的模型（較快，但準確度稍低）
  uv run python realtime.py --model medium

  # 調整 VAD 參數（說話較快時）
  uv run python realtime.py --silence-duration 0.4 --min-speech-duration 0.2

常用模型（RTX 5050 8GB 建議使用 large-v3）:
  large-v3     ~3GB   翻譯✓  RTX 推薦
  large-v2     ~3GB   翻譯✓  RTX
  medium       ~1.5GB 翻譯✓  全部
  small        ~488MB 翻譯✓  全部
  base         ~145MB 翻譯✓  全部
  tiny         ~75MB  翻譯✓  全部
"""
    )
    parser.add_argument(
        "--model", "-m",
        type=str,
        default=None,
        help="模型名稱（如 large-v3、medium）或本地模型目錄名稱",
    )
    parser.add_argument(
        "--task", "-t",
        type=str,
        choices=["transcribe", "translate"],
        default="transcribe",
        help="任務：transcribe（轉錄）或 translate（翻譯成英文）",
    )
    parser.add_argument(
        "--language", "-l",
        type=str,
        default=None,
        help="語言代碼（如 zh, en, ja），不指定則自動偵測",
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="列出可用的本地模型",
    )
    parser.add_argument(
        "--device",
        type=str,
        choices=["cuda", "cpu"],
        default=DEFAULT_DEVICE,
        help="計算裝置（預設 cuda）",
    )
    parser.add_argument(
        "--compute-type",
        type=str,
        choices=["float16", "float32", "int8", "int8_float16"],
        default=DEFAULT_COMPUTE_TYPE,
        help="計算精度（預設 float16，RTX GPU 支援）",
    )
    # VAD 參數
    parser.add_argument(
        "--speech-threshold",
        type=float,
        default=0.5,
        help="語音偵測門檻（0.0~1.0），越高越嚴格，預設 0.5",
    )
    parser.add_argument(
        "--silence-duration",
        type=float,
        default=0.6,
        help="語音結束後的靜音時長（秒），預設 0.6",
    )
    parser.add_argument(
        "--min-speech-duration",
        type=float,
        default=0.2,
        help="最短語音長度（秒），太短會被忽略，預設 0.2",
    )
    parser.add_argument(
        "--speech-pad-duration",
        type=float,
        default=0.1,
        help="語音前後的緩衝（秒），預設 0.1",
    )

    args = parser.parse_args()

    # 列出本地模型
    if args.list:
        models = list_local_models()
        print("本地模型 (CTranslate2 格式):")
        if models:
            for m in models:
                print(f"  * {m}")
        else:
            print("  （無）")
        print()
        print("内建模型（會自動下載）:")
        print("  * large-v3     ~3GB   翻譯✓")
        print("  * large-v2     ~3GB   翻譯✓")
        print("  * medium       ~1.5GB 翻譯✓")
        print("  * small        ~488MB 翻譯✓")
        print("  * base         ~145MB 翻譯✓")
        print("  * tiny         ~75MB  翻譯✓")
        return

    # 解析模型
    model_path, is_local = resolve_model(args.model)

    # 翻譯任務輸出英文不轉換；本地自訂模型也不轉換
    do_convert_tw = should_convert_to_tw(is_local) and args.task == "transcribe"

    # translate 任務若未指定語言，自動補上 zh，避免短音訊語言偵測失敗
    if args.task == "translate" and not args.language:
        args.language = "zh"
        print("i  translate 任務自動設定語言為 zh（可用 --language 覆蓋）")

    # 顯示設定
    task_display = "轉錄" if args.task == "transcribe" else "翻譯成英文"
    lang_display = args.language if args.language else "自動偵測"
    model_display = Path(model_path).name if is_local else model_path
    model_source = "本地" if is_local else "HuggingFace (自動下載)"

    print("=" * 50)
    print("Faster Whisper 即時語音辨識")
    print(f"NVIDIA CUDA GPU 加速")
    print("=" * 50)
    print(f"模型: {model_display} ({model_source})")
    print(f"任務: {task_display}")
    print(f"語言: {lang_display}")
    print(f"裝置: {args.device.upper()}  精度: {args.compute_type}")
    if do_convert_tw:
        print(f"簡繁轉換: 臺灣繁體")
    print("-" * 50)
    print("VAD 設定:")
    print(f"  語音門檻: {args.speech_threshold}")
    print(f"  靜音時長: {args.silence_duration} 秒")
    print(f"  最短語音: {args.min_speech_duration} 秒")
    print(f"  前後緩衝: {args.speech_pad_duration} 秒")
    print("=" * 50)
    print("\n說話後，文字會即時顯示")
    print("按 Ctrl+C 停止\n")
    print("-" * 50)

    # 建立 VAD
    vad_config = VADConfig(
        speech_threshold=args.speech_threshold,
        min_silence_duration=args.silence_duration,
        min_speech_duration=args.min_speech_duration,
        speech_pad_duration=args.speech_pad_duration,
        sample_rate=RATE,
    )
    vad = SileroVAD(vad_config)

    # 建立佇列與停止訊號
    transcription_queue: queue.Queue[bytes] = queue.Queue()
    stop_event = threading.Event()

    def transcription_worker():
        """辨識執行緒"""
        print("Loading model...")
        try:
            dummy = np.zeros(RATE, dtype=np.float32)
            whisper = get_model(model_path, args.device, args.compute_type)
            warmup_kwargs: dict = {"task": args.task, "beam_size": 5}
            if args.language:
                warmup_kwargs["language"] = args.language
            # consume the generator to actually run inference
            list(whisper.transcribe(dummy, **warmup_kwargs)[0])
            print("Model ready! Listening...\n")
        except Exception as e:
            print(f"Warning: model warmup failed: {e}\n")

        while not stop_event.is_set():
            try:
                audio_data = transcription_queue.get(timeout=0.5)
            except queue.Empty:
                continue

            q_size = transcription_queue.qsize()
            if q_size > 0:
                print(f"Transcribing... ({q_size} queued)    ", end="\r")
            else:
                print("Transcribing...                       ", end="\r")

            try:
                text = transcribe_audio(
                    audio_data, model_path, args.language, args.task,
                    do_convert_tw, args.device, args.compute_type,
                )
                if text:
                    sys.stdout.write("\033[2K\r")
                    print(f"[text] {text}")
                else:
                    sys.stdout.write("\033[2K\r")
                    print("[mic]  Waiting...", end="\r")
            except Exception as e:
                print(f"\n[error] {e}")
            finally:
                transcription_queue.task_done()

        print("Transcription thread stopped.")

    def capture_worker():
        """錄音執行緒"""
        audio = pyaudio.PyAudio()
        stream = audio.open(
            format=FORMAT,
            channels=CHANNELS,
            rate=RATE,
            input=True,
            frames_per_buffer=CHUNK,
        )

        try:
            while not stop_event.is_set():
                try:
                    data = stream.read(CHUNK, exception_on_overflow=False)
                except Exception:
                    break

                audio_data = vad.process(data)

                if audio_data is not None and len(audio_data) > CHUNK * 10:
                    transcription_queue.put(audio_data)

        except Exception as e:
            print(f"\n[error] Audio capture: {e}")
        finally:
            stream.stop_stream()
            stream.close()
            audio.terminate()
            print("Audio capture thread stopped.")

    # 啟動執行緒
    t_transcribe = threading.Thread(target=transcription_worker, daemon=True)
    t_capture = threading.Thread(target=capture_worker, daemon=True)

    t_transcribe.start()
    t_capture.start()

    try:
        while t_transcribe.is_alive() and t_capture.is_alive():
            time.sleep(0.1)
            if transcription_queue.empty():
                sys.stdout.write("[mic]  Waiting...\r")
                sys.stdout.flush()

    except KeyboardInterrupt:
        print("\n\nShutting down...")
        stop_event.set()

    t_capture.join(timeout=2.0)
    t_transcribe.join(timeout=2.0)
    print("Stopped.")


if __name__ == "__main__":
    main()
