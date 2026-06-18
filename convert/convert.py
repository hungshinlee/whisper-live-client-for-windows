"""
將 HuggingFace Whisper 模型轉換為 CTranslate2 格式（供 faster-whisper 使用）

使用方式:
  # 轉換臺灣客語模型
  python convert.py formospeech/whisper-large-v2-taiwanese-hakka-v1

  # 強制重新轉換
  python convert.py formospeech/whisper-large-v2-taiwanese-hakka-v1 --force

  # 使用 int8 量化（更省顯示記憶體）
  python convert.py formospeech/whisper-large-v2-taiwanese-hakka-v1 --quantization int8
"""
import argparse
import sys
from pathlib import Path


def get_model_output_name(hf_repo: str) -> str:
    """從 HuggingFace repo 名稱取得輸出資料夾名稱"""
    # formospeech/whisper-large-v2-taiwanese-hakka-v1 -> whisper-large-v2-taiwanese-hakka-v1-ct2
    repo_name = hf_repo.split("/")[-1]
    return f"{repo_name}-ct2"


def is_model_converted(output_path: Path) -> bool:
    """檢查模型是否已經轉換過（CTranslate2 格式）"""
    return (output_path / "model.bin").exists() and (output_path / "config.json").exists()


def convert_model(
    hf_repo: str,
    output_dir: Path,
    quantization: str = "float16",
    force: bool = False,
) -> Path:
    """
    將 HuggingFace Whisper 模型轉換為 CTranslate2 格式

    Args:
        hf_repo: HuggingFace 模型路徑（如 formospeech/whisper-large-v2-taiwanese-hakka-v1）
        output_dir: 輸出的父目錄（模型會存在 output_dir/{repo-name}-ct2）
        quantization: 量化方式（float16 / float32 / int8 / int8_float16）
        force: 是否強制重新轉換

    Returns:
        轉換後模型的路徑
    """
    try:
        from ctranslate2.converters import OpusMTConverter  # noqa — just test import
        import ctranslate2
    except ImportError:
        print("Error: ctranslate2 is not installed.", file=sys.stderr)
        print("Install it with: pip install ctranslate2", file=sys.stderr)
        sys.exit(1)

    model_name = get_model_output_name(hf_repo)
    output_path = output_dir / model_name

    print("=== 轉換 Whisper 模型 ===")
    print(f"來源: {hf_repo}")
    print(f"輸出: {output_path}")
    print(f"量化: {quantization}")
    print()

    if not force and is_model_converted(output_path):
        print("模型已存在，跳過轉換")
        print("（使用 --force 強制重新轉換）")
        return output_path

    output_path.mkdir(parents=True, exist_ok=True)

    print("步驟 1/2: 載入並轉換模型（首次需從 HuggingFace 下載）")
    print("這可能需要幾分鐘...")
    print()

    try:
        # ctranslate2 >= 3.x 支援透過 TransformersConverter 轉換 HF Whisper 模型
        from ctranslate2.converters.transformers import TransformersConverter

        converter = TransformersConverter(
            model_name_or_path=hf_repo,
            low_cpu_mem_usage=True,
            trust_remote_code=False,
        )
        converter.convert(str(output_path), quantization=quantization, force=force)

    except ImportError:
        # 舊版 ctranslate2：使用 CLI 工具
        import subprocess
        cmd = [
            sys.executable, "-m", "ctranslate2.cli.convert",
            "--model", hf_repo,
            "--output_dir", str(output_path),
            "--quantization", quantization,
        ]
        if force:
            cmd.append("--force")

        print(f"Running: {' '.join(cmd)}")
        result = subprocess.run(cmd)
        if result.returncode != 0:
            print("\nError: conversion failed.", file=sys.stderr)
            print("Try: pip install ctranslate2[transformers]", file=sys.stderr)
            sys.exit(1)

    # 計算輸出大小
    total_size = sum(f.stat().st_size for f in output_path.rglob("*") if f.is_file())
    size_gb = total_size / (1024 ** 3)

    print()
    print("=== 轉換完成！===")
    print(f"模型路徑: {output_path}")
    print(f"模型大小: {size_gb:.2f} GB")

    return output_path


def main():
    parser = argparse.ArgumentParser(
        description="將 HuggingFace Whisper 模型轉換為 CTranslate2 格式",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
範例:
  # 轉換臺灣客語模型
  python convert.py formospeech/whisper-large-v2-taiwanese-hakka-v1

  # 強制重新轉換
  python convert.py formospeech/whisper-large-v2-taiwanese-hakka-v1 --force

  # 使用 int8 量化（更省顯示記憶體，適合 VRAM 較少的顯示卡）
  python convert.py openai/whisper-large-v3 --quantization int8
"""
    )
    parser.add_argument(
        "hf_repo",
        type=str,
        help="HuggingFace 模型路徑（如 formospeech/whisper-large-v2-taiwanese-hakka-v1）",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="輸出目錄（預設: ../models）",
    )
    parser.add_argument(
        "--quantization",
        type=str,
        choices=["float16", "float32", "int8", "int8_float16"],
        default="float16",
        help="量化方式（預設 float16，RTX 顯示卡支援）",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="強制重新轉換（即使模型已存在）",
    )

    args = parser.parse_args()

    if args.output_dir:
        output_dir = Path(args.output_dir)
    else:
        script_dir = Path(__file__).parent
        output_dir = script_dir.parent / "models"

    try:
        output_path = convert_model(
            hf_repo=args.hf_repo,
            output_dir=output_dir,
            quantization=args.quantization,
            force=args.force,
        )

        print()
        print("使用方式:")
        print(f"  uv run python realtime.py --model {output_path.name}")

    except Exception as e:
        print(f"\nError: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
