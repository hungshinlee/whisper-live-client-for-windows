@echo off
REM ===========================================
REM Whisper 模型轉換腳本 (Windows)
REM 將 HuggingFace Whisper 模型轉換為 CTranslate2 格式
REM ===========================================

setlocal

if "%~1"=="" (
    echo Usage: convert.bat ^<hf-repo^> [--force] [--quantization ^<float16^|float32^|int8^>]
    echo.
    echo Examples:
    echo   convert.bat formospeech/whisper-large-v2-taiwanese-hakka-v1
    echo   convert.bat openai/whisper-large-v3 --force
    echo   convert.bat openai/whisper-large-v3 --quantization int8
    exit /b 1
)

echo === Whisper CTranslate2 Model Converter ===
echo.

REM 取得腳本所在目錄並切換過去
cd /d "%~dp0"

REM 安裝依賴
echo Setting up environment...
uv venv --quiet
uv pip install ctranslate2 transformers torch --quiet

REM 執行轉換
echo.
uv run python convert.py %*
