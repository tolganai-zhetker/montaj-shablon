#!/bin/bash
# Бұлттағы компьютерге керек нәрселер. Бір рет орнайды.
command -v ffmpeg >/dev/null || (apt-get update -qq && apt-get install -y -qq ffmpeg) >/dev/null 2>&1
pip install -q --break-system-packages pillow "numpy<3" "opencv-python-headless<5" "faster-whisper<1.3" "av<17" gdown "onnxruntime<2" fonttools 2>/dev/null || pip install -q pillow "numpy<3" "opencv-python-headless<5" "faster-whisper<1.3" "av<17" gdown "onnxruntime<2" fonttools
pip install -q --break-system-packages pillow-heif 2>/dev/null || pip install -q pillow-heif || true   # айфон суреттері
python3 -c "from faster_whisper import WhisperModel; WhisperModel('medium', device='cpu', compute_type='int8')" || true
M=құрал/модель/rvm_mobilenetv3_fp32.onnx
if [ -d құрал ] && [ ! -s "$M" ]; then mkdir -p құрал/модель; curl -fsSL -o "$M" https://github.com/PeterL1n/RobustVideoMatting/releases/download/v1.0.0/rvm_mobilenetv3_fp32.onnx || rm -f "$M"; fi
[ -f құрал/montaj.py ] && python3 құрал/montaj.py check || true
