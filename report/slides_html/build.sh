#!/usr/bin/env bash
# Rebuild the HTML slide deck and print it to PDF with headless Chrome (Windows side).
set -e
cd "$(dirname "$0")"
source ../../env/bin/activate
python3 build_slides.py
mkdir -p /mnt/c/Temp/dsp501_slides
cp slides.html fir_response.png spectrogram_stages.png /mnt/c/Temp/dsp501_slides/
"/mnt/c/Program Files/Google/Chrome/Application/chrome.exe" --headless --disable-gpu \
  --no-pdf-header-footer \
  --print-to-pdf="C:\\Temp\\dsp501_slides\\slides.pdf" "C:\\Temp\\dsp501_slides\\slides.html"
cp /mnt/c/Temp/dsp501_slides/slides.pdf slides.pdf
echo "Built: $(pwd)/slides.pdf"
