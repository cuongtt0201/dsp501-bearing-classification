#!/usr/bin/env bash
# Compile the DSP501 final report to PDF locally (no Overleaf needed).
# Requires tectonic (installed at ~/.local/bin/tectonic).
set -e
cd "$(dirname "$0")/final"
~/.local/bin/tectonic FinalProjectReport.tex
echo "Built: $(pwd)/FinalProjectReport.pdf"
