#!/usr/bin/env bash
# 제출용 zip: dataset/, practice_reference/, output/cache, 가상환경은 제외 (dataset 포함 여부는 조교 확인 후)
set -euo pipefail
cd "$(dirname "$0")/.."
rm -f submission.zip
zip -rq submission.zip README.md report.md notebook.ipynb pyproject.toml uv.lock .python-version CLAUDE.md HANDOFF.md \
  config src scripts tests docs output slides/build_deck.js slides/fix_ea_font.py slides/export_pdf.sh slides/contact_sheet.py slides/package.json slides/figsizes.json \
  -x 'docs/*.pdf' 'output/cache/*' 'output/_smoke/*' '*/__pycache__/*' '*.pyc' '.DS_Store'
echo "wrote submission.zip ($(du -h submission.zip | cut -f1))"
