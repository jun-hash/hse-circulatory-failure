#!/bin/bash
# Build both decks, export PDFs with Keynote, render QA pages to slides/render/.
set -e
cd "$(dirname "$0")/.."
NODE_PATH=$PWD/slides/node_modules node slides/build_deck.js
D=$PWD/output/figures/slides
for L in en ko; do
  rm -f "$D/HSE_circulatory_failure_$L.pdf"
  osascript -e "
set inFile to POSIX file \"$D/HSE_circulatory_failure_$L.pptx\"
set outFile to POSIX file \"$D/HSE_circulatory_failure_$L.pdf\"
tell application \"Keynote Creator Studio\"
  activate
  set d to open inFile
  delay 3
  export d to outFile as PDF with properties {PDF image quality:Best}
  close d saving no
end tell"
done
rm -rf slides/render && mkdir -p slides/render
for L in en ko; do pdftoppm -r 60 -jpeg "$D/HSE_circulatory_failure_$L.pdf" slides/render/$L; done
