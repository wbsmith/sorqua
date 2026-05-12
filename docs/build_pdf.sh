#!/bin/zsh
# Regenerate PDF from the agent capability verification paper
# Usage: cd ~/dev/userdata && ./docs/build_pdf.sh

PATH="/Library/TeX/texbin:/opt/homebrew/bin:$PATH"

pandoc docs/agent_capability_verification.md \
  -o docs/agent_capability_verification.pdf \
  --pdf-engine=xelatex \
  --lua-filter=docs/narrow-first-col.lua \
  -V geometry:margin=0.667in \
  -V fontsize=12pt \
  -V documentclass=article \
  -V 'header-includes:\usepackage{xcolor}\definecolor{linkpurple}{RGB}{102,0,153}\sloppy' \
  -V urlcolor=linkpurple \
  -V linkcolor=linkpurple

echo "Done: docs/agent_capability_verification.pdf"
