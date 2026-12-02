#!/bin/sh
# Build with the unmodified official ICML 2027 style.
set -eu

trial_root=runs/icml_submission
trial_style=.cache/icml2027/icml2027.zip
export TEXINPUTS="$PWD/.cache/icml2027/texmf/tex/latex//:${TEXINPUTS:-}"
mkdir -p "$trial_root"
trial_build=$(mktemp -d "$trial_root/latex.XXXXXX")
printf '%s  %s\n' '52384a2a4f32e562755e44ced55a58f857f8706425f2f04904190f613531801e' "$trial_style" | sha256sum -c -
unzip -j "$trial_style" '*.sty' icml2027.bst -d "$trial_build"
cp research/icml2027/main.tex research/icml2027/replication.tex "$trial_build/"
cp runs/icml_revision/revision_tables.tex "$trial_build/"
cp runs/terminal_mechanism/9_4_figure_1.png "$trial_build/coverage_repairs.png"
cp "$trial_root/convergence_extensions.pdf" "$trial_build/"
trial_destination="$PWD/$trial_root/icml_2027_draft.pdf"
cd "$trial_build"
latexmk -pdf -halt-on-error -interaction=nonstopmode main.tex > latexmk.log 2>&1
cp main.pdf "$trial_destination"
pdfinfo "$trial_destination" | grep -E '^Pages:|^File size:'
