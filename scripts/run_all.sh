#!/usr/bin/env bash
# Kjører hele pipelinen. Krever uv (https://docs.astral.sh/uv/).
set -euo pipefail
cd "$(dirname "$0")/.."
uv sync
uv run python scripts/00_check_normalization.py      # dekning + rapport  -> out/normalization_report.md
uv run python scripts/02_robustness.py               # stresstest         -> out/robustness.md
uv run python scripts/01_evaluate_representations.py # representasjoner   -> out/representation_eval.csv
rm -f out/data/model.pkl
uv run python scripts/10_build_model.py              # UMAP/PCA/t-SNE/NMF -> out/data/model.pkl
uv run python scripts/20_figures.py                  # PNG                -> out/figs/
uv run python scripts/30_usecases.py                 # funn               -> out/usecases.md
uv run python scripts/40_explorer.py                 # interaktiv HTML    -> out/explorer.html
