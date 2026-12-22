#!/usr/bin/env bash
set -e
.venv/bin/jupyter nbconvert --to notebook --execute --inplace \
  --ExecutePreprocessor.timeout=-1 \
  "Enhancing Hybrid CNN Architectures with State Space Model for Phonocardiogram Classification.ipynb"