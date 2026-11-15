#!/usr/bin/env bash
set -euo pipefail

# ----------------------------
# Load .env
# ----------------------------
ENV_FILE="${ENV_FILE:-.env}"

if [[ ! -f "$ENV_FILE" ]]; then
  echo "ERROR: $ENV_FILE not found."
  exit 1
fi

# Simple loader (no spaces/quotes in values)
export $(grep -vE '^\s*#|^\s*$' "$ENV_FILE" | xargs)

# ----------------------------
# Required config
# ----------------------------
: "${SPACY_MODELS_ROOT:?SPACY_MODELS_ROOT must be set in .env}"

# Normalize path
SPACY_MODELS_ROOT="$(python3 - <<EOF
from pathlib import Path
print(Path("$SPACY_MODELS_ROOT").expanduser().resolve())
EOF
)"

# Safety guards
if [[ "$SPACY_MODELS_ROOT" == "/" || "$SPACY_MODELS_ROOT" == "$HOME" ]]; then
  echo "ERROR: Refusing suspicious SPACY_MODELS_ROOT: $SPACY_MODELS_ROOT"
  exit 1
fi

# ----------------------------
# Python to use
# ----------------------------
PYTHON_BIN="${PYTHON_BIN:-python3}"

# ----------------------------
# Models (WEB only)
# ----------------------------
MODELS=(
  en_core_web_sm
  en_core_web_md
  en_core_web_lg
  en_core_web_trf
)

# ----------------------------
# Setup
# ----------------------------
mkdir -p "$SPACY_MODELS_ROOT"

echo
echo "spaCy models will be downloaded to:"
echo "  $SPACY_MODELS_ROOT"
echo "Using Python:"
"$PYTHON_BIN" -V
echo

# ----------------------------
# Download models
# ----------------------------
for model in "${MODELS[@]}"; do
  if [[ -d "$SPACY_MODELS_ROOT/$model" ]]; then
    echo "✓ $model already exists — skipping"
  else
    echo "↓ downloading $model"
    "$PYTHON_BIN" -m spacy download "$model" --target "$SPACY_MODELS_ROOT"
  fi
done

# ----------------------------
# Verify (correct layout)
# ----------------------------
echo
echo "Verifying models load via spacy.load(versioned_path)..."

"$PYTHON_BIN" - <<EOF
import spacy
from pathlib import Path

root = Path("$SPACY_MODELS_ROOT")
models = ["en_core_web_sm", "en_core_web_md", "en_core_web_lg", "en_core_web_trf"]

for m in models:
    pkg_dir = root / m
    if not pkg_dir.exists():
        raise SystemExit(f"Missing model package dir: {pkg_dir}")

    candidates = sorted(pkg_dir.glob(f"{m}-*"))
    if not candidates:
        raise SystemExit(f"No versioned model dir inside {pkg_dir}")

    model_dir = candidates[-1]
    nlp = spacy.load(model_dir)
    print(f"OK: {m} -> {model_dir.name}")
EOF

echo
echo "Done. spaCy WEB models are installed and ready."
