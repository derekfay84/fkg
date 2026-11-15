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

# Load each KEY=value line, skipping comments and blanks.
# Using a loop instead of xargs so values containing '/', '=', or
# spaces (when quoted) are exported correctly.
while IFS= read -r line || [[ -n "$line" ]]; do
  [[ "$line" =~ ^[[:space:]]*# ]] && continue
  [[ "$line" =~ ^[[:space:]]*$ ]] && continue
  # Normalise KEY = value -> KEY=value so both formats are accepted
  line="${line// /}"
  # Only export lines that look like KEY=value after normalisation
  [[ "$line" =~ ^[A-Za-z_][A-Za-z0-9_]*= ]] || continue
  export "$line"
done < "$ENV_FILE"

# ----------------------------
# Python to use
# ----------------------------
PYTHON_BIN="${PYTHON_BIN:-python3}"

# ----------------------------
# Required config
# ----------------------------
: "${SENTENCE_TRANSFORMER_MODELS_ROOT:?SENTENCE_TRANSFORMER_MODELS_ROOT must be set in .env}"
: "${CROSS_ENCODER_MODELS_ROOT:?CROSS_ENCODER_MODELS_ROOT must be set in .env}"
: "${MODEL_REGISTRY:?MODEL_REGISTRY must be set in .env}"

# Normalize paths
SENTENCE_TRANSFORMER_MODELS_ROOT="$("$PYTHON_BIN" - <<EOF
from pathlib import Path
print(Path("$SENTENCE_TRANSFORMER_MODELS_ROOT").expanduser().resolve())
EOF
)"

CROSS_ENCODER_MODELS_ROOT="$("$PYTHON_BIN" - <<EOF
from pathlib import Path
print(Path("$CROSS_ENCODER_MODELS_ROOT").expanduser().resolve())
EOF
)"

# ----------------------------
# Safety guards
# Reject paths that are too shallow — at minimum must be 2 levels
# below root (e.g. /home/user/models, not /home or /).
# ----------------------------
"$PYTHON_BIN" - <<EOF
from pathlib import Path
import sys

paths = {
    "SENTENCE_TRANSFORMER_MODELS_ROOT": "$SENTENCE_TRANSFORMER_MODELS_ROOT",
    "CROSS_ENCODER_MODELS_ROOT": "$CROSS_ENCODER_MODELS_ROOT",
}

for name, raw in paths.items():
    p = Path(raw).expanduser().resolve()
    if len(p.parts) < 3:
        sys.exit(f"ERROR: {name}='{p}' is suspiciously shallow — refusing to proceed.")

print("Path safety check passed.")
EOF

# ----------------------------
# Models — read from the registry (single source of truth)
# mapfile requires bash 4+; macOS ships with bash 3.2, so we use a
# while-read loop which works on both versions.
# ----------------------------
SENTENCE_TRANSFORMER_MODELS=()
while IFS= read -r line || [[ -n "$line" ]]; do
  [[ -n "$line" ]] && SENTENCE_TRANSFORMER_MODELS+=("$line")
done < <("$PYTHON_BIN" "$MODEL_REGISTRY" biencoder)

CROSS_ENCODER_MODELS=()
while IFS= read -r line || [[ -n "$line" ]]; do
  [[ -n "$line" ]] && CROSS_ENCODER_MODELS+=("$line")
done < <("$PYTHON_BIN" "$MODEL_REGISTRY" crossencoder)

# ----------------------------
# Setup
# ----------------------------
mkdir -p "$SENTENCE_TRANSFORMER_MODELS_ROOT"
mkdir -p "$CROSS_ENCODER_MODELS_ROOT"

echo
echo "Sentence Transformer models will be downloaded to:"
echo "  $SENTENCE_TRANSFORMER_MODELS_ROOT"
echo
echo "Cross Encoder models will be downloaded to:"
echo "  $CROSS_ENCODER_MODELS_ROOT"
echo
echo "Using Python:"
"$PYTHON_BIN" -V
echo

# ----------------------------
# Dependency check
# ----------------------------
"$PYTHON_BIN" - <<EOF
try:
    import sentence_transformers
    from sentence_transformers import SentenceTransformer, CrossEncoder
except ImportError:
    raise SystemExit(
        "ERROR: sentence-transformers is not installed. "
        "Install with: pip install sentence-transformers"
    )

print(f"sentence-transformers version: {sentence_transformers.__version__}")
EOF

echo

# ----------------------------
# Download SentenceTransformer models
# ----------------------------
echo "Downloading SentenceTransformer models..."
echo

for model_id in "${SENTENCE_TRANSFORMER_MODELS[@]}"; do

  # Convert Hugging Face model id into safe local folder name
  # Example:
  #   sentence-transformers/all-MiniLM-L6-v2
  # becomes:
  #   sentence-transformers__all-MiniLM-L6-v2
  model_dir_name="${model_id//\//__}"
  model_dir="$SENTENCE_TRANSFORMER_MODELS_ROOT/$model_dir_name"

  if [[ -d "$model_dir" && -f "$model_dir/config.json" ]]; then
    echo "✓ $model_id already exists — skipping"
  else
    echo "↓ downloading $model_id"
    "$PYTHON_BIN" - <<EOF || { echo "✗ failed — cleaning up $model_dir"; rm -rf "$model_dir"; exit 1; }
from pathlib import Path
from sentence_transformers import SentenceTransformer

model_id = "$model_id"
model_dir = Path("$model_dir")
model_dir.mkdir(parents=True, exist_ok=True)

model = SentenceTransformer(model_id)
model.save(str(model_dir))

print(f"Saved: {model_id} -> {model_dir}")
EOF
  fi

done

echo

# ----------------------------
# Download CrossEncoder models
# ----------------------------
echo "Downloading CrossEncoder models..."
echo

for model_id in "${CROSS_ENCODER_MODELS[@]}"; do

  # Convert Hugging Face model id into safe local folder name
  # Example:
  #   cross-encoder/stsb-roberta-base
  # becomes:
  #   cross-encoder__stsb-roberta-base
  model_dir_name="${model_id//\//__}"
  model_dir="$CROSS_ENCODER_MODELS_ROOT/$model_dir_name"

  if [[ -d "$model_dir" && -f "$model_dir/config.json" ]]; then
    echo "✓ $model_id already exists — skipping"
  else
    echo "↓ downloading $model_id"
    "$PYTHON_BIN" - <<EOF || { echo "✗ failed — cleaning up $model_dir"; rm -rf "$model_dir"; exit 1; }
from pathlib import Path
from sentence_transformers import CrossEncoder

model_id = "$model_id"
model_dir = Path("$model_dir")
model_dir.mkdir(parents=True, exist_ok=True)

model = CrossEncoder(model_id)
model.save_pretrained(str(model_dir))

print(f"Saved: {model_id} -> {model_dir}")
EOF
  fi

done

# ----------------------------
# Verify models
# Checks directory structure and a minimal encode/predict smoke test
# rather than loading the full model into memory for each.
# ----------------------------
echo
echo "Verifying SentenceTransformer models..."

"$PYTHON_BIN" - <<EOF
from pathlib import Path
from sentence_transformers import SentenceTransformer

root = Path("$SENTENCE_TRANSFORMER_MODELS_ROOT")
models = [$(printf '"%s", ' "${SENTENCE_TRANSFORMER_MODELS[@]}")]

for model_id in models:
    model_dir = root / model_id.replace("/", "__")

    missing = [f for f in ("config.json", "tokenizer_config.json") if not (model_dir / f).exists()]
    if missing:
        raise SystemExit(f"FAIL: {model_id} — missing files: {missing}")

    model = SentenceTransformer(str(model_dir))
    embeddings = model.encode(["Identify the parts of an atom."])
    if embeddings is None or len(embeddings) != 1:
        raise SystemExit(f"FAIL: encode smoke test failed for {model_id}")

    print(f"OK: {model_id}")
EOF

echo
echo "Verifying CrossEncoder models..."

"$PYTHON_BIN" - <<EOF
from pathlib import Path
from sentence_transformers import CrossEncoder

root = Path("$CROSS_ENCODER_MODELS_ROOT")
models = [$(printf '"%s", ' "${CROSS_ENCODER_MODELS[@]}")]

for model_id in models:
    model_dir = root / model_id.replace("/", "__")

    missing = [f for f in ("config.json", "tokenizer_config.json") if not (model_dir / f).exists()]
    if missing:
        raise SystemExit(f"FAIL: {model_id} — missing files: {missing}")

    model = CrossEncoder(str(model_dir))
    scores = model.predict([("Identify the parts of an atom.", "Describe protons and electrons.")])
    if scores is None or len(scores) != 1:
        raise SystemExit(f"FAIL: predict smoke test failed for {model_id}")

    print(f"OK: {model_id}")
EOF

echo
echo "Done. All models are downloaded and verified."