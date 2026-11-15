#!/usr/bin/env bash
# Fetch OpenStax book sources (CNXML, no images) into $FKG_DATA_ROOT/raw/openstax.
# Content is CC BY-NC-SA 4.0 (check each book's collection.xml). It is not committed.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DEST="${FKG_DATA_ROOT:-$ROOT/data}/raw/openstax"
REPOS=(
  osbooks-biology-bundle          # biology-2e, biology-ap-courses, concepts-biology
  osbooks-chemistry-bundle        # chemistry-2e, chemistry-atoms-first-2e
  osbooks-introduction-business   # introduction-business-2e
  osbooks-principles-marketing    # principles-marketing
)
mkdir -p "$DEST"
for r in "${REPOS[@]}"; do
  if [ -d "$DEST/$r/.git" ]; then
    echo "update $r"; git -C "$DEST/$r" pull -q --depth 1
  else
    echo "clone  $r"
    git clone -q --depth 1 --filter=blob:none --no-checkout "https://github.com/openstax/$r.git" "$DEST/$r"
    git -C "$DEST/$r" sparse-checkout set --no-cone '/*' '!/media/'
    git -C "$DEST/$r" checkout -q
  fi
done
