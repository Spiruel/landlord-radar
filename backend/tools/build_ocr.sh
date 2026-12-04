#!/usr/bin/env bash
# Build the Apple Vision OCR helper (tools/ocr_text.swift -> data/bin/ocr_text), macOS only.
#
# The Command Line Tools can ship a newer default SDK than their Swift compiler reads
# ("this SDK is not supported by the compiler"). Try the default SDK first, then each
# installed SDK newest-first until one builds.
set -euo pipefail
BACKEND="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SRC="$BACKEND/tools/ocr_text.swift"
OUT="$BACKEND/data/bin/ocr_text"
mkdir -p "$(dirname "$OUT")"

if swiftc -O "$SRC" -o "$OUT" 2>/dev/null; then
  echo "Built $OUT with the default SDK"; exit 0
fi
SDK_DIR="$(dirname "$(xcrun --show-sdk-path)")"
for sdk in $(ls -d "$SDK_DIR"/MacOSX*.sdk | sort -rV); do
  if swiftc -O -sdk "$sdk" "$SRC" -o "$OUT" 2>/dev/null; then
    echo "Built $OUT with $sdk (the default SDK doesn't match this compiler)"; exit 0
  fi
done
echo "No installed SDK builds with $(swiftc --version 2>&1 | head -1)." >&2
echo "Reinstall the Command Line Tools: sudo rm -rf /Library/Developer/CommandLineTools && xcode-select --install" >&2
exit 1
