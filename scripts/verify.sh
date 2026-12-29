#!/usr/bin/env bash
# Local CI verification gate for epidemic-rs (zero GitHub Actions).
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

echo "[1/4] Checking that zero .github/workflows files exist..."
if [ -d ".github/workflows" ] && [ -n "$(find .github/workflows -type f 2>/dev/null)" ]; then
  echo "ERROR: .github/workflows files are forbidden; CI must remain 100% local." >&2
  exit 1
fi
echo "OK: zero .github/workflows files."

echo "[2/4] Checking formatting (cargo fmt --all -- --check)..."
cargo fmt --all -- --check

echo "[3/4] Running clippy (cargo clippy --workspace --all-targets -- -D warnings)..."
cargo clippy --workspace --all-targets -- -D warnings

echo "[4/4] Running release workspace test suite (cargo test --workspace --release)..."
cargo test --workspace --release

echo "ALL LOCAL VERIFICATION CHECKS PASSED."
