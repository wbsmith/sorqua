#!/bin/bash
# verify-migration.sh — Post-migration verification checks
#
# Usage: ./scripts/verify-migration.sh <old-name> <port>
# Example: ./scripts/verify-migration.sh userdata 7644

set -euo pipefail

OLD_NAME="${1:?Usage: $0 <old-name> <port>}"
PORT="${2:-7644}"
BASE="http://localhost:$PORT"
ERRORS=0

echo "=== Migration Verification ==="
echo ""

# Route checks
echo "[Routes]"
for route in / /about /contact /research /solutions \
  /solutions/investors /solutions/enterprise \
  /solutions/small-business /solutions/personal \
  /solutions/investors/venture-capital /solutions/investors/private-equity; do
  code=$(curl -s -o /dev/null -w "%{http_code}" "$BASE$route" 2>/dev/null || echo "000")
  if [ "$code" = "200" ]; then
    echo "  OK   $route"
  else
    echo "  FAIL $route ($code)"
    ERRORS=$((ERRORS + 1))
  fi
done

echo ""

# Old brand references
echo "[Brand references to '$OLD_NAME']"
REFS=$(grep -rn "$OLD_NAME" src/ --include='*.tsx' --include='*.ts' --include='*.css' 2>/dev/null | grep -v node_modules | grep -v '.next' || true)
if [ -n "$REFS" ]; then
  echo "  WARNING: Found remaining references:"
  echo "$REFS" | head -20
  ERRORS=$((ERRORS + 1))
else
  echo "  OK   No remaining references"
fi

echo ""

# JSX split-tag check
echo "[JSX split-tag brand text]"
SPLITS=$(grep -rn "user.*<span.*data\|user<span" src/components/layout/ --include='*.tsx' 2>/dev/null || true)
if [ -n "$SPLITS" ]; then
  echo "  WARNING: Found split-tag brand text:"
  echo "$SPLITS"
  ERRORS=$((ERRORS + 1))
else
  echo "  OK   No split-tag issues"
fi

echo ""

# Favicon check
echo "[Favicon]"
if [ -f "src/app/icon.png" ]; then
  echo "  OK   src/app/icon.png exists"
else
  echo "  FAIL src/app/icon.png missing"
  ERRORS=$((ERRORS + 1))
fi
if [ -f "src/app/icon.svg" ]; then
  echo "  FAIL src/app/icon.svg exists (will hang Next.js — remove it)"
  ERRORS=$((ERRORS + 1))
else
  echo "  OK   No SVG favicon"
fi

echo ""

# Infrastructure references
echo "[Infrastructure references]"
grep -rn 'sorqua-io\|userdata-io\|userdata-data' src/lib/ --include='*.ts' 2>/dev/null || echo "  OK   No suspicious infra references"

echo ""
echo "=== Result: $ERRORS issue(s) found ==="
exit $ERRORS
