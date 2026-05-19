#!/bin/bash
# migrate-brand.sh — Rebrand a Next.js site from one name/domain to another
#
# Usage: ./scripts/migrate-brand.sh <old-name> <old-domain> <new-name> <new-domain>
# Example: ./scripts/migrate-brand.sh userdata userdata.io sorqua sorqua.com
#
# Run from the project root. Assumes:
# - Source files are already copied into this directory
# - node_modules, .next, .git, algorithms/ should be excluded from replacement
#
# This script does NOT handle:
# - JSX split-tag brand text (e.g., user<span>data</span>) — must fix manually
# - AWS resource names (S3 buckets, DynamoDB tables) — must match real infra
# - Favicon generation — use generate-favicon.sh separately

set -euo pipefail

if [ $# -ne 4 ]; then
  echo "Usage: $0 <old-name> <old-domain> <new-name> <new-domain>"
  echo "Example: $0 userdata userdata.io sorqua sorqua.com"
  exit 1
fi

OLD_NAME="$1"
OLD_DOMAIN="$2"
NEW_NAME="$3"
NEW_DOMAIN="$4"

EXTENSIONS='-name *.tsx -o -name *.ts -o -name *.json -o -name *.mdx -o -name *.md -o -name *.txt -o -name *.yml -o -name *.css'
EXCLUDES='! -path ./node_modules/* ! -path ./.git/* ! -path ./algorithms/* ! -path ./.next/*'

echo "=== Rebranding: $OLD_NAME ($OLD_DOMAIN) → $NEW_NAME ($NEW_DOMAIN) ==="

# Step 1: Replace domain first (before bare name, to avoid partial replacement)
echo "[1/3] Replacing domain: $OLD_DOMAIN → $NEW_DOMAIN"
find . -type f \( $EXTENSIONS \) $EXCLUDES \
  -exec sed -i '' "s/${OLD_DOMAIN//./\\.}/$NEW_DOMAIN/g" {} +

# Step 2: Replace bare name
echo "[2/3] Replacing name: $OLD_NAME → $NEW_NAME"
find . -type f \( $EXTENSIONS \) $EXCLUDES \
  -exec sed -i '' "s/$OLD_NAME/$NEW_NAME/g" {} +

# Step 3: Report what still needs manual attention
echo "[3/3] Checking for split-tag brand text that sed missed..."
SPLITS=$(grep -rn "${OLD_NAME:0:${#OLD_NAME}/2}.*<span\|${OLD_NAME:0:${#OLD_NAME}/2}<" src/components/layout/ --include='*.tsx' 2>/dev/null || true)
if [ -n "$SPLITS" ]; then
  echo ""
  echo "WARNING: Found JSX split-tag brand text that needs manual fix:"
  echo "$SPLITS"
  echo ""
  echo "Change these to match your new brand split (e.g., sor<span>qua</span>)"
else
  echo "No split-tag issues found."
fi

# Check for remaining old references
REMAINING=$(grep -rn "$OLD_NAME" src/ --include='*.tsx' --include='*.ts' 2>/dev/null | grep -v node_modules || true)
if [ -n "$REMAINING" ]; then
  echo ""
  echo "WARNING: Found remaining references to '$OLD_NAME':"
  echo "$REMAINING"
else
  echo "No remaining references to '$OLD_NAME' found."
fi

echo ""
echo "=== Done. Review HOWTO_MIGRATION.md for manual steps (logo, favicon, colors, AWS resources). ==="
