#!/usr/bin/env bash
set -euo pipefail

bg_dir="${1:-bg}"
mode="${2:---dry-run}"

if [[ ! -d "$bg_dir" ]]; then
  echo "Background directory not found: $bg_dir" >&2
  exit 1
fi

if [[ "$mode" != "--dry-run" && "$mode" != "--delete" ]]; then
  echo "Usage: $0 [bg-dir] [--dry-run|--delete]" >&2
  exit 1
fi

invalid=0
deleted=0

while IFS= read -r -d '' path; do
  extension="$(printf '%s' "${path##*.}" | tr '[:upper:]' '[:lower:]')"
  case "$extension" in
    jpg|jpeg) expected_mime="image/jpeg" ;;
    png) expected_mime="image/png" ;;
    *) continue ;;
  esac

  actual_mime="$(file -b --mime-type "$path" 2>/dev/null || true)"
  decodable=true
  if command -v sips >/dev/null 2>&1; then
    sips -g pixelWidth -g pixelHeight "$path" >/dev/null 2>&1 || decodable=false
  fi

  if [[ "$actual_mime" != "$expected_mime" || "$decodable" != true ]]; then
    invalid=$((invalid + 1))
    echo "INVALID [$actual_mime, .$extension]: $path"
    if [[ "$mode" == "--delete" ]]; then
      rm -- "$path"
      deleted=$((deleted + 1))
    fi
  fi
done < <(find "$bg_dir" -type f \( -iname '*.jpg' -o -iname '*.jpeg' -o -iname '*.png' \) -print0)

echo "Invalid images: $invalid"
if [[ "$mode" == "--delete" ]]; then
  echo "Deleted images: $deleted"
else
  echo "Dry run only. Re-run with: $0 \"$bg_dir\" --delete"
fi
