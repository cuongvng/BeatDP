#!/usr/bin/env bash
# Download the external validation sets into data/external/.
#
# Set definitions follow the PhysioNet/CinC Challenge 2021 (v1.0.3, CC BY 4.0):
# PTB-XL, Georgia, Chapman-Shaoxing, Ningbo. CPSC-Extra is excluded on purpose
# (CPSC-derived; overlaps the development source).
#
# Sources (PhysioNet throttles direct downloads to ~10 files/s, so the bulky
# sets come from PhysioNet's open-data mirror on AWS S3, via prepare/s3_mirror.py):
#   georgia/            Challenge copy, PhysioNet direct (only source).
#   ecg-arrhythmia/     Chapman-Shaoxing + Ningbo source database (Zheng et al.,
#                       PhysioNet ecg-arrhythmia 1.0.0), S3 mirror. Challenge
#                       record IDs are the same JSxxxxx files (signals verified
#                       byte-identical); set membership is taken from the
#                       Challenge listings (challenge_lists/).
#   ptb-xl/             PTB-XL 1.0.3 records500 + ptbxl_database.csv, S3 mirror.
# Labels are checked against a sample of Challenge headers (prepare/external.py).
#
# Downloads are atomic (.part then rename) and resumable.
# Usage: ./download_external.sh [georgia|lists|ecg-arrhythmia|ptb-xl ...]
set -euo pipefail

CH=https://physionet.org/files/challenge-2021/1.0.3/training
ROOT="$(cd "$(dirname "$0")/.." && pwd)/data/external"
PARALLEL=${PARALLEL:-64}
PARTS=("$@")
[ ${#PARTS[@]} -eq 0 ] && PARTS=(lists ecg-arrhythmia ptb-xl georgia)
PY=${PY:-python}
MIRROR=("$PY" "$(cd "$(dirname "$0")/.." && pwd)/prepare/s3_mirror.py")

challenge_list() {   # $1 = Challenge set name -> $ROOT/challenge_lists/$1.txt (g*/ID.ext)
  mkdir -p "$ROOT/challenge_lists"
  local f="$ROOT/challenge_lists/$1.txt"
  [ -s "$f" ] && return
  for g in $(curl -s "$CH/$1/" | grep -o 'href="g[0-9]*/"' | sed 's|href="\(g[0-9]*\)/"|\1|'); do
    curl -s "$CH/$1/$g/" | grep -o 'href="[A-Za-z0-9_]*\.\(hea\|mat\)"' | sed "s|href=\"\(.*\)\"|$g/\1|"
  done > "$f.tmp" && mv "$f.tmp" "$f"
}

for p in "${PARTS[@]}"; do
  case "$p" in
    lists)
      for s in ptb-xl georgia chapman_shaoxing ningbo; do challenge_list "$s"; done
      wc -l "$ROOT"/challenge_lists/*.txt ;;
    ecg-arrhythmia)
      "${MIRROR[@]}" ecg-arrhythmia/1.0.0/ "$ROOT/ecg-arrhythmia" ;;
    ptb-xl)
      "${MIRROR[@]}" ptb-xl/1.0.3/ "$ROOT/ptb-xl" --exclude records100/ ;;
    georgia)
      challenge_list georgia
      mkdir -p "$ROOT/georgia" && cd "$ROOT/georgia"
      cut -d/ -f1 "$ROOT/challenge_lists/georgia.txt" | sort -u | xargs mkdir -p
      for ext in hea mat; do
        grep "\.$ext\$" "$ROOT/challenge_lists/georgia.txt" | xargs -P "$PARALLEL" -I{} sh -c \
          "[ -s '{}' ] || { curl -sf --retry 5 --retry-delay 2 -o '{}.part' '$CH/georgia/{}' && mv '{}.part' '{}'; }"
      done
      echo "georgia: headers $(ls g*/*.hea | wc -l), signals $(ls g*/*.mat | wc -l)" ;;
  esac
done
