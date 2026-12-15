#!/usr/bin/env bash
# Download the original CPSC2018 training records (PhysioNet/CinC Challenge
# 2021 copy, CC BY 4.0) into data/cpsc2018_raw/g1..g7.
# PhysioNet throttles each connection (~20 KB/s), so files are fetched in
# parallel. Re-running resumes: files already complete are skipped.
# Afterwards run: python -m prepare.cpsc_raw
set -euo pipefail

BASE=https://physionet.org/files/challenge-2021/1.0.3/training/cpsc_2018
DEST="$(cd "$(dirname "$0")/.." && pwd)/data/cpsc2018_raw"
PARALLEL=${PARALLEL:-48}

mkdir -p "$DEST" && cd "$DEST"
mkdir -p g1 g2 g3 g4 g5 g6 g7

if [ ! -s filelist.txt ]; then
  for g in g1 g2 g3 g4 g5 g6 g7; do
    curl -s "$BASE/$g/" | grep -o 'href="A[0-9]*\.\(hea\|mat\)"' | sed "s|href=\"\(.*\)\"|$g/\1|"
  done > filelist.txt
fi

xargs -P "$PARALLEL" -I{} sh -c "[ -s '{}' ] || curl -s --retry 5 --retry-delay 2 -o '{}' '$BASE/{}'" < filelist.txt

echo "headers: $(ls g*/*.hea | wc -l) / $(grep -c '\.hea' filelist.txt)"
