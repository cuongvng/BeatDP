#!/usr/bin/env bash
# Download the beat-annotated databases and the noise records from PhysioNet
# (Open Data Commons Attribution License v1.0):
#   data/beat/mitdb      MIT-BIH Arrhythmia Database 1.0.0
#   data/beat/svdb       MIT-BIH Supraventricular Arrhythmia Database 1.0.0
#   data/beat/incartdb   St Petersburg INCART 12-lead Arrhythmia Database 1.0.0
#   data/nstdb           MIT-BIH Noise Stress Test Database 1.0.0 (bw, ma, em only)
# Re-running resumes: complete files are skipped.
set -euo pipefail

BASE=https://physionet.org/files
ROOT="$(cd "$(dirname "$0")/.." && pwd)/data"

for db in mitdb svdb incartdb; do
  mkdir -p "$ROOT/beat/$db"
  wget -q -r -N -c -np -nH --cut-dirs=3 -R "index.html*" -P "$ROOT/beat/$db" "$BASE/$db/1.0.0/"
  echo "$db: $(ls "$ROOT/beat/$db"/*.hea | wc -l) records"
done

mkdir -p "$ROOT/nstdb"
for rec in bw ma em; do
  for ext in hea dat; do
    [ -s "$ROOT/nstdb/$rec.$ext" ] || curl -sf --retry 5 -o "$ROOT/nstdb/$rec.$ext" "$BASE/nstdb/1.0.0/$rec.$ext"
  done
done
echo "nstdb: $(ls "$ROOT/nstdb"/*.hea | wc -l) noise records"
