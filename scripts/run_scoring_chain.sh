#!/usr/bin/env bash
# Detached scoring chain (survives app restarts): ViT-S fits, then the 344 error-map cache, then K11 new people.
# 5 single-threaded workers (~0.5 GB each) keep the laptop's memory safe. ViT-B is dropped.
ROOT=$(cd "$(dirname "$0")/.." && pwd); cd "$ROOT"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 FACESCAPE_C=/mnt/DataBunker/facescape_c_full
L=/mnt/DataBunker/logs; PY=/mnt/DataBunker/TrueFace3D/.venv-linux/bin/python; K=/mnt/DataBunker/kaggle_outputs; W=${WORKERS:-5}
echo "chain start $(date)" >> $L/scoring_chain.log
for d in $K/tf3d-k10-vits-e1-2/k10_vits_e1-2 $K/tf3d-k10-vits-e3-19/k10_vits_e3-19 $K/tf3d-k13-vits-e1-2/k13_vits_e1-2 $K/tf3d-k13-vits-e3-19/k13_vits_e3-19; do
  [ -d "$d/fits" ] && [ ! -f "$d/scores.csv" ] && $PY scripts/score_fits.py "$d" --workers $W > "$L/score_$(basename $d).log" 2>&1
  echo "$(date +%H:%M) scored $(basename $d)" >> $L/scoring_chain.log
done
$PY scripts/score_fits.py $K/tf3d-k11-deca-emoca-mica/k11_deca_emoca_mica --subjects 325 339 340 --workers $W > $L/score_k11.log 2>&1
echo "$(date +%H:%M) scored k11 new people" >> $L/scoring_chain.log
$PY prepared_for_demo/precompute_errors.py --models smirk vits --workers $W > $L/precompute_344b.log 2>&1
echo "chain done $(date)" >> $L/scoring_chain.log
