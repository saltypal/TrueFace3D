#!/usr/bin/env bash
# Detached scoring chain (survives app restarts): ViT-S fits, then the 344 error-map cache, then K11 new people.
cd /mnt/DataBunker/TrueFace3D
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 FACESCAPE_C=/mnt/DataBunker/facescape_c_full
L=/mnt/DataBunker/logs; PY=.venv-linux/bin/python; K=/mnt/DataBunker/kaggle_outputs
for d in $K/tf3d-k10-vits-e1-2/k10_vits_e1-2 $K/tf3d-k10-vits-e3-19/k10_vits_e3-19 $K/tf3d-k13-vits-e1-2/k13_vits_e1-2 $K/tf3d-k13-vits-e3-19/k13_vits_e3-19 $K/tf3d-k10-vitb-e3-19/k10_vitb_e3-19; do
  [ -d "$d/fits" ] && [ ! -f "$d/scores.csv" ] && $PY scripts/score_fits.py "$d" --workers 6 > "$L/score_$(basename $d).log" 2>&1
done
$PY prepared_for_demo/precompute_errors.py --models smirk vits --workers 6 > $L/precompute_344b.log 2>&1
$PY scripts/score_fits.py $K/tf3d-k11-deca-emoca-mica/k11_deca_emoca_mica --subjects 325 339 340 --workers 6 > $L/score_k11.log 2>&1
echo "chain done $(date)" >> $L/scoring_chain.log
