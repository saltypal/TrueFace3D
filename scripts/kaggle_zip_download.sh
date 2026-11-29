#!/usr/bin/env bash
# Download only the result zip of finished Kaggle kernels (one file is much faster than thousands), then unzip.
#   bash scripts/kaggle_zip_download.sh a:tf3d-k12-vits-train-priors b:tf3d-k11-deca-emoca-mica ...
# Waits for each kernel to finish. Output: /mnt/DataBunker/kaggle_outputs/<slug>/<zip>, extracted next to it.
OUT=/mnt/DataBunker/kaggle_outputs
declare -A OWNER=([a]=satyapaladugu [b]=satyapaladuguplus)
for item in "$@"; do
  acc=${item%%:*}; slug=${item#*:}; ref=${OWNER[$acc]}/$slug
  until s=$(kaggle-$acc kernels status "$ref" 2>&1 | grep -oE 'COMPLETE|ERROR|CANCEL_ACKNOWLEDGED|CANCELLED'); do sleep 120; done
  mkdir -p "$OUT/$slug"
  echo "$(date +%H:%M) $slug $s: downloading zip"
  for try in 1 2 3; do
    kaggle-$acc kernels output "$ref" -p "$OUT/$slug" --file-pattern '.*\.zip$' > "$OUT/$slug/zip_download.log" 2>&1 && break; sleep 60
  done
  for z in "$OUT/$slug"/*.zip; do
    [ -f "$z" ] || continue
    /mnt/DataBunker/TrueFace3D/.venv-linux/bin/python -c "import zipfile,sys; zipfile.ZipFile(sys.argv[1]).extractall(sys.argv[2])" "$z" "$OUT/$slug" \
      && echo "$(date +%H:%M) $slug: extracted $(du -sh "$z" | cut -f1)"
  done
done
echo "$(date +%H:%M) all done"
