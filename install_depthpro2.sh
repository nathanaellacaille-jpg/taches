#!/usr/bin/env bash
# Installe Apple Depth Pro 2 à côté de leica_depth.py : code, environnement Python, poids.
# Usage : bash install_depthpro2.sh [s b l h]   (tailles de modèle à télécharger, défaut : s b)
set -euo pipefail
cd "$(dirname "$0")"

[ -d ml-depth-pro-2 ] || git clone -q https://github.com/apple-aiml-research/ml-depth-pro-2.git
cd ml-depth-pro-2
command -v uv >/dev/null || pip install -q uv
[ -d .venv ] || uv venv -q .venv
uv pip install -q --python .venv/bin/python -e .

declare -A FILES=(
  [s]=depthpro2-s-bgcc6f8bg3.pt [b]=depthpro2-b-xb7m9egktw.pt
  [l]=depthpro2-l-tegstu7fim.pt [h]=depthpro2-h-eivtm5w7m5.pt
)
sizes=("$@"); [ ${#sizes[@]} -gt 0 ] || sizes=(s b)
wanted=(depthpro2-fov-ew55zg4kq7.pt)
for m in "${sizes[@]}"; do wanted+=("${FILES[$m]}"); done
mkdir -p checkpoints
for f in "${wanted[@]}"; do
  [ -s "checkpoints/$f" ] || curl -fsSL -o "checkpoints/$f" \
    "https://ml-site.cdn-apple.com/models/depth-pro-2/$f"
done
echo "Depth Pro 2 prêt : ml-depth-pro-2/.venv/bin/python leica_depth.py <photo>"
