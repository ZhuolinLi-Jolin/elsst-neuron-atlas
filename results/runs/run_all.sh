set -e
cd "$(dirname "$0")/../.."
PY="${PYTHON:-python}"
sha256sum -c <(sed -n 's/^\([0-9a-f]\{64\}\)  \(.*\)$/\1  \2/p' lexicon/FROZEN.txt)
"$PY" -I scripts/check_wiring.py r
for spec in "jpp" "r" "logit"; do
  echo "=== score $spec $(date +%T)"
  "$PY" -I scripts/score.py --lens $spec --out results/runs/$spec.npz
done
echo "=== score logit31 $(date +%T)"
"$PY" -I scripts/score.py --lens logit --layers 31 --out results/runs/logit31.npz
echo "=== assign $(date +%T)"
"$PY" -I scripts/assign.py --main results/runs/jpp.npz --compare results/runs/r.npz results/runs/logit.npz --l31 results/runs/logit31.npz --outdir results
"$PY" -I scripts/name_atlas.py
"$PY" -I scripts/report.py --resultdir results
echo "=== done $(date +%T)"
