#!/usr/bin/env bash
# Routine update: bring the Pi's latest OpenRent scrape through the pipeline and
# publish it to the live site (GitHub Pages deploys frontend/ from master).
#
# Usage (from anywhere):
#   backend/scripts/update_site.sh                 # pull, pipeline, Street View, audit, commit, push
#   backend/scripts/update_site.sh --no-pull       # use the scraper DB already on this machine
#   backend/scripts/update_site.sh --no-vision     # skip the Street View batch (rebuild_site.py instead)
#   backend/scripts/update_site.sh --no-push       # stop after committing locally
#   backend/scripts/update_site.sh --registers     # also pull refreshed council registers from the pi
#
# Steps, in order (any failure stops the run before anything is published):
#   1. scripts/sync_pi.sh pull              Pi scraper DB -> openrent_hmo_scraper/hmo_properties.db
#      (+ pull-registers and sync_wdtk_registers.py with --registers)
#   2. run_openrent_pipeline.py             load listings and registers into data/landlord_radar.duckdb
#      fit_register_staleness.py            each council's export lag and grant rate (register_staleness)
#      fit_identity.py                      how often each kind of finding names the right house (identity_fit)
#      hash_advert_photos.py                photo fingerprints, so one home advertised twice is published once
#   3. run_vision_batch.py --all-flagged --street-sweep
#                                           Street View on every flagged property not yet checked
#                                           (alerts first, then the held-back ones marked "pending"); ends by rebuilding
#                                           frontend/api/v1 (the static API) and pruning unreferenced sv_assets
#   4. run_placebos.py --strict             innocent-by-construction adverts through the real pipeline,
#                                           on a copy of the store: none may publish or be accused
#      run_audits.py --strict               gate: a failing audit stops the publish (CLAUDE.md);
#                                           also writes frontend/audits.json for the About page
#      check_public_hygiene.py              verify zero raw PII leaks, valid hashes, and intact assets
#   5. commit frontend/api, sv_assets, audits.json, registers_manifest.yaml and push to origin master
#
# Must be run on master with a clean tree for the published paths: data committed on a
# side branch never reaches the site, which only deploys from master.

set -euo pipefail

BACKEND="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
REPO="$(cd "$BACKEND/.." && pwd)"
PULL=1 VISION=1 PUSH=1 REGISTERS=0
for arg in "$@"; do
  case "$arg" in
    --no-pull)   PULL=0 ;;
    --no-vision) VISION=0 ;;
    --no-push)   PUSH=0 ;;
    --registers) REGISTERS=1 ;;
    -h|--help)   sed -n '2,29p' "${BASH_SOURCE[0]}"; exit 0 ;;
    *) echo "Unknown option: $arg" >&2; exit 2 ;;
  esac
done

PUBLISHED=(frontend/api frontend/sv_assets frontend/audits.json backend/data/registers_manifest.yaml)
RUN_START=$(date +%s)
STEP_START=$RUN_START
step_done() {
  local now elapsed
  now=$(date +%s)
  elapsed=$((now - STEP_START))
  printf '  [completed in %ss]\n' "$elapsed"
}
step() {
  STEP_START=$(date +%s)
  printf '\n\033[1m== %s ==\033[0m\n' "$*"
}

cd "$REPO"
branch="$(git rev-parse --abbrev-ref HEAD)"
if [ "$branch" != "master" ]; then
  echo "On branch '$branch'. The site deploys from master only: git checkout master first." >&2
  exit 1
fi
if [ -n "$(git status --porcelain -- "${PUBLISHED[@]}")" ]; then
  echo "Uncommitted changes in published paths; commit or discard them first:" >&2
  git status --short -- "${PUBLISHED[@]}" >&2
  exit 1
fi
git pull --ff-only -q origin master

cd "$BACKEND"
if [ "$PULL" = 1 ]; then
  step "1. Pull scraper DB from the pi"
  scripts/sync_pi.sh status | head -3 || true
  scripts/sync_pi.sh pull
  if [ "$REGISTERS" = 1 ]; then
    scripts/sync_pi.sh pull-registers
    uv run python scripts/sync_wdtk_registers.py
  fi
  step_done
fi

step "2. Pipeline: listings + registers -> store"
REUSE_FLAG=""
if [ "$REGISTERS" = 0 ] && [ -f data/landlord_radar.duckdb ]; then
  if uv run python -c "
import pathlib, sys, yaml, duckdb
db = pathlib.Path('data/landlord_radar.duckdb')
man = pathlib.Path('data/registers_manifest.yaml')
db_m = db.stat().st_mtime
if man.stat().st_mtime > db_m:
    sys.exit(1)
rows = (yaml.safe_load(man.read_text()) or {}).get('registers') or []
for r in rows:
    p = pathlib.Path('data') / str(r.get('path') or '')
    if p.exists() and p.stat().st_mtime > db_m:
        sys.exit(1)
c = duckdb.connect(str(db), read_only=True)
n = c.execute('SELECT count(*) FROM registers').fetchone()[0]
c.close()
sys.exit(0 if n > 0 else 1)
"; then
    REUSE_FLAG="--reuse-registers"
  fi
fi
uv run python scripts/run_openrent_pipeline.py --epc-csv data/epc --resolve-councils --fetch-exemptions $REUSE_FLAG
# Fit register staleness and identity ceilings in parallel (both read-only on DuckDB).
uv run python scripts/fit_register_staleness.py > /dev/null &
pid_stale=$!
uv run python scripts/fit_identity.py &
pid_id=$!
wait "$pid_stale"
wait "$pid_id"
# Photo fingerprints for adverts sharing a street with another advertiser, so the export
# below publishes one home advertised twice only once (street_identity.duplicate_homes).
# A fetch failure only leaves those adverts unmerged until the next run.
uv run python scripts/hash_advert_photos.py \
  || echo "warning: hash_advert_photos.py failed; duplicate adverts may be published twice" >&2
step_done

if [ "$VISION" = 1 ]; then
  step "3. Street View batch (every unchecked flagged property) + rebuild site data"
  uv run python scripts/run_vision_batch.py --all-flagged --street-sweep
else
  step "3. Rebuild site data"
  uv run python scripts/rebuild_site.py
fi
step_done

step "4. Placebos, audits & public hygiene (strict)"
# Placebos run on an isolated APFS CoW copy while audits read the main store; merge at end.
uv run python scripts/run_placebos.py --strict &
pid_pl=$!
uv run python scripts/run_audits.py --strict --skip-placebo-merge &
pid_au=$!
wait "$pid_pl"
wait "$pid_au"
uv run python scripts/run_audits.py --strict --merge-placebo-only
uv run python scripts/check_public_hygiene.py
step_done

step "5. Publish"
cd "$REPO"
git add -A -- "${PUBLISHED[@]}"
if git diff --cached --quiet; then
  echo "Nothing new to publish."
  printf '\nTotal update_site.sh time: %ss\n' "$(($(date +%s) - RUN_START))"
  exit 0
fi
git commit -q -m "chore(data): routine update $(date +%Y-%m-%d)"
git log --oneline -1
if [ "$PUSH" = 1 ]; then
  git push origin master
  echo "Pushed. Pages deploy: gh run list --workflow pages.yml -L 1"
else
  echo "Committed locally; push with: git push origin master"
fi
step_done
printf '\nTotal update_site.sh time: %ss\n' "$(($(date +%s) - RUN_START))"
