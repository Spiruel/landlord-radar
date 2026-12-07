#!/usr/bin/env bash
# Sync this repo with a Raspberry Pi so the OpenRent scraper can run there
# overnight (independent of this machine being on) and its results can be
# pulled back afterwards.
#
# Usage:
#   scripts/sync_pi.sh push              # push lightweight scraper & register-fetch code only
#   scripts/sync_pi.sh clean             # remove stale non-scraper bloat on pi (keeps hmo_properties.db & deltas)
#   scripts/sync_pi.sh setup             # (first time) uv sync the scraper on the pi
#   scripts/sync_pi.sh run               # start the scraper on the pi, backgrounded, survives SSH disconnect
#   scripts/sync_pi.sh status            # is it still running? tails the log
#   scripts/sync_pi.sh stop              # stop it
#   scripts/sync_pi.sh pull              # copy full scraper DB back to this machine
#   scripts/sync_pi.sh pull-deltas       # copy only new delta Parquets and merge into local DB
#   scripts/sync_pi.sh cron              # set up 6-hourly incremental + weekly full cron jobs on the pi
#   scripts/sync_pi.sh registers         # refresh self-published council registers on the pi now (backgrounded)
#   scripts/sync_pi.sh registers-cron    # refresh them automatically on the 2nd of every month
#   scripts/sync_pi.sh pull-registers    # copy refreshed registers back and merge the manifest
#   scripts/sync_pi.sh push run          # chain steps in one call
#
# Configure via environment variables (all have defaults):
#   PI_HOST   - default raspberrypi.local
#   PI_USER   - default pi
#   PI_DIR    - remote path for the repo, default ~/landlord-radar
#   SCRAPER_ARGS - args passed to main.py by `run`, default "--mode incremental --tier high_confidence --max-runtime-min 340"
#   REGISTER_COUNCILS - councils for `registers`, default
#                       "nottingham camden leicester sheffield bathnes"
#                       (choices: see scripts/acquire_council_registers.py).
#                       Liverpool is left out: its LAR portal now answers
#                       scripts with an AWS WAF challenge and its robots.txt
#                       disallows all crawling.
#
# What this does NOT do: install uv on the pi, touch git history, or sync
# local DuckDB/EPC/UPRN/Street View caches or images. `push` uses a strict
# allowlist so only the lightweight scraper (~750 KB) and optional register-
# refresh helper modules ever land on the pi. Run `setup` once after `push`
# to build the pi's ARM-native virtualenv inside openrent_hmo_scraper/.venv.

set -euo pipefail

PI_HOST="${PI_HOST:-raspberrypi.local}"
PI_USER="${PI_USER:-pi}"
PI_DIR="${PI_DIR:-~/landlord-radar}"
PI_TARGET="${PI_USER}@${PI_HOST}"
SSH_OPTS=(-o ConnectTimeout=10)

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SCRAPER_DIR="openrent_hmo_scraper"
SCRAPER_ARGS="${SCRAPER_ARGS:---mode incremental --tier high_confidence --max-runtime-min 340}"
PIDFILE="${SCRAPER_DIR}/scraper.pid"
LOGFILE="${SCRAPER_DIR}/scraper.log"

# Council registers that councils publish themselves (no FOI needed). The
# fetchers only need pandas/bs4/curl_cffi/xlrd/pyyaml, so they run in a
# throwaway uv environment instead of the full backend one (torch etc. are
# too heavy for the pi).
REGISTER_COUNCILS="${REGISTER_COUNCILS:-nottingham camden leicester sheffield bathnes}"
REG_LOG="data/registers_refresh.log"
REG_PID="data/registers_refresh.pid"
REG_RUN="env PYTHONPATH=src PYTHONUNBUFFERED=1 uv run --isolated --no-project --python 3.12 --with pandas --with beautifulsoup4 --with curl-cffi --with xlrd --with openpyxl --with pyyaml python scripts/acquire_council_registers.py"
# Files each acquirer writes into data/ (see acquire_council_registers.py).
REG_FILES=(
  data/nottingham_licence_register.csv
  data/nottingham_hmo_register.xls
  data/camden_licence_register.csv
  data/leicester_licence_register.csv
  data/sheffield_licence_register.csv
  data/bathnes_licence_register.csv
  data/liverpool_licence_register.csv
)

usage() {
  sed -n '2,35p' "${BASH_SOURCE[0]}"
  exit 1
}

check_reachable() {
  if ! ssh "${SSH_OPTS[@]}" "$PI_TARGET" true 2>/dev/null; then
    echo "Cannot reach $PI_TARGET - check PI_HOST/PI_USER and that the pi is on the network." >&2
    exit 1
  fi
}

cmd_push() {
  echo "Pushing lightweight scraper allowlist -> ${PI_TARGET}:${PI_DIR}"
  check_reachable
  ssh "${SSH_OPTS[@]}" "$PI_TARGET" \
    "mkdir -p ${PI_DIR}/${SCRAPER_DIR}/src ${PI_DIR}/scripts ${PI_DIR}/src/landlord_radar ${PI_DIR}/data"

  # 1. Scraper package & targets.json only (never pushes DBs, deltas, logs, or .venv)
  rsync -avz --progress \
    --exclude '__pycache__/' \
    --exclude '*.pyc' \
    --include 'config.py' \
    --include 'main.py' \
    --include 'parser.py' \
    --include 'scraper.py' \
    --include 'storage.py' \
    --include 'pyproject.toml' \
    --include 'targets.json' \
    --include 'README.md' \
    --include '.python-version' \
    --include 'src/' \
    --include 'src/**' \
    --exclude '*' \
    "${REPO_ROOT}/${SCRAPER_DIR}/" "${PI_TARGET}:${PI_DIR}/${SCRAPER_DIR}/"

  # 2. Minimal register-refresh code for optional `registers` / `pull-registers`
  rsync -avz "${REPO_ROOT}/scripts/acquire_council_registers.py" "${PI_TARGET}:${PI_DIR}/scripts/"
  rsync -avz --exclude '__pycache__/' --exclude '*.pyc' --include '*.py' --exclude '*' \
    "${REPO_ROOT}/src/landlord_radar/" "${PI_TARGET}:${PI_DIR}/src/landlord_radar/"
  rsync -avz "${REPO_ROOT}/data/registers_manifest.yaml" "${PI_TARGET}:${PI_DIR}/data/"
}

cmd_clean() {
  echo "Cleaning non-allowlisted bloat from ${PI_TARGET}:${PI_DIR} (preserving hmo_properties.db & deltas)..."
  check_reachable
  ssh "${SSH_OPTS[@]}" "$PI_TARGET" "bash -lc '
    set -euo pipefail
    PI_ROOT=${PI_DIR}
    [ -d \"\$PI_ROOT\" ] || exit 0

    # Remove top-level non-scraper repo bloat (docs, tests, root uv workspace, caches)
    rm -rf \"\$PI_ROOT\"/{docs,tests,tools,scratchpad,desk,.venv,.pytest_cache,__pycache__}
    rm -f  \"\$PI_ROOT\"/{pyproject.toml,uv.lock,README.md,CLAUDE.md,landlord-buster-post.md,fetch.sh}

    # Remove unneeded scripts (keep only acquire_council_registers.py)
    if [ -d \"\$PI_ROOT/scripts\" ]; then
      find \"\$PI_ROOT/scripts\" -mindepth 1 -maxdepth 1 ! -name \"acquire_council_registers.py\" -exec rm -rf {} +
    fi

    # Remove all heavy DuckDB/Parquet/image/register bloat under data/ except registers_manifest.yaml
    if [ -d \"\$PI_ROOT/data\" ]; then
      find \"\$PI_ROOT/data\" -mindepth 1 -maxdepth 1 ! -name \"registers_manifest.yaml\" -exec rm -rf {} +
    fi

    # Remove stale backups/exports inside openrent_hmo_scraper/ while strictly preserving live scraper state
    SCRAPER_ROOT=\"\$PI_ROOT/${SCRAPER_DIR}\"
    if [ -d \"\$SCRAPER_ROOT\" ]; then
      rm -rf \"\$SCRAPER_ROOT/__pycache__\"
      rm -f  \"\$SCRAPER_ROOT\"/hmo_properties.db.bak.* \
             \"\$SCRAPER_ROOT\"/test.db \
             \"\$SCRAPER_ROOT\"/sample.html \
             \"\$SCRAPER_ROOT\"/hmo_properties.csv \
             \"\$SCRAPER_ROOT\"/hmo_properties.json
    fi

    du -sh \"\$PI_ROOT\" \"\$PI_ROOT\"/* 2>/dev/null || true
  '"
}

cmd_setup() {
  echo "Setting up the scraper's virtualenv on the pi (uv sync, ARM-native)"
  check_reachable
  ssh "${SSH_OPTS[@]}" "$PI_TARGET" "bash -lc '
    command -v uv >/dev/null || { echo \"uv not found on the pi - install it first: https://docs.astral.sh/uv/getting-started/installation/\"; exit 1; }
    cd ${PI_DIR}/${SCRAPER_DIR} && uv sync
  '"
}

cmd_run() {
  echo "Starting the scraper on the pi (${SCRAPER_ARGS}) (backgrounded, survives SSH disconnect)"
  check_reachable
  ssh "${SSH_OPTS[@]}" "$PI_TARGET" "bash -lc '
    cd ${PI_DIR}/${SCRAPER_DIR}
    if [ -f ${PIDFILE##*/} ] && kill -0 \"\$(cat ${PIDFILE##*/})\" 2>/dev/null; then
      echo \"Already running (PID \$(cat ${PIDFILE##*/})). Use stop first if you want to restart.\"
      exit 1
    fi
    nohup /usr/bin/flock -n ${PI_DIR}/${SCRAPER_DIR}/scraper.lock bash -lc \"export PATH=\\\"\\\$HOME/.local/bin:\\\$PATH\\\"; cd ${PI_DIR}/${SCRAPER_DIR} && exec env PYTHONUNBUFFERED=1 uv run main.py ${SCRAPER_ARGS} > ${LOGFILE##*/} 2>&1\" < /dev/null >/dev/null 2>&1 &
    disown
    echo \$! > ${PIDFILE##*/}
    echo \"Started, PID \$(cat ${PIDFILE##*/})\"
  '"
}

cmd_status() {
  check_reachable
  ssh "${SSH_OPTS[@]}" "$PI_TARGET" "bash -lc '
    cd ${PI_DIR}/${SCRAPER_DIR}
    ACTIVE_PID=\"\"
    if [ -f ${PIDFILE##*/} ] && kill -0 \"\$(cat ${PIDFILE##*/})\" 2>/dev/null; then
      ACTIVE_PID=\"\$(cat ${PIDFILE##*/})\"
    else
      ACTIVE_PID=\"\$(pgrep -f \"[o]penrent_hmo_scraper/.venv/bin/python.*main.py\" | head -n 1 || true)\"
    fi
    if [ -n \"\$ACTIVE_PID\" ]; then
      echo \"Running, PID \$ACTIVE_PID\"
    else
      echo \"Not running.\"
    fi
    if [ -f heartbeat.json ]; then
      echo \"--- heartbeat.json ---\"
      cat heartbeat.json
    fi
    echo \"--- last 20 log lines ---\"
    tail -n 20 ${LOGFILE##*/} 2>/dev/null || echo \"(no log yet)\"
  '"
}

cmd_stop() {
  check_reachable
  ssh "${SSH_OPTS[@]}" "$PI_TARGET" "bash -lc '
    cd ${PI_DIR}/${SCRAPER_DIR}
    STOP_PIDS=\"\"
    if [ -f ${PIDFILE##*/} ] && kill -0 \"\$(cat ${PIDFILE##*/})\" 2>/dev/null; then
      STOP_PIDS=\"\$(cat ${PIDFILE##*/})\"
    else
      STOP_PIDS=\"\$(pgrep -f \"[o]penrent_hmo_scraper/.venv/bin/python.*main.py\" || true)\"
    fi
    if [ -n \"\$STOP_PIDS\" ]; then
      kill \$STOP_PIDS && echo \"Stopped PID(s): \$STOP_PIDS\"
    else
      echo \"Not running.\"
    fi
  '"
}

cmd_cron() {
  echo "Setting up @reboot, 6-hourly high-confidence incremental, and weekly active full cron jobs on the Pi..."
  check_reachable
  ssh "${SSH_OPTS[@]}" "$PI_TARGET" "bash -lc '
    CRON_REBOOT=\"@reboot sleep 20 && /usr/bin/flock -n ${PI_DIR}/${SCRAPER_DIR}/scraper.lock bash -lc \\\"export PATH=\\\\\\\"\\\$HOME/.local/bin:\\\$PATH\\\\\\\"; cd ${PI_DIR}/${SCRAPER_DIR} && exec env PYTHONUNBUFFERED=1 uv run main.py --mode incremental --tier high_confidence --max-runtime-min 340 > ${LOGFILE##*/} 2>&1\\\"\"
    CRON_INC=\"0 */6 * * * /usr/bin/flock -n ${PI_DIR}/${SCRAPER_DIR}/scraper.lock bash -lc \\\"export PATH=\\\\\\\"\\\$HOME/.local/bin:\\\$PATH\\\\\\\"; cd ${PI_DIR}/${SCRAPER_DIR} && exec env PYTHONUNBUFFERED=1 uv run main.py --mode incremental --tier high_confidence --max-runtime-min 340 > ${LOGFILE##*/} 2>&1\\\"\"
    CRON_FULL=\"0 2 * * 0 /usr/bin/flock -n ${PI_DIR}/${SCRAPER_DIR}/scraper.lock bash -lc \\\"export PATH=\\\\\\\"\\\$HOME/.local/bin:\\\$PATH\\\\\\\"; cd ${PI_DIR}/${SCRAPER_DIR} && exec env PYTHONUNBUFFERED=1 uv run main.py --mode full --tier active > ${LOGFILE##*/} 2>&1\\\"\"
    (crontab -l 2>/dev/null | grep -v \"openrent_hmo_scraper\"; echo \"\$CRON_REBOOT\"; echo \"\$CRON_INC\"; echo \"\$CRON_FULL\") | crontab -
    echo \"Cron jobs installed (@reboot + 6-hourly high_confidence incremental + Sunday 02:00 active full).\"
    echo \"Current crontab:\"
    crontab -l
  '"
}

cmd_pull() {
  echo "Pulling scraper results back from ${PI_TARGET}:${PI_DIR}/${SCRAPER_DIR}"
  check_reachable
  mkdir -p "${REPO_ROOT}/${SCRAPER_DIR}"
  # Back up whatever's here locally before overwriting - the db is a
  # single binary file, so if you'd also scraped locally in parallel this
  # cannot be merged, only replaced. Never deletes anything on the pi.
  local db="${REPO_ROOT}/${SCRAPER_DIR}/hmo_properties.db"
  if [ -f "$db" ]; then
    cp "$db" "${db}.bak.$(date +%Y%m%dT%H%M%S)"
    echo "Backed up existing local hmo_properties.db before overwriting."
  fi
  # Some of these (csv/json exports, the log) may not exist yet on a fresh
  # pi. Copy the directory through include filters rather than naming each
  # file, so a missing file just matches nothing. (--ignore-missing-args
  # would do the same, but macOS's built-in rsync, openrsync, lacks it.)
  rsync -avz --progress \
    --include hmo_properties.db \
    --include hmo_properties.csv \
    --include hmo_properties.json \
    --include heartbeat.json \
    --include "${LOGFILE##*/}" \
    --exclude '*' \
    "${PI_TARGET}:${PI_DIR}/${SCRAPER_DIR}/" "${REPO_ROOT}/${SCRAPER_DIR}/"
}

cmd_pull_deltas() {
  echo "Pulling delta Parquet files from ${PI_TARGET}:${PI_DIR}/${SCRAPER_DIR}/deltas/"
  check_reachable
  mkdir -p "${REPO_ROOT}/${SCRAPER_DIR}/deltas"
  rsync -avz --progress \
    --include 'delta_*.parquet' \
    --exclude '*' \
    "${PI_TARGET}:${PI_DIR}/${SCRAPER_DIR}/deltas/" "${REPO_ROOT}/${SCRAPER_DIR}/deltas/" || true
  rsync -avz --include 'heartbeat.json' --exclude '*' \
    "${PI_TARGET}:${PI_DIR}/${SCRAPER_DIR}/" "${REPO_ROOT}/${SCRAPER_DIR}/" || true
  shopt -s nullglob
  local deltas=("${REPO_ROOT}/${SCRAPER_DIR}/deltas"/delta_*.parquet)
  shopt -u nullglob
  if [ "${#deltas[@]}" -eq 0 ]; then
    echo "No delta Parquet files found to merge."
    return 0
  fi
  (
    cd "${REPO_ROOT}/${SCRAPER_DIR}"
    uv run main.py --merge-deltas "${deltas[@]}"
  )
}

cmd_registers() {
  echo "Refreshing council registers on the pi: ${REGISTER_COUNCILS}"
  check_reachable
  ssh "${SSH_OPTS[@]}" "$PI_TARGET" "bash -lc '
    cd ${PI_DIR}
    if [ -f ${REG_PID} ] && kill -0 \"\$(cat ${REG_PID})\" 2>/dev/null; then
      echo \"Register refresh already running (PID \$(cat ${REG_PID})).\"
      exit 1
    fi
    nohup ${REG_RUN} ${REGISTER_COUNCILS} > ${REG_LOG} 2>&1 < /dev/null &
    disown
    echo \$! > ${REG_PID}
    echo \"Started, PID \$(cat ${REG_PID}). Log: ${PI_DIR}/${REG_LOG}\"
  '"
}

cmd_registers_cron() {
  echo "Setting up monthly register refresh on the pi (2nd of each month, 01:00)..."
  check_reachable
  ssh "${SSH_OPTS[@]}" "$PI_TARGET" "bash -lc '
    CRON_CMD=\"0 1 2 * * bash -lc \\\"cd ${PI_DIR} && ${REG_RUN} ${REGISTER_COUNCILS} > ${REG_LOG} 2>&1\\\"\"
    (crontab -l 2>/dev/null | grep -v \"acquire_council_registers.py\"; echo \"\$CRON_CMD\") | crontab -
    echo \"Current crontab:\"
    crontab -l
  '"
}

cmd_pull_registers() {
  echo "Pulling refreshed registers back from ${PI_TARGET}:${PI_DIR}/data"
  check_reachable
  local staging="${REPO_ROOT}/data/pi_registers"
  mkdir -p "$staging"
  # All of these live directly in data/; include filters skip any that
  # don't exist (macOS's openrsync has no --ignore-missing-args).
  local filters=()
  for f in "${REG_FILES[@]}" data/registers_manifest.yaml "${REG_LOG}"; do
    filters+=(--include "${f#data/}")
  done
  rsync -avz "${filters[@]}" --exclude '*' "${PI_TARGET}:${PI_DIR}/data/" "${staging}/"
  # Merge rather than overwrite: the local manifest may hold newer entries
  # (e.g. WDTK registers) than the pi's copy from the last push. Only take a
  # council's entry from the pi when its snapshot is newer, and move that
  # council's register file into data/ alongside it.
  (cd "$REPO_ROOT" && uv run python - "$staging" <<'PY'
import pathlib, shutil, sys, yaml
from landlord_radar.manifest import update_manifest_file
staging = pathlib.Path(sys.argv[1])
data = pathlib.Path("data")
pi_manifest = staging / "registers_manifest.yaml"
if not pi_manifest.exists():
    sys.exit("No manifest pulled from the pi - has a register refresh run there?")
local = {r["council"]: r for r in (yaml.safe_load((data / "registers_manifest.yaml").read_text()) or {}).get("registers", [])}
updates = {}
for row in (yaml.safe_load(pi_manifest.read_text()) or {}).get("registers", []):
    src = staging / row["path"]
    if not src.exists():
        continue
    if str(row["snapshot_date"]) > str(local.get(row["council"], {}).get("snapshot_date", "")):
        shutil.copy2(src, data / row["path"])
        updates[row["council"]] = {k: str(v) for k, v in row.items() if k in ("path", "snapshot_date", "wdtk_source")}
if updates:
    update_manifest_file(data / "registers_manifest.yaml", updates)
    for c, u in updates.items():
        print(f"  {c}: {u['path']} snapshot {u['snapshot_date']}")
    print("Now load them into the store: uv run python scripts/sync_wdtk_registers.py")
else:
    print("No newer registers on the pi.")
PY
  )
}

if [ "$#" -eq 0 ]; then
  usage
fi

for step in "$@"; do
  case "$step" in
    push)   cmd_push ;;
    clean)  cmd_clean ;;
    setup)  cmd_setup ;;
    run)    cmd_run ;;
    status) cmd_status ;;
    stop)   cmd_stop ;;
    pull)   cmd_pull ;;
    pull-delta|pull-deltas) cmd_pull_deltas ;;
    cron)   cmd_cron ;;
    registers)      cmd_registers ;;
    registers-cron) cmd_registers_cron ;;
    pull-registers) cmd_pull_registers ;;
    *) echo "Unknown command: $step" >&2; usage ;;
  esac
done
