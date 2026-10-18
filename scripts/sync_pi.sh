#!/usr/bin/env bash
# Sync this repo with a Raspberry Pi so the OpenRent scraper can run there
# overnight (independent of this machine being on) and its results can be
# pulled back afterwards.
#
# Usage:
#   scripts/sync_pi.sh push              # copy the repo to the pi
#   scripts/sync_pi.sh setup             # (first time) uv sync the scraper on the pi
#   scripts/sync_pi.sh run               # start the scraper on the pi, backgrounded, survives SSH disconnect
#   scripts/sync_pi.sh status            # is it still running? tails the log
#   scripts/sync_pi.sh stop              # stop it
#   scripts/sync_pi.sh pull              # copy scraper results back to this machine
#   scripts/sync_pi.sh cron              # set up a weekly cron job on the pi to run it automatically
#   scripts/sync_pi.sh push run          # chain steps in one call
#
# Configure via environment variables (all have defaults):
#   PI_HOST   - default raspberrypi.local
#   PI_USER   - default pi
#   PI_DIR    - remote path for the repo, default ~/landlord-radar
#
# What this does NOT do: install uv on the pi, or touch git history there.
# Run `setup` once after the first `push` to create the pi's own (ARM-native
# - .venv is never synced, see EXCLUDES below) virtualenv for the scraper.
#
# I can't reach raspberrypi.local from where I run, so this is written but
# not tested against your actual pi - check `status` after your first `run`.

set -euo pipefail

PI_HOST="${PI_HOST:-raspberrypi.local}"
PI_USER="${PI_USER:-pi}"
PI_DIR="${PI_DIR:-~/landlord-radar}"
PI_TARGET="${PI_USER}@${PI_HOST}"
SSH_OPTS=(-o ConnectTimeout=10)

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SCRAPER_DIR="openrent_hmo_scraper"
PIDFILE="${SCRAPER_DIR}/scraper.pid"
LOGFILE="${SCRAPER_DIR}/scraper.log"

# Excludes for the push direction. Notably .venv: a virtualenv built on
# this machine's architecture will not run on the pi's (nor vice versa) -
# `setup` builds the pi its own. The scraper (openrent_hmo_scraper/main.py,
# the only thing this script runs on the pi) only ever touches its own
# hmo_properties.db - it never reads anything under data/, so every one of
# these is dead weight on a pi's much smaller SD card/storage, not data it
# needs: data/epc (~26GB, the EPC bulk register cache), data/
# osopenuprn_202608_csv (~2.2GB, OS Open UPRN), and landlord_radar.duckdb*
# (~1.2GB, this pipeline's own store - the trailing `*` also catches its
# `.wal` write-ahead-log companion, which `data/landlord_radar.duckdb` alone
# would not match while a connection is open). Checked with `du -sh data/*`
# this session: these three account for essentially all of data/'s ~29GB.
EXCLUDES=(
  --exclude .git
  --exclude .venv
  --exclude __pycache__
  --exclude .pytest_cache
  --exclude '*.pyc'
  --exclude .DS_Store
  --exclude data/epc
  --exclude data/osopenuprn_202608_csv
  --exclude 'data/landlord_radar.duckdb*'
)

usage() {
  sed -n '2,25p' "${BASH_SOURCE[0]}"
  exit 1
}

check_reachable() {
  if ! ssh "${SSH_OPTS[@]}" "$PI_TARGET" true 2>/dev/null; then
    echo "Cannot reach $PI_TARGET - check PI_HOST/PI_USER and that the pi is on the network." >&2
    exit 1
  fi
}

cmd_push() {
  echo "Pushing $REPO_ROOT -> ${PI_TARGET}:${PI_DIR}"
  check_reachable
  ssh "${SSH_OPTS[@]}" "$PI_TARGET" "mkdir -p ${PI_DIR}"
  # No --delete by default: safer to leave stale files on the pi than risk
  # deleting something the exclude list didn't anticipate. Pass --delete
  # yourself (edit the rsync call below) if you want an exact mirror.
  rsync -avz --progress "${EXCLUDES[@]}" "${REPO_ROOT}/" "${PI_TARGET}:${PI_DIR}/"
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
  echo "Starting the scraper on the pi (backgrounded, survives SSH disconnect)"
  check_reachable
  ssh "${SSH_OPTS[@]}" "$PI_TARGET" "bash -lc '
    cd ${PI_DIR}/${SCRAPER_DIR}
    if [ -f ${PIDFILE##*/} ] && kill -0 \"\$(cat ${PIDFILE##*/})\" 2>/dev/null; then
      echo \"Already running (PID \$(cat ${PIDFILE##*/})). Use stop first if you want to restart.\"
      exit 1
    fi
    nohup env PYTHONUNBUFFERED=1 uv run main.py > ${LOGFILE##*/} 2>&1 < /dev/null &
    disown
    echo \$! > ${PIDFILE##*/}
    echo \"Started, PID \$(cat ${PIDFILE##*/})\"
  '"
}

cmd_status() {
  check_reachable
  ssh "${SSH_OPTS[@]}" "$PI_TARGET" "bash -lc '
    cd ${PI_DIR}/${SCRAPER_DIR}
    if [ -f ${PIDFILE##*/} ] && kill -0 \"\$(cat ${PIDFILE##*/})\" 2>/dev/null; then
      echo \"Running, PID \$(cat ${PIDFILE##*/})\"
    else
      echo \"Not running.\"
    fi
    echo \"--- last 20 log lines ---\"
    tail -n 20 ${LOGFILE##*/} 2>/dev/null || echo \"(no log yet)\"
  '"
}

cmd_stop() {
  check_reachable
  ssh "${SSH_OPTS[@]}" "$PI_TARGET" "bash -lc '
    cd ${PI_DIR}/${SCRAPER_DIR}
    if [ -f ${PIDFILE##*/} ] && kill -0 \"\$(cat ${PIDFILE##*/})\" 2>/dev/null; then
      kill \"\$(cat ${PIDFILE##*/})\" && echo \"Stopped.\"
    else
      echo \"Not running.\"
    fi
  '"
}

cmd_cron() {
  echo "Setting up weekly cron job on the Pi (runs every Monday at 2 AM)..."
  check_reachable
  ssh "${SSH_OPTS[@]}" "$PI_TARGET" "bash -lc '
    CRON_CMD=\"0 2 * * 1 bash -lc \\\"cd ${PI_DIR}/${SCRAPER_DIR} && env PYTHONUNBUFFERED=1 uv run main.py > ${LOGFILE##*/} 2>&1\\\"\"
    (crontab -l 2>/dev/null | grep -v \"uv run main.py\"; echo \"\$CRON_CMD\") | crontab -
    echo \"Cron job installed. The scraper will now run automatically every Monday at 2:00 AM.\"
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
  # --ignore-missing-args: some of these (csv/json exports, the log) may
  # not exist yet on a fresh pi - skip them rather than erroring out.
  rsync -avz --progress --ignore-missing-args \
    "${PI_TARGET}:${PI_DIR}/${SCRAPER_DIR}/hmo_properties.db" \
    "${PI_TARGET}:${PI_DIR}/${SCRAPER_DIR}/hmo_properties.csv" \
    "${PI_TARGET}:${PI_DIR}/${SCRAPER_DIR}/hmo_properties.json" \
    "${PI_TARGET}:${PI_DIR}/${SCRAPER_DIR}/${LOGFILE##*/}" \
    "${REPO_ROOT}/${SCRAPER_DIR}/"
}

if [ "$#" -eq 0 ]; then
  usage
fi

for step in "$@"; do
  case "$step" in
    push)   cmd_push ;;
    setup)  cmd_setup ;;
    run)    cmd_run ;;
    status) cmd_status ;;
    stop)   cmd_stop ;;
    pull)   cmd_pull ;;
    cron)   cmd_cron ;;
    *) echo "Unknown command: $step" >&2; usage ;;
  esac
done
