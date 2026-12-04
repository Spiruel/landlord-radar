#!/usr/bin/env python3
"""Load every register you've dropped into data/inbox/ in one go.

    uv run python scripts/ingest_inbox.py

Put each council's files in its own folder, named as on the admin page:

    data/inbox/liverpool/register.xlsx
    data/inbox/brighton-and-hove/mandatory.xlsx  additional.xlsx  selective.xlsx

For each folder this:
1. Works out the council from the folder name.
2. Finds the snapshot date (the date the council's data was true): from a
   `snapshot.txt` containing YYYY-MM-DD, else from a date in a filename,
   else it asks you. It never guesses one.
3. Parses and registers the files (scripts/add_manual_register.py), then
   loads them into the store (scripts/sync_wdtk_registers.py).
4. Moves the folder to data/inbox/_done/ so it isn't loaded twice.

A folder that fails is left where it is with the reason printed, and the
others still run. Optional `source.txt` records where the files came from.

Files saved by the browser register collector (register-collector-*.json, see the
admin page) can be left in ~/Downloads: they are moved into the right council
folder automatically. A collector file is only loaded when it covers every postcode
district of the council (and, for Croydon, both of its sites); otherwise the
districts still to search are listed and nothing is loaded, because a partial
register would make listings in the missing districts look unlicensed. Its
snapshot date is the day the first page was saved.
"""

from __future__ import annotations

import argparse
import calendar
import datetime as dt
import pathlib
import re
import shutil
import json
import subprocess
import sys

import pandas as pd

from landlord_radar.metastreet import (
    CAPTURE_FORMAT,
    capture_snapshot_date,
    capture_to_frame,
    coverage_gaps,
    hosts_for_council,
    register_for_host,
)

ROOT = pathlib.Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
INBOX = DATA_DIR / "inbox"
SUPPORTED = (".csv", ".xlsx", ".xls", ".pdf")

_MONTHS = {m.lower(): i for i, m in enumerate(calendar.month_name) if m}
_MONTHS.update({m.lower(): i for i, m in enumerate(calendar.month_abbr) if m})


def slugify(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")


def known_councils(store: pathlib.Path) -> list[str]:
    """Council names the pipeline uses (ONS names), plus every council in the manifest."""
    names: set[str] = set()
    try:
        import duckdb

        conn = duckdb.connect(str(store), read_only=True)
        try:
            for table, col in (("postcode_areas", "council"), ("epc_postcode_council", "council"), ("licences", "council")):
                try:
                    names.update(r[0] for r in conn.execute(f"SELECT DISTINCT {col} FROM {table}").fetchall() if r[0])
                except Exception:
                    pass
        finally:
            conn.close()
    except Exception:
        pass
    try:
        import yaml

        man = yaml.safe_load((DATA_DIR / "registers_manifest.yaml").read_text()) or {}
        names.update(e["council"] for e in man.get("registers") or [] if e.get("council"))
    except Exception:
        pass
    return sorted(names)


def council_for_folder(folder: str, councils: list[str]) -> str | None:
    by_slug = {slugify(c): c for c in councils}
    return by_slug.get(slugify(folder))


def dates_in_text(text: str) -> list[dt.date]:
    """Full dates written in a filename or note (day, month and year all present)."""
    found: list[dt.date] = []
    t = text.lower()
    for y, m, d in re.findall(r"(20\d\d)[-_. ](\d{1,2})[-_. ](\d{1,2})", t):
        found.append((int(y), int(m), int(d)))  # type: ignore[arg-type]
    for d, m, y in re.findall(r"(?<!\d)(\d{1,2})[-_. ](\d{1,2})[-_. ](20\d\d|\d\d)(?!\d)", t):
        yy = int(y) + (2000 if len(y) == 2 else 0)
        found.append((yy, int(m), int(d)))  # type: ignore[arg-type]
    for d, mon, y in re.findall(r"(?<!\d)(\d{1,2})(?:st|nd|rd|th)?[-_ ]+([a-z]{3,9})[-_ ,]+(20\d\d)", t):
        if mon in _MONTHS:
            found.append((int(y), _MONTHS[mon], int(d)))  # type: ignore[arg-type]
    out: list[dt.date] = []
    for y, m, d in found:  # type: ignore[misc]
        try:
            out.append(dt.date(y, m, d))
        except ValueError:
            continue
    return out


def snapshot_date_for(folder: pathlib.Path, files: list[pathlib.Path], *, interactive: bool) -> tuple[dt.date | None, str]:
    note = folder / "snapshot.txt"
    if note.exists():
        ds = dates_in_text(note.read_text())
        if ds:
            return ds[0], "snapshot.txt"
    today = dt.date.today()
    from_names = sorted({d for f in files for d in dates_in_text(f.stem) if d <= today})
    if len(from_names) == 1:
        return from_names[0], "filename"
    if interactive:
        hint = f" (filenames mention {', '.join(d.isoformat() for d in from_names)})" if from_names else ""
        while True:
            raw = input(f"  Snapshot date for {folder.name}: the date the council's data was true, YYYY-MM-DD{hint}: ").strip()
            if not raw:
                return None, "skipped"
            try:
                d = dt.date.fromisoformat(raw)
            except ValueError:
                print("  Use YYYY-MM-DD, or press Enter to skip this council.")
                continue
            if d > today:
                print("  That's in the future.")
                continue
            return d, "typed"
    return None, "no date found (add snapshot.txt with YYYY-MM-DD)"


def collect_captures(downloads: pathlib.Path | None) -> None:
    """Move register-collector files from Downloads (and the inbox root) into council folders."""
    sources = [INBOX]
    if downloads is not None and downloads.is_dir():
        sources.append(downloads)
    for src in sources:
        for f in sorted(src.glob("register-collector-*.json")):
            try:
                cap = json.loads(f.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                print(f"  ✗ {f.name}: not a readable collector file")
                continue
            reg = register_for_host(str(cap.get("host") or ""))
            council = reg.council if reg else cap.get("council")
            if not council:
                print(f"  ✗ {f.name}: doesn't say which council it is from")
                continue
            dest_dir = INBOX / slugify(council)
            dest_dir.mkdir(parents=True, exist_ok=True)
            dest = dest_dir / f.name
            if dest.exists():
                dest.unlink()
            shutil.move(str(f), dest)
            print(f"  moved {f.name} -> data/inbox/{dest_dir.name}/")


def prepare_captures(folder: pathlib.Path, council: str) -> tuple[dt.date | None, str | None, str | None]:
    """Turn collector files in a folder into one register CSV.

    Returns (snapshot date, source text, error). Nothing is written on error.
    """
    caps = []
    for f in sorted(folder.glob("register-collector-*.json")):
        try:
            cap = json.loads(f.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None, None, f"{f.name} isn't a readable collector file"
        if cap.get("format") != CAPTURE_FORMAT:
            return None, None, f"{f.name} isn't a register-collector file"
        caps.append(cap)
    if not caps:
        return None, None, None
    # Latest file per site wins (the collector keeps everything collected so far).
    by_host: dict[str, dict] = {}
    for cap in caps:
        h = str(cap.get("host"))
        if h not in by_host or str(cap.get("exported_at")) > str(by_host[h].get("exported_at")):
            by_host[h] = cap
    missing_sites = sorted(set(hosts_for_council(council)) - set(by_host))
    if missing_sites:
        return None, None, f"{council} also needs a collector file from {', '.join(missing_sites)}"
    for h, cap in by_host.items():
        gaps = coverage_gaps(cap)
        if gaps:
            more = f" and {len(gaps) - 8} more" if len(gaps) > 8 else ""
            return None, None, (f"{h} isn't complete; still to search: {'; '.join(gaps[:8])}{more}. "
                                "Open the register, finish those districts and download the file again")
    frames = [capture_to_frame(cap) for cap in by_host.values()]
    df = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    if df.empty:
        return None, None, "the collector files hold no licences the parser can read; send them to Claude"
    df.to_csv(folder / f"register-collector-{slugify(council)}.csv", index=False)
    days = [d for d in (capture_snapshot_date(c) for c in by_host.values()) if d]
    sites = ", ".join(f"https://{h}/public-register" for h in sorted(by_host))
    source = f"Public register ({sites}), searched district by district in a browser with the register collector"
    print(f"  collector: {len(df)} licences from {len(by_host)} site(s)")
    return (min(days) if days else None), source, None


def run(cmd: list[str]) -> tuple[int, str]:
    proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    return proc.returncode, (proc.stdout + proc.stderr).strip()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--store", type=pathlib.Path, default=DATA_DIR / "landlord_radar.duckdb")
    ap.add_argument("--no-input", action="store_true", help="Never ask for a date; skip folders without one")
    ap.add_argument("--downloads", type=pathlib.Path, default=pathlib.Path.home() / "Downloads",
                    help="Where to look for register-collector files (default ~/Downloads)")
    ap.add_argument("--only", default=None, help="Load just this council folder (its name under data/inbox/)")
    args = ap.parse_args()

    INBOX.mkdir(parents=True, exist_ok=True)
    collect_captures(args.downloads)
    folders = sorted(p for p in INBOX.iterdir() if p.is_dir() and not p.name.startswith(("_", "."))
                     and (args.only is None or p.name == args.only))
    loose = [p for p in INBOX.iterdir() if p.is_file() and p.suffix.lower() in SUPPORTED]
    if loose:
        print("These files are loose in data/inbox/; move each into its council's folder (names on the admin page):")
        for p in loose:
            print(f"  {p.name}")
    if not folders:
        print("Nothing to load: data/inbox/ has no council folders.")
        return 0 if not loose else 1

    councils = known_councils(args.store)
    interactive = sys.stdin.isatty() and not args.no_input
    done, failed = [], []
    for folder in folders:
        print(f"\n== {folder.name}")
        council = council_for_folder(folder.name, councils)
        if council is None:
            failed.append((folder.name, "folder name doesn't match a council; use the folder name shown on the admin page"))
            print(f"  ✗ {failed[-1][1]}")
            continue
        cap_snap, cap_source, cap_error = prepare_captures(folder, council)
        if cap_error:
            failed.append((folder.name, cap_error))
            print(f"  ✗ {cap_error}")
            continue
        files = sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in SUPPORTED)
        other = sorted(p.name for p in folder.iterdir() if p.is_file() and p.suffix.lower() not in SUPPORTED
                       and p.name not in ("snapshot.txt", "source.txt") and not p.name.startswith(".")
                       and not p.name.startswith("register-collector-"))
        if not files:
            why = "no CSV, Excel or PDF files" + (f" (found {', '.join(other)}; send those to Claude)" if other else "")
            failed.append((folder.name, why))
            print(f"  ✗ {why}")
            continue
        if cap_snap is not None and not (folder / "snapshot.txt").exists():
            snap, how = cap_snap, "the day the collector saved the first page"
        else:
            snap, how = snapshot_date_for(folder, files, interactive=interactive)
        if snap is None:
            failed.append((folder.name, how))
            print(f"  ✗ {how}")
            continue
        print(f"  council: {council} | snapshot date: {snap.isoformat()} (from {how}) | files: {', '.join(f.name for f in files)}")
        source = ((folder / "source.txt").read_text().strip() if (folder / "source.txt").exists()
                  else cap_source or "Manual download via data/inbox")

        code, out = run([sys.executable, "scripts/add_manual_register.py", "--council", council,
                         "--snapshot-date", snap.isoformat(), "--source", source, "--store", str(args.store),
                         "--file", *[str(f) for f in files]])
        print("  " + out.replace("\n", "\n  "))
        if code != 0:
            failed.append((folder.name, "couldn't parse the files (see above); send them to Claude"))
            continue
        code, out = run([sys.executable, "scripts/sync_wdtk_registers.py", "--councils", council, "--no-mcp",
                         "--store", str(args.store)])
        tail = "\n".join(out.splitlines()[-6:])
        print("  " + tail.replace("\n", "\n  "))
        if code != 0:
            failed.append((folder.name, "registered, but loading into the store failed (see above)"))
            continue
        dest = INBOX / "_done" / f"{folder.name}_{snap.isoformat()}"
        if dest.exists():
            shutil.rmtree(dest)
        shutil.move(str(folder), dest)
        done.append((council, snap))
        print(f"  ✓ loaded; files moved to data/inbox/_done/{dest.name}")

    print("\nSummary")
    for council, snap in done:
        print(f"  ✓ {council} ({snap.isoformat()})")
    for name, why in failed:
        print(f"  ✗ {name}: {why}")
    if done:
        print("\nNext: ask Claude to \"rebuild the export and publish the site\".")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
