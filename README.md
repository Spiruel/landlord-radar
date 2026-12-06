# landlord-radar

Public tool and verification pipeline cross-referencing UK OpenRent listings against council HMO/selective licensing registers, EPC records, OS Open UPRNs, PRS exemptions, and Google Street View.

- `backend/` — data acquisition (Raspberry Pi scraper + council register ingestion), address linkage, statutory triage, calibration, Street View/CLIP/DINOv2 frontage checks, end-to-end placebo & statistical audit gates, FOI tooling, and static API export. See `backend/README.md` and `backend/CLAUDE.md`.
- `frontend/` — public static web UI deployed from `master` to GitHub Pages (`.github/workflows/pages.yml`), reading `frontend/api/v1/`, `frontend/audits.json`, and `frontend/sv_assets/`.

Quick start:
```bash
cd backend && uv sync && uv run pytest   # offline unit test suite
uv run python scripts/serve_frontend.py  # local preview of frontend/
```
