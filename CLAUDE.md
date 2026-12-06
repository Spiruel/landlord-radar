# CLAUDE.md

Monorepo. The backend pipeline lives in `backend/` — read `backend/CLAUDE.md`
before touching it, and run backend commands from there (`cd backend && uv sync && uv run pytest`).

`frontend/` is live on GitHub Pages, deployed automatically from `master` via
`.github/workflows/pages.yml`. It reads the static API in `frontend/api/v1/`,
`frontend/audits.json`, and images in `frontend/sv_assets/`. Run `scripts/update_site.sh`
from `master` to update published data; preview locally with `cd backend && uv run python scripts/serve_frontend.py`
and syntax-check with `node --check frontend/app.js`. Note that `backend/docs/`
is currently tracked in git separately from `frontend/`.
