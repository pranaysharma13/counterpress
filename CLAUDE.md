# Counterpress

Soccer bet exposure analysis and hedge optimization. Personal/resume project.

- Backend: `backend/` (Python, FastAPI, SQLAlchemy 2.0 + SQLite, pytest + Hypothesis)
- Frontend: `frontend/` (React + TypeScript, Vite, React Router, ESLint)
- Dev: `cd backend && uvicorn app.main:app --reload --port 8000` and `cd frontend && npm run dev`
  (Vite proxies `/api` to 127.0.0.1:8000)

## Hard rules
- NEVER read, open, print, grep or otherwise access `.env` or any `.env.*` file.
- No secrets in frontend code. Never use `VITE_`-prefixed secrets, never change Vite's
  `envPrefix`, never inject values via `define`. External APIs are called only from the backend.
- Work on a branch per milestone. Never commit to `main`. Don't push or open a PR until I say so.
- Plan first: present a plan and wait for my approval before writing code.
- Don't add dependencies without asking.

## Code conventions
- Pure logic lives in `backend/app/core/` (no database or web imports). API routes stay thin.
- Settlement rule (`app/core/settlement.py`): each leg settles to win/lose/push/half_win/half_lose,
  with return multipliers odds/0/1/(odds+1)/2/0.5. Payout = stake × product of multipliers.
  Reuse it; never duplicate settlement logic.
- Money is stored in cents in the database, and API amounts are rounded with `round_money`.
- Comments explain *why*. Keep code readable for someone still learning.

## Definition of done
- `cd backend && pytest`: all pass, with no warnings
- `cd frontend && npx tsc -b && npm run lint`: clean
- New logic has tests. Prefer a property-based test that checks against a brute-force version.
