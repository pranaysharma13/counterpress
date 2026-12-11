"""Counterpress backend entry point.

Run from the backend/ folder:
    uvicorn app.main:app --reload --port 8000

In development the React app reaches this server through Vite's proxy
(see frontend/vite.config.ts), so the browser only ever talks to
localhost:5173 and we don't need CORS. Secrets (like the OddsPapi key,
added in Milestone 6) stay here on the server and are never sent to the
browser.
"""

from fastapi import FastAPI

from app.api.calculator import router as calculator_router

app = FastAPI(
    title="Counterpress API",
    description="Soccer bet exposure analysis and hedge optimization.",
    version="0.1.0",
)

app.include_router(calculator_router)
