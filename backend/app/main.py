"""Counterpress backend entry point.

Run from the backend/ folder:
    uvicorn app.main:app --reload --port 8000

In development the React app reaches this server through Vite's proxy
(see frontend/vite.config.ts), so the browser only ever talks to
localhost:5173 and we don't need CORS. Secrets (like the OddsPapi key,
added in Milestone 6) stay here on the server and are never sent to the
browser.
"""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from app.api.betslip import router as betslip_router
from app.api.calculator import router as calculator_router
from app.api.exposure import router as exposure_router
from app.api.markets import router as markets_router
from app.api.model_lab import router as model_lab_router
from app.api.optimizer import router as optimizer_router
from app.api.probabilities import router as probabilities_router
from app.data.market_data import MarketDataError
from app.data.oddspapi_client import OddsPapiError
from app.db import create_tables


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    # Create any missing tables when the server starts.
    # (Once the schema starts changing, we'll switch to proper migrations with Alembic.)
    create_tables()
    yield


app = FastAPI(
    title="Counterpress API",
    description="Soccer bet exposure analysis and hedge optimization.",
    version="0.2.0",
    lifespan=lifespan,
)

app.include_router(calculator_router)
app.include_router(betslip_router)
app.include_router(exposure_router)
app.include_router(optimizer_router)
app.include_router(markets_router)
app.include_router(probabilities_router)
app.include_router(model_lab_router)


@app.exception_handler(OddsPapiError)
def oddspapi_error(_request: Request, exc: OddsPapiError) -> JSONResponse:
    # The message was built without the API key (see oddspapi_client.redact).
    # 503 = not configured, 429 = quota guard, 502 = OddsPapi failed.
    return JSONResponse(status_code=exc.status_code, content={"detail": exc.message})


@app.exception_handler(MarketDataError)
def market_data_error(_request: Request, exc: MarketDataError) -> JSONResponse:
    return JSONResponse(status_code=422, content={"detail": str(exc)})
