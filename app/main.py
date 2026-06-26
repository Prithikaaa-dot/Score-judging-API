"""
FastAPI application entry point.
"""
from __future__ import annotations

import logging

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes.evaluate import router as evaluate_router
from app.core.config import settings
from app.core.logging import setup_logging

setup_logging()
logger = logging.getLogger(__name__)

app = FastAPI(
    title="Video Evaluator API",
    description="Automated video quality and content evaluation service.",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(evaluate_router, prefix="/v1")


@app.on_event("startup")
async def _startup():
    logger.info("Video Evaluator API starting | ENV=%s | DEVICE=%s", settings.ENV, settings.DEVICE)


@app.on_event("shutdown")
async def _shutdown():
    logger.info("Video Evaluator API shutting down.")


@app.get("/health", tags=["health"])
async def health():
    return {"status": "ok"}
