"""ASGI entry point for running Indian ID Validator via Uvicorn/Hypercorn."""

from __future__ import annotations

import os

import uvicorn

from indian_id_validator import create_app

app = create_app()


def main() -> None:
    """Run the ASGI server using environment-configurable host/port/workers."""
    host = os.getenv("HOST", "0.0.0.0")
    port = int(os.getenv("PORT", "8000"))
    workers = int(os.getenv("WEB_CONCURRENCY", "1"))
    reload_enabled = os.getenv("RELOAD", "false").strip().lower() in {"1", "true", "yes"}
    uvicorn.run(
        "server:app",
        host=host,
        port=port,
        workers=workers,
        reload=reload_enabled,
    )


if __name__ == "__main__":
    main()
