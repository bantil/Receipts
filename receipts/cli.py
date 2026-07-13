from __future__ import annotations

import click
import uvicorn


@click.group()
def cli():
    """Receipts — prediction tracking CLI."""


@cli.command()
@click.option("--host", default="0.0.0.0", show_default=True)
@click.option("--port", default=8001, show_default=True)
@click.option("--reload", is_flag=True, default=False)
def serve(host: str, port: int, reload: bool):
    """Start the web dashboard."""
    uvicorn.run(
        "receipts.web.app:app",
        host=host,
        port=port,
        reload=reload,
    )


@cli.command()
def expire():
    """Mark past-deadline pending predictions as expired."""
    from receipts.db.session import get_session
    from receipts.tasks import expire_pending

    session = get_session()
    try:
        count = expire_pending(session)
        click.echo(f"Marked {count} prediction(s) as expired.")
    finally:
        session.close()
