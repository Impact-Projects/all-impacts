from __future__ import annotations

import time
from datetime import datetime, timezone
from typing import Any, Optional

import typer
from rich.text import Text

from cli.model_cmds import MODEL_STORE
from cli.output import (
    CLIContext,
    OutputFormat,
    print_card,
    print_error,
    print_info,
    print_success,
    print_warning,
    render_json,
)
from cli.utils import validate_port, validate_workers

_server_state: dict[str, Any] = {
    "running": False,
    "host": "",
    "port": 0,
    "workers": 0,
    "model": "",
    "started_at": "",
    "requests_served": 0,
    "uptime_seconds": 0.0,
    "total_errors": 0,
    "average_latency_ms": 0.0,
    "pid": 0,
}


def start(
    ctx: CLIContext,
    port: int = typer.Option(8080, "--port", "-p", help="Server port (1-65535)"),
    host: str = typer.Option("0.0.0.0", "--host", "-H", help="Bind address"),
    workers: int = typer.Option(4, "--workers", "-w", help="Number of worker processes (1-64)"),
    model: str = typer.Option("", "--model", "-m", help="Default model name to serve at startup"),
    reload: bool = typer.Option(False, "--reload", help="Enable auto-reload for development"),
    log_level: str = typer.Option("info", "--log-level", "-l", help="Log level: debug, info, warning, error"),
    cors_origins: str = typer.Option("*", "--cors-origins", help="CORS allowed origins (comma-separated)"),
    max_request_size: int = typer.Option(10, "--max-request-size", help="Max request size in MB"),
    ssl_certfile: Optional[str] = typer.Option(None, "--ssl-certfile", help="SSL certificate file path"),
    ssl_keyfile: Optional[str] = typer.Option(None, "--ssl-keyfile", help="SSL key file path"),
) -> None:
    if _server_state["running"]:
        print_error(ctx, f"Server is already running on {_server_state['host']}:{_server_state['port']}",
                     suggestion="Use 'lmdd serve stop' first, or check status with 'lmdd serve status'")
        raise typer.Exit(code=1)
    try:
        valid_port = validate_port(port)
        valid_workers = validate_workers(workers)
    except ValueError as exc:
        print_error(ctx, str(exc))
        raise typer.Exit(code=1) from exc
    if model and model not in MODEL_STORE:
        print_warning(ctx, f"Model '{model}' is not loaded",
                       detail="The server will start but no model is available for inference",
                       suggestion="Load a model with 'lmdd model load' then update with 'lmdd serve start --model <name>'")
    _server_state["running"] = True
    _server_state["host"] = host
    _server_state["port"] = valid_port
    _server_state["workers"] = valid_workers
    _server_state["model"] = model
    _server_state["started_at"] = datetime.now(timezone.utc).isoformat()
    _server_state["requests_served"] = 0
    _server_state["uptime_seconds"] = 0.0
    _server_state["total_errors"] = 0
    _server_state["average_latency_ms"] = 0.0
    _server_state["pid"] = int(time.time() * 1000) % 100000
    scheme = "https" if ssl_certfile else "http"
    if ctx.format == OutputFormat.HUMAN:
        ctx.console.print(
            Text.assemble(
                Text("Starting ", style=ctx.tokens.success),
                Text(f"{scheme}://{host}:{valid_port}", style=ctx.tokens.code),
                Text(f" with {valid_workers} workers...", style=ctx.tokens.muted),
            )
        )
        if model:
            ctx.console.print(Text(f"  Default model: {model}", style=ctx.tokens.muted))
        if reload:
            ctx.console.print(Text("  Auto-reload: enabled", style=ctx.tokens.warning))
    print_success(ctx, f"Server started on {host}:{valid_port}")


def stop(ctx: CLIContext) -> None:
    if not _server_state["running"]:
        print_error(ctx, "Server is not running")
        raise typer.Exit(code=1)
    uptime = _server_state["uptime_seconds"]
    requests = _server_state["requests_served"]
    _server_state["running"] = False
    _server_state["uptime_seconds"] = 0.0
    if ctx.format == OutputFormat.HUMAN:
        print_success(ctx, "Server stopped")
        print_info(ctx, f"Handled {requests:,} requests over {_format_uptime(uptime)}")


def status(ctx: CLIContext) -> None:
    if not _server_state["running"]:
        if ctx.format == OutputFormat.HUMAN:
            ctx.console.print(Text("Server is not running", style=ctx.tokens.warning))
            print_info(ctx, "Use 'lmdd serve start' to start the server")
        else:
            print_card(ctx, "Server Status", [("Status", "Stopped")])
        return
    uptime = (datetime.now(timezone.utc) - datetime.fromisoformat(_server_state["started_at"])).total_seconds()
    _server_state["uptime_seconds"] = round(uptime, 1)
    if ctx.format == OutputFormat.HUMAN:
        indicator = Text("\u25cf", style=ctx.tokens.success)
        url = Text(f"http://{_server_state['host']}:{_server_state['port']}", style=ctx.tokens.code)
        uptime_text = Text(f"Up {_format_uptime(uptime)}", style=ctx.tokens.muted)
        requests_text = Text(f"{_server_state['requests_served']:,} requests", style=ctx.tokens.muted)
        errors_text = Text(f"{_server_state['total_errors']} errors", style=ctx.tokens.error if _server_state['total_errors'] > 0 else ctx.tokens.muted)
        ctx.console.print(Text.assemble(indicator, " ", url, " | ", uptime_text, " | ", requests_text, " | ", errors_text))
    print_card(
        ctx,
        "Server Status",
        [
            ("Status", "Running" if _server_state["running"] else "Stopped"),
            ("Host", _server_state["host"]),
            ("Port", str(_server_state["port"])),
            ("Workers", str(_server_state["workers"])),
            ("Model", _server_state["model"] or "(none)"),
            ("PID", str(_server_state["pid"])),
            ("Uptime", _format_uptime(uptime)),
            ("Requests", f"{_server_state['requests_served']:,}"),
            ("Errors", str(_server_state["total_errors"])),
            ("Avg Latency", f"{_server_state['average_latency_ms']:.1f}ms"),
        ],
    )


def _format_uptime(seconds: float) -> str:
    seconds = max(0.0, seconds)
    if seconds < 60:
        return f"{seconds:.0f}s"
    if seconds < 3600:
        m = int(seconds // 60)
        s = int(seconds % 60)
        return f"{m}m {s}s"
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    return f"{h}h {m}m {s}s"
