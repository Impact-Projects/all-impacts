from __future__ import annotations

import sys
from typing import Optional

import typer

from cli.benchmark_cmds import compare as benchmark_compare
from cli.benchmark_cmds import export as benchmark_export
from cli.benchmark_cmds import list_runs as benchmark_list
from cli.benchmark_cmds import run as benchmark_run
from cli.completion import install_completion
from cli.config_cmds import get as config_get
from cli.config_cmds import list_keys as config_list
from cli.config_cmds import reset as config_reset
from cli.config_cmds import set_value as config_set
from cli.dataset_cmds import info as dataset_info
from cli.dataset_cmds import list_datasets
from cli.dataset_cmds import register as dataset_register
from cli.dataset_cmds import remove as dataset_remove
from cli.infer_cmds import batch as infer_batch
from cli.infer_cmds import run as infer_run
from cli.infer_cmds import stream as infer_stream
from cli.job_cmds import cancel as job_cancel
from cli.job_cmds import info as job_info
from cli.job_cmds import list_jobs
from cli.job_cmds import logs as job_logs
from cli.model_cmds import info as model_info
from cli.model_cmds import list_models
from cli.model_cmds import load as model_load
from cli.model_cmds import unload as model_unload
from cli.model_cmds import update as model_update
from cli.output import CLIContext, ColorTheme, OutputFormat, create_console, detect_color_theme, get_theme
from cli.plugin_cmds import info as plugin_info
from cli.plugin_cmds import install as plugin_install
from cli.plugin_cmds import list_plugins
from cli.plugin_cmds import remove as plugin_remove
from cli.serve_cmds import start as serve_start
from cli.serve_cmds import status as serve_status
from cli.serve_cmds import stop as serve_stop
from cli.train_cmds import cancel as train_cancel
from cli.train_cmds import list_jobs as train_list
from cli.train_cmds import logs as train_logs
from cli.train_cmds import start as train_start
from cli.utils import check_for_updates, load_config

app = typer.Typer(
    name="lmdd",
    help="LMDD Hallucination Mitigation Platform - Command Line Interface",
    no_args_is_help=True,
    rich_markup_mode="rich",
    pretty_exceptions_show_locals=False,
    pretty_exceptions_enable=False,
    add_completion=False,
    context_settings={"help_option_names": ["--help", "-h"]},
)

_model_app = typer.Typer(name="model", help="Model lifecycle: load, list, info, unload, update", no_args_is_help=True)
_infer_app = typer.Typer(name="infer", help="Run inference: run, batch, stream", no_args_is_help=True)
_train_app = typer.Typer(name="train", help="Training jobs: start, list, cancel, logs", no_args_is_help=True)
_benchmark_app = typer.Typer(name="benchmark", help="Benchmarking: run, list, compare, export", no_args_is_help=True)
_dataset_app = typer.Typer(name="dataset", help="Dataset management: list, info, register, remove", no_args_is_help=True)
_job_app = typer.Typer(name="job", help="Async job management: list, info, cancel, logs", no_args_is_help=True)
_plugin_app = typer.Typer(name="plugin", help="Plugin management: list, install, remove, info", no_args_is_help=True)
_serve_app = typer.Typer(name="serve", help="API server: start, stop, status", no_args_is_help=True)
_config_app = typer.Typer(name="config", help="Configuration: get, set, list, reset", no_args_is_help=True)

app.add_typer(_model_app)
app.add_typer(_infer_app)
app.add_typer(_train_app)
app.add_typer(_benchmark_app)
app.add_typer(_dataset_app)
app.add_typer(_job_app)
app.add_typer(_plugin_app)
app.add_typer(_serve_app)
app.add_typer(_config_app)


def _build_context(
    json_output: bool = False,
    csv_output: bool = False,
    no_color: bool = False,
    verbose: bool = False,
    config: Optional[str] = None,
    theme: str = "light",
) -> CLIContext:
    fmt = OutputFormat.HUMAN
    if json_output:
        fmt = OutputFormat.JSON
    elif csv_output:
        fmt = OutputFormat.CSV
    resolved_theme = ColorTheme.LIGHT if theme == "light" else ColorTheme.DARK
    cfg = load_config(config)
    if not no_color:
        no_color_from_cfg = cfg.get("core", {}).get("no_color", False)
        if no_color_from_cfg:
            no_color = True
    console = create_console(no_color=no_color)
    ctx = CLIContext(
        console=console,
        theme=resolved_theme,
        tokens=get_theme(resolved_theme, no_color),
        format=fmt,
        verbose=verbose,
        no_color=no_color,
        config_path=config,
    )
    return ctx


@app.callback()
def main(
    ctx: typer.Context,
    json: bool = typer.Option(False, "--json", help="Output results in JSON format"),
    csv: bool = typer.Option(False, "--csv", help="Output results in CSV format"),
    no_color: bool = typer.Option(False, "--no-color", help="Disable ANSI color output"),
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Enable verbose logging and output"),
    config: Optional[str] = typer.Option(None, "--config", "-c", help="Path to TOML config file"),
    theme: str = typer.Option("light", "--theme", "-t", help="Color theme: light (default) or dark"),
) -> None:
    ctx.obj = _build_context(
        json_output=json,
        csv_output=csv,
        no_color=no_color,
        verbose=verbose,
        config=config,
        theme=theme,
    )


@_model_app.callback(invoke_without_command=True)
def model_callback(ctx: typer.Context) -> None:
    if ctx.invoked_subcommand is None:
        from cli.model_cmds import list_models as _list
        _list(ctx.obj)


_model_app.command(name="load")(model_load)
_model_app.command(name="list")(list_models)
_model_app.command(name="info")(model_info)
_model_app.command(name="unload")(model_unload)
_model_app.command(name="update")(model_update)

_infer_app.command(name="run")(infer_run)
_infer_app.command(name="batch")(infer_batch)
_infer_app.command(name="stream")(infer_stream)

_train_app.command(name="start")(train_start)
_train_app.command(name="list")(train_list)
_train_app.command(name="cancel")(train_cancel)
_train_app.command(name="logs")(train_logs)

_benchmark_app.command(name="run")(benchmark_run)
_benchmark_app.command(name="list")(benchmark_list)
_benchmark_app.command(name="compare")(benchmark_compare)
_benchmark_app.command(name="export")(benchmark_export)

_dataset_app.command(name="list")(list_datasets)
_dataset_app.command(name="info")(dataset_info)
_dataset_app.command(name="register")(dataset_register)
_dataset_app.command(name="remove")(dataset_remove)

_job_app.command(name="list")(list_jobs)
_job_app.command(name="info")(job_info)
_job_app.command(name="cancel")(job_cancel)
_job_app.command(name="logs")(job_logs)

_plugin_app.command(name="list")(list_plugins)
_plugin_app.command(name="install")(plugin_install)
_plugin_app.command(name="remove")(plugin_remove)
_plugin_app.command(name="info")(plugin_info)

_serve_app.command(name="start")(serve_start)
_serve_app.command(name="stop")(serve_stop)
_serve_app.command(name="status")(serve_status)

_config_app.command(name="get")(config_get)
_config_app.command(name="set")(config_set)
_config_app.command(name="list")(config_list)
_config_app.command(name="reset")(config_reset)


@app.command(name="completion")
def completion(
    ctx: typer.Context,
    shell: str = typer.Argument(..., help="Shell type: bash, zsh, fish, powershell"),
) -> None:
    install_completion(ctx.obj, shell)


@app.command()
def version(ctx: typer.Context) -> None:
    from cli.output import print_info
    print_info(ctx.obj, "LMDD CLI v1.0.0")


def entry_point() -> None:
    app()


if __name__ == "__main__":
    entry_point()
