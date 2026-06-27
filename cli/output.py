from __future__ import annotations

import csv
import io
import json
import os
import sys
import textwrap
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Iterator, Optional, Sequence

from rich.console import Console, ConsoleOptions, RenderResult
from rich.live import Live
from rich.panel import Panel
from rich.progress import (
    BarColumn,
    Progress,
    ProgressColumn,
    SpinnerColumn,
    TextColumn,
    TimeElapsedColumn,
    TimeRemainingColumn,
    TaskID,
)
from rich.rule import Rule
from rich.style import Style
from rich.table import Table
from rich.text import Text
from rich.tree import Tree

NO_COLOR_ENV = "NO_COLOR"


class ColorTheme(str, Enum):
    LIGHT = "light"
    DARK = "dark"


@dataclass(frozen=True)
class ThemeTokens:
    primary: Style
    success: Style
    error: Style
    warning: Style
    muted: Style
    highlight: Style
    code: Style


LIGHT_THEME = ThemeTokens(
    primary=Style(bold=True, color="blue"),
    success=Style(color="green"),
    error=Style(color="red"),
    warning=Style(color="dark_orange"),
    muted=Style(color="grey"),
    highlight=Style(color="purple"),
    code=Style(bold=True, color="dark_cyan"),
)

DARK_THEME = ThemeTokens(
    primary=Style(bold=True, color="cornflower_blue"),
    success=Style(color="spring_green2"),
    error=Style(color="light_coral"),
    warning=Style(color="gold1"),
    muted=Style(color="grey62"),
    highlight=Style(color="medium_purple"),
    code=Style(bold=True, color="light_steel_blue"),
)

NO_COLOR_THEME = ThemeTokens(
    primary=Style(),
    success=Style(),
    error=Style(),
    warning=Style(),
    muted=Style(),
    highlight=Style(),
    code=Style(),
)


def detect_color_theme() -> ColorTheme:
    no_color = os.environ.get(NO_COLOR_ENV, "").strip()
    if no_color in ("1", "true", "yes"):
        return ColorTheme.LIGHT
    return ColorTheme.LIGHT


def get_theme(theme: ColorTheme, no_color: bool = False) -> ThemeTokens:
    if no_color:
        return NO_COLOR_THEME
    if theme == ColorTheme.LIGHT:
        return LIGHT_THEME
    return DARK_THEME


class OutputFormat(str, Enum):
    HUMAN = "human"
    JSON = "json"
    CSV = "csv"


@dataclass
class CLIContext:
    console: Console = field(default_factory=lambda: Console())
    theme: ColorTheme = ColorTheme.LIGHT
    tokens: ThemeTokens = LIGHT_THEME
    format: OutputFormat = OutputFormat.HUMAN
    verbose: bool = False
    no_color: bool = False
    config_path: Optional[str] = None

    def update_theme(self) -> None:
        self.tokens = get_theme(self.theme, self.no_color)


def create_console(no_color: bool = False, theme: ColorTheme = ColorTheme.LIGHT) -> Console:
    force_terminal: Optional[bool] = None
    if no_color:
        force_terminal = False
    return Console(force_terminal=force_terminal)


def style_text(text: str, style: Style) -> Text:
    return Text(text, style=style)


def render_table(
    ctx: CLIContext,
    title: str,
    columns: list[str],
    rows: Sequence[Sequence[str]],
    column_styles: Optional[list[Optional[Style]]] = None,
) -> None:
    if ctx.format == OutputFormat.JSON:
        keys = [c.lower().replace(" ", "_") for c in columns]
        data = [dict(zip(keys, list(row))) for row in rows]
        ctx.console.print(json.dumps(data, indent=2, default=str))
        return
    if ctx.format == OutputFormat.CSV:
        buf = io.StringIO()
        writer = csv.writer(buf)
        writer.writerow(columns)
        writer.writerows(rows)
        ctx.console.print(buf.getvalue().rstrip())
        return
    table = Table(
        title=title,
        title_style=ctx.tokens.primary,
        border_style=ctx.tokens.muted,
        header_style=Style(bold=True),
        show_lines=False,
        padding=(0, 2),
    )
    for i, col in enumerate(columns):
        style = column_styles[i] if column_styles and i < len(column_styles) else None
        table.add_column(col, style=style or ctx.tokens.muted)
    for row in rows:
        styled_row: list[Text | str] = []
        for i, cell in enumerate(row):
            style = column_styles[i] if column_styles and i < len(column_styles) else None
            if style:
                styled_row.append(Text(str(cell), style=style))
            else:
                styled_row.append(str(cell))
        table.add_row(*styled_row)
    ctx.console.print(table)


def render_tree(
    ctx: CLIContext,
    label: str,
    children: list[tuple[str, Optional[str], Optional[list[tuple[str, Optional[str]]]]]],
) -> None:
    if ctx.format != OutputFormat.HUMAN:
        flat: list[dict[str, Any]] = []
        for child_label, child_value, grandchildren in children:
            entry: dict[str, Any] = {"label": child_label}
            if child_value:
                entry["value"] = child_value
            if grandchildren:
                entry["children"] = [{"label": g[0], "value": g[1] or ""} for g in grandchildren]
            flat.append(entry)
        ctx.console.print(json.dumps(flat, indent=2, default=str))
        return
    tree = Tree(Text(label, style=ctx.tokens.primary))
    for child_label, child_value, grandchildren in children:
        if grandchildren:
            branch = tree.add(Text(child_label, style=ctx.tokens.highlight))
            for grandchild_label, grandchild_value in grandchildren:
                if grandchild_value:
                    branch.add(Text.assemble(
                        Text(grandchild_label, style=ctx.tokens.code),
                        Text(f": {grandchild_value}", style=ctx.tokens.muted),
                    ))
                else:
                    branch.add(Text(grandchild_label, style=ctx.tokens.muted))
        elif child_value:
            tree.add(Text.assemble(
                Text(child_label, style=ctx.tokens.highlight),
                Text(f": {child_value}", style=ctx.tokens.muted),
            ))
        else:
            tree.add(Text(child_label, style=ctx.tokens.muted))
    ctx.console.print(tree)


def render_json(ctx: CLIContext, data: Any) -> None:
    ctx.console.print(json.dumps(data, indent=2, default=str))


def render_csv(ctx: CLIContext, headers: list[str], rows: Sequence[Sequence[str]]) -> None:
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(headers)
    writer.writerows(rows)
    ctx.console.print(buf.getvalue().rstrip())


def print_success(ctx: CLIContext, message: str) -> None:
    if ctx.format != OutputFormat.HUMAN:
        return
    prefix = Text("\u2714 ", style=ctx.tokens.success)
    ctx.console.print(Text.assemble(prefix, Text(message)))


def print_error(
    ctx: CLIContext,
    message: str,
    cause: str = "",
    suggestion: str = "",
    context: str = "",
) -> None:
    label = Text("ERROR ", style=ctx.tokens.error)
    msg = Text(message, style=Style() if ctx.no_color else ctx.tokens.error)
    parts: list[Text] = [label, msg]
    if cause:
        parts.append(Text(f"\n  Cause: {cause}", style=ctx.tokens.muted))
    if suggestion:
        parts.append(Text(f"\n  Suggestion: {suggestion}", style=ctx.tokens.warning))
    if context:
        parts.append(Text(f"\n  Context: {context}", style=ctx.tokens.muted))
    ctx.console.print(Text.assemble(*parts))


def print_warning(
    ctx: CLIContext,
    message: str,
    detail: str = "",
    suggestion: str = "",
) -> None:
    if ctx.format != OutputFormat.HUMAN:
        return
    label = Text("WARNING ", style=ctx.tokens.warning)
    msg = Text(message, style=Style() if ctx.no_color else ctx.tokens.warning)
    parts: list[Text] = [label, msg]
    if detail:
        parts.append(Text(f"\n  {detail}", style=ctx.tokens.muted))
    if suggestion:
        parts.append(Text(f"\n  Suggestion: {suggestion}", style=ctx.tokens.highlight))
    ctx.console.print(Text.assemble(*parts))


def print_info(ctx: CLIContext, message: str) -> None:
    if ctx.format != OutputFormat.HUMAN:
        return
    ctx.console.print(Text(message, style=ctx.tokens.muted))


def print_card(
    ctx: CLIContext,
    title: str,
    content: list[tuple[str, str]],
    border_style: Optional[Style] = None,
) -> None:
    if ctx.format != OutputFormat.HUMAN:
        data = {k: v for k, v in content}
        ctx.console.print(json.dumps(data, indent=2, default=str))
        return
    if ctx.format == OutputFormat.CSV:
        buf = io.StringIO()
        writer = csv.writer(buf)
        writer.writerow(["key", "value"])
        writer.writerows(content)
        ctx.console.print(buf.getvalue().rstrip())
        return
    table = Table(
        title=title,
        title_style=ctx.tokens.primary,
        border_style=border_style or ctx.tokens.muted,
        show_header=False,
        padding=(0, 2),
        box=None,
    )
    table.add_column("Key", style=ctx.tokens.code, no_wrap=True)
    table.add_column("Value", style=Style(), no_wrap=False)
    for key, value in content:
        table.add_row(key, value)
    ctx.console.print(table)


def print_response_box(ctx: CLIContext, title: str, response: str) -> None:
    if ctx.format != OutputFormat.HUMAN:
        ctx.console.print(json.dumps({"response": response}, indent=2))
        return
    if ctx.format == OutputFormat.CSV:
        buf = io.StringIO()
        writer = csv.writer(buf)
        writer.writerow(["title", "response"])
        writer.writerow([title, response])
        ctx.console.print(buf.getvalue().rstrip())
        return
    border = ctx.tokens.primary
    lines = response.split("\n")
    max_line_len = max(len(line) for line in lines) if lines else 40
    width = min(max_line_len + 4, 120)
    top_line = "─" * (width - len(title) - 4)
    top = f"┌─ {title} {top_line}┐"
    bottom = "└" + "─" * (width - 2) + "┘"
    ctx.console.print(Text(top, style=border))
    for line in lines:
        visible_len = len(line)
        padding_count = width - visible_len - 2
        if padding_count < 0:
            padding_count = 0
        padded = line + " " * padding_count
        ctx.console.print(Text(f"│ {padded}│", style=border))
    ctx.console.print(Text(bottom, style=border))


def print_panel(
    ctx: CLIContext,
    title: str,
    content: str,
    border_style: Optional[Style] = None,
) -> None:
    if ctx.format != OutputFormat.HUMAN:
        ctx.console.print(json.dumps({title: content}, indent=2))
        return
    panel = Panel(
        Text(content, style=Style()),
        title=Text(title, style=ctx.tokens.primary),
        border_style=border_style or ctx.tokens.muted,
        padding=(1, 2),
    )
    ctx.console.print(panel)


def print_separator(ctx: CLIContext, title: str = "") -> None:
    if ctx.format != OutputFormat.HUMAN:
        return
    rule = Rule(Text(title, style=ctx.tokens.muted) if title else None, style=ctx.tokens.muted)
    ctx.console.print(rule)


def print_list(
    ctx: CLIContext,
    items: list[str],
    bullet: str = "•",
) -> None:
    if ctx.format != OutputFormat.HUMAN:
        ctx.console.print(json.dumps(items, indent=2))
        return
    for item in items:
        styled_bullet = Text(f"{bullet} ", style=ctx.tokens.muted)
        ctx.console.print(Text.assemble(styled_bullet, Text(item)))


def print_table_row(
    ctx: CLIContext,
    columns: list[str],
    styles: Optional[list[Optional[Style]]] = None,
) -> None:
    if ctx.format != OutputFormat.HUMAN:
        ctx.console.print(json.dumps(columns, indent=2))
        return
    parts: list[Text | str] = []
    for i, col in enumerate(columns):
        style = styles[i] if styles and i < len(styles) else None
        if style:
            parts.append(Text(str(col), style=style))
        else:
            parts.append(str(col))
    ctx.console.print(*parts)


@contextmanager
def spinner(ctx: CLIContext, message: str) -> Iterator[None]:
    if ctx.format != OutputFormat.HUMAN:
        yield
        return
    progress = Progress(
        SpinnerColumn(),
        TextColumn(f"[progress.description]{message}..."),
        transient=True,
        console=ctx.console,
    )
    with progress:
        yield


@contextmanager
def progress_bar(
    ctx: CLIContext,
    total: int,
    description: str = "",
    transient: bool = False,
) -> Iterator[Progress]:
    progress = Progress(
        TextColumn(f"[progress.description]{description} "),
        BarColumn(),
        TextColumn("[progress.percentage]{task.percentage:>3.0f}%"),
        TimeElapsedColumn(),
        TextColumn("•"),
        TimeRemainingColumn(),
        console=ctx.console,
        transient=transient,
    )
    with progress:
        yield progress


@contextmanager
def live_display(ctx: CLIContext, refresh_per_second: int = 4) -> Iterator[Live]:
    live = Live(
        console=ctx.console,
        refresh_per_second=refresh_per_second,
        transient=True,
    )
    with live:
        yield live


def format_timestamp(dt: Optional[datetime] = None) -> str:
    dt = dt or datetime.now(timezone.utc)
    return dt.strftime("%Y-%m-%dT%H:%M:%SZ")


def format_duration(seconds: float) -> str:
    if seconds < 0:
        return "0s"
    if seconds < 60:
        return f"{seconds:.1f}s"
    if seconds < 3600:
        m = int(seconds // 60)
        s = seconds % 60
        return f"{m}m {s:.0f}s"
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    return f"{h}h {m}m"


def format_size(bytes_: int) -> str:
    if bytes_ < 0:
        return "0 B"
    if bytes_ < 1024:
        return f"{bytes_} B"
    if bytes_ < 1024 * 1024:
        return f"{bytes_ / 1024:.1f} KB"
    if bytes_ < 1024 * 1024 * 1024:
        return f"{bytes_ / (1024 * 1024):.1f} MB"
    return f"{bytes_ / (1024 * 1024 * 1024):.1f} GB"


def truncate(text: str, max_length: int = 80, suffix: str = "...") -> str:
    if len(text) <= max_length:
        return text
    return text[: max_length - len(suffix)] + suffix


def pluralize(count: int, singular: str, plural: Optional[str] = None) -> str:
    if count == 1:
        return f"{count} {singular}"
    return f"{count} {plural or singular + 's'}"


def indent_text(text: str, level: int = 1, indent_char: str = "  ") -> str:
    prefix = indent_char * level
    return "\n".join(f"{prefix}{line}" for line in text.split("\n"))


def dict_to_table_rows(
    data: dict[str, Any],
    prefix: str = "",
    max_depth: int = 3,
    current_depth: int = 0,
) -> list[tuple[str, str]]:
    if current_depth > max_depth:
        return [(prefix or "(root)", str(data)[:100])]
    rows: list[tuple[str, str]] = []
    for key, value in data.items():
        full_key = f"{prefix}.{key}" if prefix else key
        if isinstance(value, dict) and current_depth < max_depth:
            rows.extend(dict_to_table_rows(value, full_key, max_depth, current_depth + 1))
        elif isinstance(value, list):
            items_str = ", ".join(str(v) if not isinstance(v, (dict, list)) else f"[{len(v)} items]" for v in value[:5])
            if len(value) > 5:
                items_str += f" ... (+{len(value) - 5} more)"
            rows.append((full_key, items_str))
        else:
            rows.append((full_key, str(value)))
    return rows


def format_as_json_list(items: list[dict[str, Any]]) -> str:
    return json.dumps(items, indent=2, default=str)


def check_no_color_env() -> bool:
    val = os.environ.get(NO_COLOR_ENV, "").strip().lower()
    return val in ("1", "true", "yes")


def print_mad_weights(ctx: CLIContext, weights: dict[str, float]) -> None:
    if ctx.format != OutputFormat.HUMAN:
        return
    text = Text.assemble(
        Text("MAD weights: ", style=ctx.tokens.code),
        Text(f"vision={weights.get('vision', 0):.2f} ", style=ctx.tokens.highlight),
        Text(f"text={weights.get('text', 0):.2f} ", style=ctx.tokens.primary),
        Text(f"both={weights.get('both', 0):.2f}", style=ctx.tokens.success),
    )
    ctx.console.print(text)


def print_metrics_row(
    ctx: CLIContext,
    metrics: dict[str, float],
    label_width: int = 16,
) -> None:
    if ctx.format != OutputFormat.HUMAN:
        return
    parts: list[Text] = []
    for key, value in metrics.items():
        label = key.replace("_", " ").title()
        parts.append(Text(f"{label}: ".rjust(label_width), style=ctx.tokens.code))
        parts.append(Text(f"{value:.4f}  ", style=ctx.tokens.success))
    ctx.console.print(Text.assemble(*parts))
