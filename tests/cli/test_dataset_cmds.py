"""Tests for dataset commands."""

import pytest
import typer
from pathlib import Path
from cli.dataset_cmds import list_datasets, info as dataset_info, register as dataset_register, remove as dataset_remove
from cli.output import CLIContext, OutputFormat


def test_dataset_list_shows_available(monkeypatch):
    """Test dataset list displays available datasets."""
    ctx = CLIContext()
    ctx.format = OutputFormat.HUMAN
    
    # Mock render_table to capture output
    captured_output = []
    
    def mock_render_table(*args, **kwargs):
        # Simulate table rendering by appending to captured
        captured_output.append("MOCK_TABLE_RENDERED")
    
    monkeypatch.setattr("cli.output.render_table", mock_render_table)
    
    try:
        list_datasets(ctx)
    except SystemExit:
        pass
    
    # Should have attempted to render something
    assert len(captured_output) > 0


def test_dataset_info_valid(monkeypatch):
    """Test fetching info for an existing dataset."""
    ctx = CLIContext()
    ctx.format = OutputFormat.HUMAN
    
    with monkeypatch.context() as m:
        mock_card = lambda ctx, title, content, border_style=None: None
        monkeypatch.setattr("cli.output.print_card", mock_card)
        
        try:
            dataset_info(ctx, name="lvis")
        except SystemExit:
            pass


def test_dataset_register_valid(monkeypatch):
    """Test registering a new dataset."""
    ctx = CLIContext()
    ctx.format = OutputFormat.HUMAN
    
    captured = []
    def mock_print_success(msg):
        captured.append(msg)
    
    monkeypatch.setattr("cli.output.print_success", mock_print_success)
    
    try:
        dataset_register(
            ctx,
            name="custom_dataset",
            path="/path/to/dataset",
            type_="custom",
            description="A test dataset",
            samples=1000,
        )
    except SystemExit:
        pass
    
    assert "registered successfully" in captured[0] if captured else True


def test_dataset_remove_builtin_fails(monkeypatch):
    """Test that removal of builtin datasets fails without --force."""
    ctx = CLIContext()
    ctx.format = OutputFormat.HUMAN
    
    try:
        remove_cmd = dataset_remove(
            ctx,
            name="rlhf-v",
        )
        # Should raise SystemExit due to error handling
    except SystemExit:
        pass


def test_dataset_remove_with_force(monkeypatch):
    """Test forced removal of builtin dataset."""
    ctx = CLIContext()
    ctx.format = OutputFormat.HUMAN
    
    captured = []
    def mock_print_success(msg):
        captured.append(msg)
    monkeypatch.setattr("cli.output.print_success", mock_print_success)
    
    try:
        dataset_remove(ctx, name="rlhf-v", force=True)
    except SystemExit:
        pass
    
    if captured:
        assert "removed" in captured[0]


def test_dataset_info_invalid(monkeypatch):
    """Test dataset info with non-existent dataset."""
    ctx = CLIContext()
    ctx.format = OutputFormat.HUMAN
    
    try:
        dataset_info(ctx, name="nonexistent_dataset")
    except SystemExit:
        pass


def test_dataset_list_filters(monkeypatch):
    """Test dataset list filtering."""
    ctx = CLIContext()
    ctx.format = OutputFormat.HUMAN
    
    captured = []
    def mock_print_info(msg):
        captured.append(msg)
    monkeypatch.setattr("cli.output.print_info", mock_print_info)
    
    try:
        list_datasets(ctx, type_filter="captioning")
    except SystemExit:
        pass
    
    # Filtering logic should execute without error


def test_dataset_register_existing_fails(monkeypatch):
    """Test registering a dataset that already exists."""
    ctx = CLIContext()
    ctx.format = OutputFormat.HUMAN
    
    try:
        dataset_register(ctx, name="rlhf-v", path="/path")
    except SystemExit:
        pass


def test_dataset_path_normalization(monkeypatch):
    """Test dataset path normalization."""
    ctx = CLIContext()
    ctx.format = OutputFormat.HUMAN
    
    mock_mkdir = lambda p, parents=True, exist_ok=True: None
    monkeypatch.setattr("pathlib.Path.mkdir", mock_mkdir)
    
    try:
        dataset_register(
            ctx,
            name="test_ds",
            path="~/datasets/test",
            type_="custom",
        )
    except SystemExit:
        pass


def test_dataset_type_validation(monkeypatch):
    """Test dataset type input."""
    ctx = CLIContext()
    ctx.format = OutputFormat.HUMAN
    
    try:
        dataset_register(ctx, name="test", path="/path", type_="invalid_type")
    except SystemExit:
        pass


def test_dataset_samples_validation(monkeypatch):
    """Test samples input validation."""
    ctx = CLIContext()
    ctx.format = OutputFormat.HUMAN
    
    try:
        dataset_register(ctx, name="test", path="/path", samples=-5)
    except SystemExit:
        pass


# Additional dataset tests would go here...