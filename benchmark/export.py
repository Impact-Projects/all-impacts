import csv
import json
import logging
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from benchmark.config import BenchmarkResult, BenchmarkType

logger = logging.getLogger(__name__)


class ExportEngine:
    def __init__(self, output_dir: Optional[str] = None) -> None:
        self.output_dir = output_dir or os.path.join(os.path.dirname(__file__), "exports")

    def export_json(self, results: List[BenchmarkResult], filepath: Optional[str] = None) -> str:
        path = filepath or os.path.join(self.output_dir, f"benchmark_results_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}.json")
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        data = [r.to_dict() for r in results]
        with open(path, "w") as f:
            json.dump(data, f, indent=2, default=str)
        logger.info("Exported %d results to %s", len(results), path)
        return path

    def export_csv(self, results: List[BenchmarkResult], filepath: Optional[str] = None) -> str:
        path = filepath or os.path.join(self.output_dir, f"benchmark_results_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}.csv")
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        rows: List[Dict[str, Any]] = []
        for r in results:
            flat = {"run_id": r.run_id, "benchmark_type": r.benchmark_type.value,
                    "model_id": r.model_id, "created_at": r.created_at,
                    "samples": r.samples, "errors": r.errors}
            for k, v in r.metrics.items():
                if isinstance(v, dict) and all(isinstance(x, (int, float, str)) for x in v.values()):
                    for vk, vv in v.items():
                        flat[f"{k}_{vk}"] = vv
                elif isinstance(v, (int, float, str)):
                    flat[k] = v
            rows.append(flat)
        with open(path, "w", newline="") as f:
            if rows:
                writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                writer.writeheader()
                writer.writerows(rows)
        logger.info("Exported %d results to %s", len(results), path)
        return path

    def export_markdown(self, results: List[BenchmarkResult], filepath: Optional[str] = None) -> str:
        path = filepath or os.path.join(self.output_dir, f"benchmark_results_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}.md")
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        lines: List[str] = []
        lines.append("# LMDD Benchmark Results\n")
        lines.append(f"*Generated: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')}*\n")
        for r in results:
            lines.append(f"## {r.benchmark_type.value.upper()} — {r.model_id}")
            lines.append(f"- **Run ID**: {r.run_id}")
            lines.append(f"- **Date**: {r.created_at}")
            lines.append(f"- **Samples**: {r.samples}")
            lines.append(f"- **Errors**: {r.errors}")
            lines.append(f"\n### Metrics\n")
            lines.append("| Metric | Value |")
            lines.append("|--------|-------|")
            for k, v in sorted(r.metrics.items()):
                if isinstance(v, dict):
                    for vk, vv in sorted(v.items()):
                        if isinstance(vv, (int, float)):
                            lines.append(f"| {k} {vk} | {vv} |")
                elif isinstance(v, (int, float)):
                    lines.append(f"| {k} | {v} |")
            lines.append("")
        with open(path, "w") as f:
            f.write("\n".join(lines))
        logger.info("Exported %d results to %s", len(results), path)
        return path

    def export_html(self, results: List[BenchmarkResult], filepath: Optional[str] = None) -> str:
        path = filepath or os.path.join(self.output_dir, f"benchmark_report_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}.html")
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        sections: List[str] = []
        for r in results:
            btype = r.benchmark_type.value.upper()
            metrics_rows = ""
            for k, v in sorted(r.metrics.items()):
                if isinstance(v, dict):
                    for vk, vv in sorted(v.items()):
                        if isinstance(vv, (int, float)):
                            metrics_rows += f"<tr><td>{k} {vk}</td><td>{vv}</td></tr>\n"
                elif isinstance(v, (int, float)):
                    metrics_rows += f"<tr><td>{k}</td><td>{v}</td></tr>\n"
            section = f"""
            <div class="result-card">
                <h2>{btype} &mdash; {r.model_id}</h2>
                <p><strong>Run ID:</strong> {r.run_id} | <strong>Date:</strong> {r.created_at} | <strong>Samples:</strong> {r.samples} | <strong>Errors:</strong> {r.errors}</p>
                <table>
                    <thead><tr><th>Metric</th><th>Value</th></tr></thead>
                    <tbody>{metrics_rows}</tbody>
                </table>
            </div>
            """
            sections.append(section)
        html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>LMDD Benchmark Report</title>
<style>
body {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; max-width: 960px; margin: 0 auto; padding: 2rem; background: #f5f5f5; color: #333; }}
h1 {{ border-bottom: 2px solid #4a90d9; padding-bottom: 0.5rem; }}
.result-card {{ background: white; border-radius: 8px; padding: 1rem 1.5rem; margin: 1rem 0; box-shadow: 0 1px 3px rgba(0,0,0,0.1); }}
.result-card h2 {{ margin-top: 0; color: #4a90d9; }}
table {{ width: 100%; border-collapse: collapse; margin: 0.5rem 0; }}
th, td {{ text-align: left; padding: 0.5rem; border-bottom: 1px solid #eee; }}
th {{ background: #f8f9fa; font-weight: 600; }}
tr:hover {{ background: #f0f4ff; }}
.footer {{ text-align: center; color: #888; font-size: 0.85rem; margin-top: 2rem; }}
</style>
</head>
<body>
<h1>LMDD Benchmark Report</h1>
<p><em>Generated: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')}</em></p>
{"".join(sections)}
<div class="footer">LMDD Benchmarking Suite</div>
</body>
</html>"""
        with open(path, "w") as f:
            f.write(html)
        logger.info("Exported HTML report to %s", path)
        return path

    def export_all(self, results: List[BenchmarkResult],
                   formats: Optional[List[str]] = None) -> Dict[str, str]:
        formats = formats or ["json", "csv", "md", "html"]
        exported: Dict[str, str] = {}
        fmt_map = {
            "json": self.export_json,
            "csv": self.export_csv,
            "md": self.export_markdown,
            "markdown": self.export_markdown,
            "html": self.export_html,
        }
        for fmt in formats:
            if fmt in fmt_map:
                try:
                    path = fmt_map[fmt](results)
                    exported[fmt] = path
                except Exception as e:
                    logger.error("Failed to export %s: %s", fmt, e)
        return exported
