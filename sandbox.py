"""Execute generated experiments and require a machine-readable final result line."""

import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Any
from uuid import uuid4


SANDBOX_ROOT = Path(__file__).resolve().parent / "sandbox"
DEFAULT_TIMEOUT_SECONDS = 600
MAX_LOG_CHARS = 8000
RESULTS_PREFIX = "RESULTS_JSON:"


def run_script(
    code: str,
    params: dict[str, Any] | None = None,
    timeout_seconds: int = DEFAULT_TIMEOUT_SECONDS,
) -> dict[str, Any]:
    """Write and run one generated script in a unique sandbox directory."""
    run_id = uuid4().hex
    run_directory = SANDBOX_ROOT / run_id
    run_directory.mkdir(parents=True, exist_ok=False)
    script_path = run_directory / "experiment.py"
    script_path.write_text(code, encoding="utf-8")

    command = [sys.executable, str(script_path), json.dumps(params or {})]
    environment = {**os.environ, "PYTHONIOENCODING": "utf-8"}
    try:
        completed = subprocess.run(
            command,
            cwd=run_directory,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=environment,
            timeout=timeout_seconds,
        )
    except subprocess.TimeoutExpired as exc:
        return {
            "ok": False,
            "run_id": run_id,
            "returncode": None,
            "results": None,
            "stdout": trim_log(exc.stdout),
            "stderr": trim_log(exc.stderr),
            "error": f"Experiment timed out after {timeout_seconds} seconds.",
        }

    raw_stdout = completed.stdout or ""
    raw_stderr = completed.stderr or ""
    stdout = trim_log(raw_stdout)
    stderr = trim_log(raw_stderr)
    if completed.returncode != 0:
        return {
            "ok": False,
            "run_id": run_id,
            "returncode": completed.returncode,
            "results": None,
            "stdout": stdout,
            "stderr": stderr,
            "error": "Experiment exited with a non-zero status.",
        }

    results, parse_error = parse_results(raw_stdout)
    return {
        "ok": parse_error is None,
        "run_id": run_id,
        "returncode": completed.returncode,
        "results": results,
        "stdout": stdout,
        "stderr": stderr,
        "error": parse_error,
    }


def parse_results(stdout: str) -> tuple[dict[str, Any] | None, str | None]:
    """Parse the required final non-empty ``RESULTS_JSON: {...}`` output line."""
    lines = [line.strip() for line in (stdout or "").splitlines() if line.strip()]
    if not lines:
        return None, "Experiment did not print RESULTS_JSON output."

    final_line = lines[-1]
    if not final_line.startswith(RESULTS_PREFIX):
        return None, "The final output line must begin with RESULTS_JSON:."
    try:
        parsed = json.loads(final_line[len(RESULTS_PREFIX) :].strip())
    except json.JSONDecodeError as exc:
        return None, f"RESULTS_JSON is not valid JSON: {exc.msg}."
    if not isinstance(parsed, dict):
        return None, "RESULTS_JSON must contain a JSON object."
    return parsed, None


def trim_log(value: str | bytes | None) -> str:
    """Keep only the useful tail while safely handling Windows subprocess output."""
    if value is None:
        return ""
    if isinstance(value, bytes):
        value = value.decode("utf-8", errors="replace")
    return value[-MAX_LOG_CHARS:]
