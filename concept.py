"""Verification-first concept experiments for Replicator's non-paper path."""

import argparse
import json
import re
import sys
from typing import Any

from agent import (
    MAX_RETRIES,
    ensure_parameter_prelude,
    execution_error,
    parse_json_response,
    strip_code_fence,
    validate_generated_script,
)
from client import chat
from sandbox import run_script


SPEC_ID_RE = re.compile(r"^[a-z][a-z0-9_]*$")
VALID_OPERATORS = {"<", "<=", ">", ">=", "abs<", "abs<="}


def build_concept_lab(concept: str, max_retries: int = MAX_RETRIES) -> dict[str, Any]:
    """Commit a spec, then generate and verify one runnable concept experiment."""
    if max_retries < 1:
        raise ValueError("max_retries must be at least 1.")
    normalized_concept = concept.strip()
    if not normalized_concept:
        raise ValueError("A concept is required.")

    spec = generate_spec(normalized_concept)
    previous_code = ""
    previous_error = ""
    for attempt in range(1, max_retries + 1):
        code = generate_concept_code(
            normalized_concept, spec, previous_code, previous_error
        )
        validation_error = validate_generated_script(code, "plot_data")
        if validation_error:
            previous_code = code
            previous_error = validation_error
            continue

        execution = run_script(code)
        if not execution["ok"]:
            previous_code = code
            previous_error = execution_error(execution)
            continue

        check_results, result_error = read_check_results(execution["results"], spec)
        if result_error:
            previous_code = code
            previous_error = result_error
            continue
        if all(check_results.values()):
            return {
                "status": "approved",
                "concept": normalized_concept,
                "spec": spec,
                "code": code,
                "results": execution["results"],
                "check_results": check_results,
                "attempts": attempt,
                "run_id": execution["run_id"],
            }

        previous_code = code
        previous_error = failed_checks_error(check_results, spec)

    return {
        "status": "verification_failed",
        "concept": normalized_concept,
        "spec": spec,
        "code": previous_code,
        "attempts": max_retries,
        "last_error": previous_error,
    }


def generate_spec(concept: str) -> dict[str, Any]:
    """Request a numeric experiment spec before any executable code is requested."""
    response = chat(
        [
            {
                "role": "system",
                "content": (
                    "You design small, honest computational experiments for students. "
                    "Return only valid JSON, never Markdown or Python code."
                ),
            },
            {"role": "user", "content": build_spec_prompt(concept)},
        ],
        temperature=0,
        max_tokens=2500,
    )
    payload = parse_json_response(response)
    if not isinstance(payload, dict):
        raise RuntimeError("The concept planner did not return a JSON object.")
    return validate_spec(payload)


def generate_concept_code(
    concept: str,
    spec: dict[str, Any],
    previous_code: str,
    previous_error: str,
) -> str:
    """Generate or repair a script that implements a previously committed spec."""
    if previous_code:
        prompt = f"""Repair this concept experiment. Return only the complete replacement
Python file, without a Markdown fence. The exact approved spec cannot change.

Concept: {concept}
Spec:
{json.dumps(spec, indent=2)}

Script contract:
{concept_script_contract()}

Previous script:
```python
{previous_code}
```

Observed failure:
{previous_error}"""
    else:
        prompt = f"""Write a self-contained Python experiment for this already-approved
concept spec. Return only the complete Python file, without a Markdown fence.
Do not change the spec or weaken any check.

Concept: {concept}
Spec:
{json.dumps(spec, indent=2)}

Script contract:
{concept_script_contract()}"""

    response = chat(
        [
            {
                "role": "system",
                "content": "You write compact, deterministic scientific Python experiments.",
            },
            {"role": "user", "content": prompt},
        ],
        temperature=0.1,
        max_tokens=3500,
    )
    return ensure_parameter_prelude(strip_code_fence(response))


def build_spec_prompt(concept: str) -> str:
    return f"""Design a runnable teaching experiment for: {concept!r}.

Return exactly this JSON object and no code:
{{
  "experiment": "what will be simulated and why it demonstrates the concept",
  "sliders": [
    {{"name": "snake_case_param", "min": 1, "max": 100, "default": 30}}
  ],
  "checks": [
    {{
      "id": "unique_snake_case_check",
      "description": "plain-language numeric condition",
      "metric": "machine_readable_metric_name",
      "operator": "<|<=|>|>=|abs<|abs<=",
      "threshold": 0.0
    }}
  ],
  "what_to_notice": "one or two sentences for the student"
}}

Rules:
- Commit to the experiment and numeric pass/fail checks before writing code.
- Include exactly 2 to 4 numeric sliders. Each has a unique snake_case name,
  numeric min/max/default, and min <= default <= max.
- Include exactly 2 to 4 checks with unique snake_case IDs. Every check needs a
  calculable metric, one listed operator, and a numeric threshold.
- Choose deterministic CPU calculations that finish in under five minutes.
- The checks must pass at the defaults for a sound experiment, but they must be
  meaningful evidence rather than tautologies.
- The later script will report booleans under these exact check IDs.

Concept-specific guidance:
{concept_guidance(concept)}"""


def concept_guidance(concept: str) -> str:
    """Add high-value guardrails where a generic experiment would be misleading."""
    if "central limit" in concept.casefold():
        return """Use an explicitly skewed, non-normal population such as an exponential
distribution; do not use a Gaussian population. Include checks showing high source
skewness, lower skewness for sample means, and sample-mean spread close to the
theoretical standard error at the default slider values."""
    return "Demonstrate the concept's distinctive mechanism; do not assume the conclusion."


def concept_script_contract() -> str:
    return """- Use a fixed random seed and CPU-only libraries.
- Begin exactly with these three lines:
  import json
  import sys
  params = json.loads(sys.argv[1]) if len(sys.argv) > 1 else {}
- Read every slider from params with its spec default as fallback.
- Do not use argparse, input(), or plt.show().
- Build JSON-serializable plot data under the exact key "plot_data".
- Keep each plot-data series to at most 300 values so it remains responsive.
- Return every numeric measurement under "metrics" and every spec check as a
  literal true/false value under "checks" with the exact check IDs.
- Convert NumPy scalars before building results: use float(value) for metrics
  and bool(condition) for every check so json.dumps can serialize the object.
- Implement the spec's numeric operators and thresholds; never hardcode checks
  to true.
- Do not define main() or add an if __name__ == "__main__" block.
- The exact final non-empty line must be:
  print("RESULTS_JSON:", json.dumps(results))"""


def validate_spec(payload: dict[str, Any]) -> dict[str, Any]:
    """Validate the pre-code contract so the model cannot revise it later."""
    experiment = require_nonempty_text(payload.get("experiment"), "experiment")
    what_to_notice = require_nonempty_text(payload.get("what_to_notice"), "what_to_notice")
    sliders = validate_sliders(payload.get("sliders"))
    checks = validate_checks(payload.get("checks"))
    return {
        "experiment": experiment,
        "sliders": sliders,
        "checks": checks,
        "what_to_notice": what_to_notice,
    }


def validate_sliders(value: Any) -> list[dict[str, float | str]]:
    if not isinstance(value, list) or not 2 <= len(value) <= 4:
        raise RuntimeError("A concept spec needs 2 to 4 sliders.")
    sliders = []
    seen_names = set()
    for index, slider in enumerate(value, start=1):
        if not isinstance(slider, dict):
            raise RuntimeError(f"Slider {index} is not an object.")
        name = require_identifier(slider.get("name"), f"slider {index} name")
        if name in seen_names:
            raise RuntimeError(f"Duplicate slider name {name!r}.")
        seen_names.add(name)
        minimum = require_number(slider.get("min"), f"slider {name} min")
        maximum = require_number(slider.get("max"), f"slider {name} max")
        default = require_number(slider.get("default"), f"slider {name} default")
        if minimum >= maximum:
            raise RuntimeError(f"Slider {name} needs min < max.")
        if not minimum <= default <= maximum:
            raise RuntimeError(f"Slider {name} default must be within its range.")
        sliders.append({"name": name, "min": minimum, "max": maximum, "default": default})
    return sliders


def validate_checks(value: Any) -> list[dict[str, float | str]]:
    if not isinstance(value, list) or not 2 <= len(value) <= 4:
        raise RuntimeError("A concept spec needs 2 to 4 numeric checks.")
    checks = []
    seen_ids = set()
    for index, check in enumerate(value, start=1):
        if not isinstance(check, dict):
            raise RuntimeError(f"Check {index} is not an object.")
        check_id = require_identifier(check.get("id"), f"check {index} id")
        if check_id in seen_ids:
            raise RuntimeError(f"Duplicate check id {check_id!r}.")
        seen_ids.add(check_id)
        operator = check.get("operator")
        if operator not in VALID_OPERATORS:
            raise RuntimeError(f"Check {check_id} has an invalid numeric operator.")
        checks.append(
            {
                "id": check_id,
                "description": require_nonempty_text(
                    check.get("description"), f"check {check_id} description"
                ),
                "metric": require_identifier(
                    check.get("metric"), f"check {check_id} metric"
                ),
                "operator": operator,
                "threshold": require_number(
                    check.get("threshold"), f"check {check_id} threshold"
                ),
            }
        )
    return checks


def read_check_results(
    results: dict[str, Any] | None, spec: dict[str, Any]
) -> tuple[dict[str, bool] | None, str | None]:
    """Accept only executed booleans for every precommitted check."""
    if not isinstance(results, dict):
        return None, "Sandbox did not return a results object."
    if not isinstance(results.get("plot_data"), (dict, list)):
        return None, "RESULTS_JSON must include JSON-serializable plot_data."
    checks = results.get("checks")
    if not isinstance(checks, dict):
        return None, "RESULTS_JSON must contain a checks object."
    expected_ids = [check["id"] for check in spec["checks"]]
    missing_ids = [check_id for check_id in expected_ids if check_id not in checks]
    if missing_ids:
        return None, "RESULTS_JSON is missing check IDs: " + ", ".join(missing_ids)
    if set(checks) != set(expected_ids):
        return None, "RESULTS_JSON checks must match the committed spec exactly."
    if any(type(checks[check_id]) is not bool for check_id in expected_ids):
        return None, "Each RESULTS_JSON check must be a literal true/false value."
    return {check_id: checks[check_id] for check_id in expected_ids}, None


def failed_checks_error(check_results: dict[str, bool], spec: dict[str, Any]) -> str:
    failed_ids = [check_id for check_id, passed in check_results.items() if not passed]
    descriptions = {
        check["id"]: check["description"] for check in spec["checks"]
    }
    detail = "; ".join(f"{check_id}: {descriptions[check_id]}" for check_id in failed_ids)
    return f"The script executed, but these committed checks failed: {detail}"


def require_identifier(value: Any, name: str) -> str:
    if not isinstance(value, str) or not SPEC_ID_RE.fullmatch(value):
        raise RuntimeError(f"{name} must be unique snake_case.")
    return value


def require_nonempty_text(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise RuntimeError(f"{name} must be non-empty text.")
    return value.strip()


def require_number(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise RuntimeError(f"{name} must be numeric.")
    return float(value)


def format_lab_report(lab: dict[str, Any]) -> str:
    """Format the terminal evidence needed before a lab is served."""
    lines = [f"Concept lab: {lab['concept']}", "Spec JSON:", json.dumps(lab["spec"], indent=2)]
    lines.append(f"Status: {lab['status']}")
    lines.append(f"Attempts: {lab['attempts']}")
    if lab["status"] == "approved":
        lines.append("Check results:")
        for check_id, passed in lab["check_results"].items():
            lines.append(f"- {check_id}: {passed}")
    else:
        lines.append("Last error: " + lab["last_error"])
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="Build and verify a concept lab.")
    parser.add_argument("concept", help="Concept to demonstrate")
    parser.add_argument("--retries", type=int, default=MAX_RETRIES)
    arguments = parser.parse_args()
    try:
        lab = build_concept_lab(arguments.concept, arguments.retries)
    except Exception as exc:
        print(f"Concept lab failed: {exc}", file=sys.stderr)
        return 1
    print(format_lab_report(lab))
    return 0 if lab["status"] == "approved" else 1


if __name__ == "__main__":
    raise SystemExit(main())
