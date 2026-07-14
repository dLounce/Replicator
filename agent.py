"""Verification-first paper reproduction agent for Replicator."""

import argparse
import json
import re
import sys
from typing import Any

from client import chat
from fetcher import fetch_paper
from sandbox import run_script


MAX_RETRIES = 4
REPRODUCIBLE = "small_scale_reproducible"
EVALUABLE = "eval_verifiable"
UNVERIFIABLE = "unverifiable"
VALID_CLASSIFICATIONS = {REPRODUCIBLE, EVALUABLE, UNVERIFIABLE}
CLAIM_ID_RE = re.compile(r"^[a-z][a-z0-9_]*$")


def run_paper_reproduction(
    paper_input: str, max_retries: int = MAX_RETRIES
) -> dict[str, Any]:
    """Fetch a paper, cover every numeric claim, and execute viable reproductions."""
    if max_retries < 1:
        raise ValueError("max_retries must be at least 1.")
    paper = fetch_paper(paper_input)
    claims = extract_claims(paper)
    claim_reports = []
    for claim in claims:
        if claim["classification"] == REPRODUCIBLE:
            claim_reports.append(reproduce_claim(paper, claim, max_retries))
        else:
            claim_reports.append(
                {
                    **claim,
                    "status": claim["classification"],
                    "observed_value": None,
                    "delta": None,
                    "attempts": 0,
                }
            )

    return {
        "paper_id": paper["id"],
        "paper_title": paper["title"],
        "source_kind": paper["source_kind"],
        "claims_found": len(claims),
        "claims": claim_reports,
    }


def extract_claims(paper: dict[str, Any]) -> list[dict[str, Any]]:
    """Ask the model to enumerate and classify each main quantitative claim."""
    response = chat(
        [
            {
                "role": "system",
                "content": (
                    "You are a careful research reproduction planner. Return only valid JSON, "
                    "never Markdown. Cover every main quantitative result relevant to the "
                    "paper's contribution; do not invent values."
                ),
            },
            {"role": "user", "content": build_claim_prompt(paper)},
        ],
        temperature=0,
        max_tokens=3000,
    )
    payload = parse_json_response(response)
    raw_claims = payload.get("claims") if isinstance(payload, dict) else None
    if not isinstance(raw_claims, list) or not raw_claims:
        raise RuntimeError("The claim planner did not return a non-empty claims list.")
    return validate_claims(raw_claims)


def reproduce_claim(
    paper: dict[str, Any], claim: dict[str, Any], max_retries: int
) -> dict[str, Any]:
    """Generate, execute, compare, and retry one reproducible paper claim."""
    previous_code = ""
    previous_error = ""
    last_successful_run: dict[str, Any] | None = None
    last_observed_value: float | None = None
    last_delta: float | None = None
    for attempt in range(1, max_retries + 1):
        code = generate_experiment_code(paper, claim, previous_code, previous_error)
        validation_error = validate_generated_script(code, claim["id"])
        if validation_error:
            previous_code = code
            previous_error = validation_error
            continue

        execution = run_script(code)
        if not execution["ok"]:
            previous_code = code
            previous_error = execution_error(execution)
            continue

        observed_value, metric_error = find_metric(execution["results"], claim["id"])
        if metric_error:
            previous_code = code
            previous_error = metric_error
            continue

        delta = observed_value - claim["reported_value"]
        passed = abs(delta) <= claim["tolerance"]
        if passed:
            return {
                **claim,
                "status": "verified",
                "observed_value": observed_value,
                "delta": delta,
                "attempts": attempt,
                "run_id": execution["run_id"],
                "code": code,
                "results": execution["results"],
            }

        last_successful_run = {"execution": execution, "code": code}
        last_observed_value = observed_value
        last_delta = delta
        previous_code = code
        previous_error = (
            f"The script ran but {claim['id']}={observed_value:.6f}; expected "
            f"{claim['reported_value']:.6f} within ±{claim['tolerance']:.6f} "
            f"(delta {delta:+.6f}). Repair the experimental design or metric."
        )

    failure_report = {
        **claim,
        "status": "verification_failed" if last_successful_run else "execution_failed",
        "observed_value": last_observed_value,
        "delta": last_delta,
        "attempts": max_retries,
        "last_error": previous_error,
    }
    if last_successful_run:
        failure_report.update(
            {
                "run_id": last_successful_run["execution"]["run_id"],
                "code": last_successful_run["code"],
                "results": last_successful_run["execution"]["results"],
            }
        )
    return failure_report


def build_claim_prompt(paper: dict[str, Any]) -> str:
    return f"""Analyze this arXiv paper and return exactly this JSON object:
{{
  "claims": [
    {{
      "id": "unique_snake_case_metric_key",
      "display_name": "short human-readable metric",
      "reported_value": 0.0,
      "unit": "fraction|scalar|error",
      "classification": "small_scale_reproducible|eval_verifiable|unverifiable",
      "reason": "why this category applies",
      "tolerance": 0.05,
      "experiment_hint": "small CPU experiment for reproducible claims"
    }}
  ]
}}

Rules:
- Every id must be unique snake_case. Never use display names as metric keys.
- Use fraction values for accuracies and percentages (89.7% becomes 0.897).
- Use small_scale_reproducible only for a deterministic CPU experiment that can finish in five minutes.
- A public dataset plus a lightweight local scikit-learn baseline is small_scale_reproducible, not eval_verifiable.
- Use eval_verifiable only when public pretrained weights or a remote API are required for the metric.
- Use unverifiable otherwise and explain the compute/data/access blocker.
- Do not silently skip major numeric claims. Include an honest classification for each.
- For benchmark tables, classify no more than one claim as small_scale_reproducible. Choose the lowest-compute configuration available, preferring a decision tree, linear model, or naive Bayes; classify heavier rows with explicit budget reasons.
- Do not list standalone dataset-size facts as claims when the paper's benchmark metrics are the main quantitative contribution.

Paper title: {paper['title']}
Abstract: {paper['abstract']}
Source type: {paper['source_kind']}
Paper text:
{paper_context(paper['text'])}"""


def generate_experiment_code(
    paper: dict[str, Any],
    claim: dict[str, Any],
    previous_code: str,
    previous_error: str,
) -> str:
    if previous_code:
        prompt = f"""Repair the experiment below. Return only the complete replacement Python file.

The previous script and its failure are both included. Address the failure rather
than repeating the same design. Follow every experiment requirement below.

Claim:
{json.dumps(claim, indent=2)}

Experiment requirements:
{experiment_requirements(claim['id'])}

Previous script:
```python
{previous_code}
```

Failure:
{previous_error}"""
    else:
        prompt = f"""Write a self-contained Python experiment for this paper claim. Return only
the complete Python file, with no Markdown fence and no explanation.

Paper: {paper['title']}
Claim:
{json.dumps(claim, indent=2)}

Experiment requirements:
{experiment_requirements(claim['id'])}

Paper context:
{paper_context(paper['text'])}"""
    response = chat(
        [
            {
                "role": "system",
                "content": "You write compact, reliable, self-contained scientific Python.",
            },
            {"role": "user", "content": prompt},
        ],
        temperature=0.1,
        max_tokens=3500,
    )
    return ensure_parameter_prelude(strip_code_fence(response))


def experiment_requirements(claim_id: str) -> str:
    """Return the generated-script contract used for both initial and repair calls."""
    return f"""- It must run on CPU in under five minutes and use a fixed random seed.
- It accepts optional slider parameters only as a JSON string in sys.argv[1].
- Begin the file exactly with these three lines:
  import json
  import sys
  params = json.loads(sys.argv[1]) if len(sys.argv) > 1 else {{}}
- It has no argparse, input(), or plt.show().
- If it calls sklearn.datasets.fetch_openml, pass as_frame=False.
- Use current scikit-learn APIs; GradientBoostingClassifier must use loss='log_loss', not 'deviance'.
- Store the requested numeric metric under exactly {claim_id!r} in a dictionary.
- Do not define a main() function or add an if __name__ == "__main__" block.
- Its exact final non-empty line must be:
  print("RESULTS_JSON:", json.dumps(results))
- Do not place a comment, code, or Markdown fence after that print line.
- Do not use any display name as a RESULTS_JSON key."""


def ensure_parameter_prelude(code: str) -> str:
    """Add the required JSON parameter parser when a model omits it.

    The experiment may choose not to expose a slider yet, but it must still be
    safely rerunnable by the future UI with a JSON argument.
    """
    if "sys.argv" in code and "json.loads" in code:
        return code
    prelude = (
        "import json\n"
        "import sys\n"
        "params = json.loads(sys.argv[1]) if len(sys.argv) > 1 else {}\n\n"
    )
    return prelude + code


def validate_claims(raw_claims: list[Any]) -> list[dict[str, Any]]:
    claims = []
    seen_ids = set()
    for index, raw_claim in enumerate(raw_claims, start=1):
        if not isinstance(raw_claim, dict):
            raise RuntimeError(f"Claim {index} is not a JSON object.")
        claim_id = str(raw_claim.get("id", ""))
        if not CLAIM_ID_RE.fullmatch(claim_id):
            raise RuntimeError(f"Claim {index} has invalid id {claim_id!r}; use snake_case.")
        if claim_id in seen_ids:
            raise RuntimeError(f"Duplicate claim id {claim_id!r}; metric keys must be unique.")
        seen_ids.add(claim_id)

        classification = raw_claim.get("classification")
        if classification not in VALID_CLASSIFICATIONS:
            raise RuntimeError(f"Claim {claim_id} has an unknown classification.")
        reason = str(raw_claim.get("reason", "")).strip()
        if not reason:
            raise RuntimeError(f"Claim {claim_id} is missing a classification reason.")

        claim = {
            "id": claim_id,
            "display_name": str(raw_claim.get("display_name", claim_id)),
            "classification": classification,
            "reason": reason,
            "unit": str(raw_claim.get("unit", "scalar")),
            "experiment_hint": str(raw_claim.get("experiment_hint", "")),
        }
        if classification == REPRODUCIBLE:
            claim["reported_value"] = require_number(raw_claim.get("reported_value"), claim_id)
            tolerance = raw_claim.get("tolerance", 0.05)
            claim["tolerance"] = require_number(tolerance, f"{claim_id} tolerance")
            if claim["tolerance"] < 0:
                raise RuntimeError(f"Claim {claim_id} has a negative tolerance.")
        else:
            value = raw_claim.get("reported_value")
            claim["reported_value"] = value if isinstance(value, (int, float)) else None
            claim["tolerance"] = None
        claims.append(claim)
    return claims


def validate_generated_script(code: str, claim_id: str) -> str | None:
    """Reject known bad generated-script patterns before spending sandbox time."""
    lower_code = code.lower()
    prohibited = {
        "argparse": "Generated scripts must not use argparse.",
        "input(": "Generated scripts must not read interactive input.",
        "plt.show(": "Generated scripts must not call plt.show().",
        "loss='deviance'": "Use GradientBoostingClassifier(loss='log_loss'), not 'deviance'.",
        'loss="deviance"': "Use GradientBoostingClassifier(loss='log_loss'), not 'deviance'.",
    }
    for pattern, error in prohibited.items():
        if pattern in lower_code:
            return error
    if "fetch_openml" in lower_code and not re.search(
        r"fetch_openml\([^)]*as_frame\s*=\s*false", lower_code, re.DOTALL
    ):
        return "fetch_openml calls must explicitly include as_frame=False."
    if "sys.argv" not in code or "json.loads" not in code:
        return "Generated scripts must accept a JSON parameter string from sys.argv[1]."
    if claim_id not in code:
        return f"Generated script does not expose required metric key {claim_id!r}."
    non_empty_lines = [line.strip() for line in code.splitlines() if line.strip()]
    if not non_empty_lines or "RESULTS_JSON:" not in non_empty_lines[-1]:
        return "Generated scripts must end by printing RESULTS_JSON."
    return None


def find_metric(results: dict[str, Any] | None, claim_id: str) -> tuple[float | None, str | None]:
    if not isinstance(results, dict):
        return None, "Sandbox did not return a results object."
    if claim_id not in results:
        return None, f"RESULTS_JSON is missing required metric key {claim_id!r}."
    try:
        return require_number(results[claim_id], claim_id), None
    except RuntimeError as exc:
        return None, str(exc)


def require_number(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise RuntimeError(f"{name} must be a numeric value.")
    return float(value)


def execution_error(execution: dict[str, Any]) -> str:
    parts = [execution.get("error", "Unknown sandbox error.")]
    if execution.get("stderr"):
        parts.append("stderr:\n" + execution["stderr"])
    elif execution.get("stdout"):
        parts.append("stdout:\n" + execution["stdout"])
    return "\n".join(parts)


def parse_json_response(response: str) -> Any:
    """Parse a JSON object even when a model accidentally adds a short preface."""
    cleaned = strip_code_fence(response)
    decoder = json.JSONDecoder()
    for marker in ("{", "["):
        start = cleaned.find(marker)
        if start < 0:
            continue
        try:
            value, _ = decoder.raw_decode(cleaned[start:])
            return value
        except json.JSONDecodeError:
            continue
    raise RuntimeError("Model response did not contain valid JSON.")


def strip_code_fence(value: str) -> str:
    cleaned = value.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:python|json)?\s*", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    return cleaned.strip()


def paper_context(text: str, limit: int = 120_000) -> str:
    """Keep both introduction and result tables when a source is unusually large."""
    if len(text) <= limit:
        return text
    half = limit // 2
    return text[:half] + "\n\n[...middle omitted...]\n\n" + text[-half:]


def format_report_card(report: dict[str, Any]) -> str:
    """Create a concise, honest per-claim report for terminal and UI use."""
    lines = [
        f"Report card: {report['paper_title']} ({report['paper_id']})",
        f"{report['claims_found']} claims found | source: {report['source_kind']}",
    ]
    for claim in report["claims"]:
        if claim["observed_value"] is None:
            detail = claim.get("last_error") or claim["reason"]
            lines.append(f"- {claim['id']}: {claim['status']} — {detail}")
            continue
        lines.append(
            f"- {claim['id']}: paper={claim['reported_value']:.4f}, "
            f"ours={claim['observed_value']:.4f}, delta={claim['delta']:+.4f} "
            f"({claim['status']})"
        )
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run an arXiv paper reproduction report.")
    parser.add_argument("paper", help="arXiv URL or identifier")
    parser.add_argument("--retries", type=int, default=MAX_RETRIES)
    arguments = parser.parse_args()
    try:
        report = run_paper_reproduction(arguments.paper, max_retries=arguments.retries)
    except Exception as exc:
        print(f"Replication failed: {exc}", file=sys.stderr)
        return 1
    print(format_report_card(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
