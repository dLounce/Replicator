# AGENTS.md — Replicator

## What this project is
Replicator: user types a concept ("central limit theorem") or pastes an arXiv link.
An agent designs an experiment, writes the code, runs it in a sandbox, verifies
correctness via pre-committed numeric checks (concepts) or the paper's reported
numbers (papers), and only then serves an interactive lab with sliders.
Core principle: the model NEVER grades itself — only executed results pass.
Flow: spec → code → run → check → show.

## Stack
Python 3.12 on Windows. openai SDK, pymupdf, requests, python-dotenv, fastapi, uvicorn.
Inside sandbox: numpy, scikit-learn, torch (CPU only).

## Modules
- client.py — OpenAI-compatible chat wrapper. base_url, api_key, model all from .env
  (MODEL_BASE_URL, MODEL_API_KEY, MODEL_NAME). Never hardcode keys.
- fetcher.py — arXiv fetch. Try LaTeX source at arxiv.org/e-print/{id} first
  (tarball OR single gzipped .tex); fallback to PDF text via pymupdf.
- sandbox.py — run generated script via subprocess in ./sandbox/{run_id}/.
  Parse final line `RESULTS_JSON: {...}` from stdout.
- agent.py — paper path: extract claims → classify each (small-scale reproducible /
  eval-verifiable / unverifiable + reason) → write code → run → compare → retry loop.
- router.py — classify input: concept vs paper vs junk (junk → suggest nearest lab).
- concept.py — concept path: spec (experiment, 2-4 sliders with ranges, numeric
  pass/fail checks) BEFORE code; then code → run → verify checks → retry.
- app.py — FastAPI + simple frontend: input box, lab page (plot, sliders, checks
  badge, report card for papers, show-code button). Slider changes re-run the SAME
  verified script with new params passed as JSON arg — never regenerate code.
- labs/ — cached pre-generated gallery labs (JSON: spec + code + results).

## Hard rules (learned from painful debugging — do not violate)
1. arXiv API XML: the FIRST <title> is the feed title. The paper title is the SECOND.
2. Retry loops MUST include the previous failed code in the next prompt, plus the
   error. Error-only feedback makes the model repeat the identical bug.
3. Claim/metric keys: unique snake_case identifiers (gbc_test_acc), never display
   names — duplicates overwrite in RESULTS_JSON.
4. Generated experiment scripts: self-contained single file; if using
   sklearn.datasets.fetch_openml ALWAYS pass as_frame=False; use current sklearn
   API names (GradientBoostingClassifier loss='log_loss', NOT 'deviance');
   no argparse, no input(), no plt.show(); accept params as a JSON string argv;
   MUST end with print("RESULTS_JSON:", json.dumps({...})).
5. Windows subprocess: encoding="utf-8", errors="replace",
   env={**os.environ, "PYTHONIOENCODING": "utf-8"} — otherwise cp1252 reader
   threads crash on foreign bytes and stdout comes back None. Guard stdout/stderr
   against None before slicing.
6. Sandbox timeout 600s (first openml download is slow); keep only the LAST 8000
   chars of stdout/stderr.
7. .env in .gitignore from the very first commit.

## Style
Small files, plain functions, no classes unless needed, no heavy frameworks.
Readable > clever: students and judges will read this code.

## Verification for your own work
After implementing, run: python agent.py on arXiv 1708.07747 (Fashion-MNIST paper —
its headline table is sklearn classifier accuracies, reproducible on CPU).
Iterate until a report card prints with deltas. That is the definition of done
for the engine.