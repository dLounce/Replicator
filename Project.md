# PROJECT.md — Replicator: full project vision

## What we are building
Replicator is a web app where a student types anything they want to understand —
"central limit theorem", "gradient descent", "compound interest" — or pastes a
link to an arXiv research paper. An AI agent then:
1. designs a small, real experiment that demonstrates the idea (or reproduces
   the paper's results at reduced scale),
2. writes the experiment as runnable Python code,
3. executes it in a sandbox,
4. verifies the output against pre-committed correctness checks (for concepts)
   or against the numbers reported in the paper (for papers),
5. and only if verification passes, serves the user an interactive lab.

The user never receives unexecuted, unchecked AI output. Every lab they see has
already run and passed its checks. Tagline: "Don't read it. Run it."

## Why it matters
Every AI learning tool today explains — text generating text, unverified.
Replicator demonstrates: the AI's answer is a working experiment with proof of
correctness. For research papers, almost nothing published is ever independently
rerun; Replicator gives students a way to run a paper instead of trusting it.

## The user experience, exactly
### Homepage
One prominent input box: "What do you want to understand?" Below it, a gallery
of 8-10 pre-built labs (instant play, no waiting): central limit theorem,
gradient descent, overfitting, compound interest, Fashion-MNIST paper, a
LoRA-at-toy-scale LLM lab, and similar.

### Flow A — user types a concept: "central limit theorem"
- Router classifies: concept.
- Agent writes a spec BEFORE any code: what experiment demonstrates this
  (sample means from a skewed distribution form a bell curve), which 2-4
  sliders to expose (sample size K, number of samples N, source distribution),
  and explicit numeric pass/fail checks (e.g., |skewness of sample means| < 0.3
  at K=30 while source skewness > 1.5; std of means within 15% of sigma/sqrt(K);
  normality test p > 0.05 at K=100). Committing to "correct" before coding
  prevents the model from grading itself generously afterward.
- Agent writes one self-contained Python script implementing the spec. The
  script accepts slider values as a JSON argument and ends by printing
  RESULTS_JSON with plot data and each check's pass/fail.
- Sandbox runs it. All checks pass → lab approved. Any failure → the agent
  receives its own previous code plus the error and retries (max 4 attempts).
- User sees the lab page: live plot(s); the sliders; a green badge
  "3/3 checks passed" expandable into plain-language check descriptions; a
  2-line "what to notice" explanation; buttons "show me the code" and "remix"
  (describe a change in words → agent rebuilds the lab).
- Dragging a slider re-runs the SAME verified script with new parameter values
  (seconds, cannot break). It never regenerates code.

### Flow B — user pastes an arXiv link
- Fetcher downloads the paper's LaTeX source (exact tables and equations).
- Agent enumerates the paper's main quantitative claims and classifies each:
  (a) reproducible at small scale on CPU in under 5 minutes,
  (b) verifiable by evaluating publicly released weights or API on a benchmark
      subset,
  (c) not verifiable with accessible compute — with the reason stated.
  Nothing is silently skipped; coverage is the first thing reported:
  "5 claims found, 3 verified, 2 unverifiable (reasons)."
- For (a) claims: same loop — plan, code, run in sandbox, compare numbers.
- User sees the lab plus a report card per claim: paper's value / our value /
  delta, and the unverifiable claims listed honestly with reasons. Sliders
  expose the experiment's hyperparameters.
- Framing: a trust map of the paper, not a lie detector. Scaled-down
  reproduction is pedagogy: the trend teaches; exact numbers are budget.

### Flow C — junk input ("make me rich")
Router redirects gracefully to the nearest real lab: "Can't promise riches —
but here's compound interest, verified." 

## What makes this different (for anyone evaluating it)
1. Output is running, verified code — not generated text.
2. A hallucination answer is built in: nothing unexecuted reaches the user.
3. Paper reproduction mode exists nowhere else in an education tool.

## Definition of done for the whole product
- Typing "central limit theorem" yields a verified interactive lab in ~60-90s.
- Pasting arXiv 1708.07747 yields a report card with per-claim deltas.
- Gallery of 8-10 cached labs loads instantly and sliders work on all.
- Junk input redirects gracefully.
- Repo is public, MIT licensed, README explains setup in under 10 steps.

## Out of scope (do not build)
Accounts, payments, mobile apps, GPU experiments, Docker, databases. Cached
labs are JSON files. This ships by July 20.