# Changelog

## 2027-01-01 — correction to the tool gate held-out result

- One of the 72 questions, `h-r-soluble`, was a near-copy of a development
  question. Without it, 37 of 39 expected tools were found (94.9%), just under
  the 95% bar, so the result doesn't show that the gate meets it.
- `--held-out` now refuses near-copies, not only exact matches.
- `gate-held-out-cases.md` shows each question with its result. CI fails if it
  doesn't match its source.

## 2027-01-01 — tool gate held-out result

- One run on 72 questions, one of which was not really unseen (see the
  correction above): 32 of 32 no-tool cases passed and 38 of 40
  expected tools found, against a bar of 90% and 95%. One real request was blocked.
- Questions in `gate-held-out-cases.yaml`, full result in
  `results/2027-01-01-gate-held-out.json`.
- `--held-out` now refuses these questions, because they have been published.

## 2027-01-01 — tool gate development eval

- `run_gate_eval.py`, `gate-dev-cases.yaml` (39 cases) and a manual workflow for
  the engine's optional tool gate. `eval-set.yaml` is unchanged.
- Development result in `results/2027-01-01-gate-dev.json`. It is **not** a
  held-out result: the gate's prompt was adjusted on these cases.

## 2026-10-27 — first open baseline

- Eval set frozen at 79 cases, sha256 `3097a7d2…`.
- 25 negative cases added, written blind against the catalog before any
  ranker was run on them. Negatives go from 5 to 30.
- Four cases retired: `run_fep_check` and `predict_clinical_outcomes` are no
  longer in the catalog.
- Held-out protocol introduced: stratified deterministic split, tuning on dev
  only, test run once.
- Baseline recorded in `results/2026-10-27-baseline.json`.
- Finding: recall is solved (100% on held-out cases for every semantic
  variant); abstention is not (67% at best).

### Corrections to earlier published figures

The April 2026 figure of 100% recall was measured on a 62-tool catalog. A
later commit changed the tool count in the prose to 68 without re-measuring,
so the number came to sit beside a catalog it was never run against. It also
described the set as 50 prompts across 6 categories; it was 58 across 7.
