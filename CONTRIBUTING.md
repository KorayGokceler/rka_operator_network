# Contributing

Roles, reviews, records and the policy for AI-assisted work: [docs/muhendislik/PSQP.md](docs/muhendislik/PSQP.md).
Versions, baselines and merge rules: [docs/muhendislik/CMP.md](docs/muhendislik/CMP.md).

## One change

1. Branch from the default branch. One subject per pull request.
2. A change of behaviour comes with a test and, where it applies, a line in `docs/muhendislik/requirements.csv`
   (then `python tools/release/check_trace.py`).
3. A change of an interface updates the contract in `docs/contracts/` and every reader and writer in the same pull request.
4. Numerical results of the solver and the models do not change by accident: say so in the pull request and measure it.
5. Fill in the pull request template. A named person other than the author reviews and approves.

## Tests

The test folders are run one by one (files of the same name exist in several folders):

```bash
export PYTHONPATH=$PWD:$PWD/python:$PWD/surrogate
export RKA_SOLVER_PATH=/path/to/rka_solve          # without it the real-solver tests are skipped
python3 tools/run_tests.py                         # everything that can run here; results in test-results/
python3 tools/run_tests.py backend python          # some suites
python3 tools/run_tests.py cpp --cpp-build build/ci
```

A skipped test is not a passed test: read `test-results/summary.md`.

Checks of the documents:

```bash
python tools/release/check_trace.py --check
python tools/release/check_docs.py
python tools/release/check_manual.py
```

## What does not go into the repository

The repository is public: no customer data or geometry, no keys or tokens, no personal data, no details of an unfixed
security problem. Report security problems to the owner directly.
