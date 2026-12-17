# Running Tests

This project uses `pytest` and keeps tests under the `tests/` folder.

## Run all tests

```bash
python -m pytest
```

## Run specific suites

```bash
# Unit tests
python -m pytest tests/unit

# Integration tests
python -m pytest tests/integration

# Smoke tests
python -m pytest tests/smoke

# Visualizer tests
python -m pytest tests/visualizer
```

## Run one test file

```bash
python -m pytest tests/unit/test_case.py
```

## Useful options

```bash
# Verbose
python -m pytest -v

# Stop on first failure
python -m pytest -x

# Show print/log output
python -m pytest -s
```

## Golden references and the smoke suite

The smoke tests (`tests/smoke`) compare freshly preprocessed output for the
MrAlderson phantom against committed golden references in
`tests/example_data/processed_small/` and `processed_large/`. A difference between
the references and the current output indicates a geometry or mask-placement
regression.

There is no commit-time hook; the smoke suite detects drift. Run it in CI and
locally:

```bash
python -m pytest tests/smoke
```

- No drift: the comparison passes.
- Drift: the comparison fails. If the change is an unintended regression, fix
  the code until the smoke suite passes again rather than regenerating the
  references.

### Regenerating references

`scripts/regenerate_reference.py` writes the `processed_small|large` references.
It re-runs the forward pipeline on the committed MrAlderson DICOM for both grid
configs and copies the produced NIfTI + plan JSON into the reference directories,
stripping the per-instance UID suffix from each filename. The pipeline is
deterministic, so running it on an unchanged tree reproduces the references
bit-for-bit (`git status tests/example_data/` is clean afterwards). The tool only
re-runs and replaces; the smoke suite verifies correctness.

Regenerate only when the output change is intended and you have confirmed the
new output is scientifically correct:

```bash
uv run python scripts/regenerate_reference.py   # add --yes to skip the prompt
git diff -- tests/example_data/                 # inspect the diff
uv run pytest tests/smoke -v                     # re-verify
```

Do not commit an unexplained diff; find its cause in the code instead. When the
change is intended, review the regenerated reference diff and describe the
geometry/mask/plan change in the commit message.
