# Contributing to PyConveRT

Thank you for considering contributing to PyConveRT! This guide will help you get
your development environment set up and explain the project conventions.

---

## Getting Started

1. Fork the repository on GitHub and clone your fork:

   ```bash
   git clone https://github.com/<your-username>/pyconvert.git
   cd pyconvert
   ```

2. Create a feature branch:

   ```bash
   git checkout -b feature/your-feature-name
   ```

---

## Development Environment

This project uses [uv](https://github.com/astral-sh/uv) for fast
dependency management, but plain `pip` works equally well.

### With uv (recommended)

```bash
# Install uv (if not already installed)
pip install uv

# Create virtual environment and install all dev dependencies
uv sync --extra dev
```

### With pip

```bash
python -m venv .venv
.venv\Scripts\activate   # Windows
# source .venv/bin/activate  # macOS / Linux

pip install -e ".[dev]"
```

### Optional: install the visualiser

```bash
pip install -e ".[viewer]"
# or: uv sync --extra dev --extra viewer
```

---

## Running Tests

```bash
# Run all public tests (unit + integration + smoke)
python -m pytest tests/unit tests/integration tests/smoke -v

# Run only unit tests
python -m pytest tests/unit -v

# Run a specific test file
python -m pytest tests/unit/test_case.py -v

# Stop on first failure, show stdout
python -m pytest -x -s
```

See [TESTING.md](TESTING.md) for the full test guide.

---

## Reference Data

The smoke tests compare preprocessing output against reference NIfTI + plan JSON
files stored in `tests/example_data/processed_small/` and
`tests/example_data/processed_large/`. A difference between these references and
freshly preprocessed output indicates a geometry or mask-placement regression.

### Drift detection

There is no commit-time hook; the smoke suite detects drift. CI runs it on every
push/PR (Python 3.11 + 3.12); run it locally with:

```bash
python -m pytest tests/smoke
```

An unintended smoke failure is a regression: fix the code until it passes rather
than regenerating the references.

### Regenerating references

`scripts/regenerate_reference.py` rewrites the references. It re-runs the forward pipeline on the committed MrAlderson DICOM, so
running it on an unchanged tree reproduces the references bit-for-bit. Regenerate
only when the output change is intended and confirmed scientifically correct:

```bash
python scripts/regenerate_reference.py   # add --yes to skip the prompt
git diff -- tests/example_data/          # inspect the diff
python -m pytest tests/smoke             # re-verify
```

Then call out the change in your commit message. See [TESTING.md](TESTING.md) for
the full procedure.

---

## Submitting Changes

1. Make sure all tests pass.
2. Update `CHANGELOG.md` under `[Unreleased]` with a summary of your changes.
3. Push your branch and open a Pull Request against `main`.
4. Fill out the PR template and link any relevant issues.

---

## Reporting Issues

Please use the [GitHub Issues](https://github.com/MUW-AIRO/pyconvert/issues)
tracker. Include:

- Python version and OS.
- A minimal reproducible example.
- Full error traceback.

For questions about the scientific methodology, please open an issue as well.
PyConveRT is a research tool and is not intended for clinical use.
