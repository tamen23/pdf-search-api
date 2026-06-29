# Contributing

Thanks for taking the time to contribute. This guide covers the conventions used
in this project.

## Development setup

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Workflow

- Branch off `develop` using a descriptive prefix: `feat/…`, `fix/…`, `docs/…`,
  `test/…`, `chore/…`, `ci/…`, `build/…`.
- Open a Pull Request into `develop` (or `main` for release-ready changes).
- Keep `main` in a releasable state; `develop` is the integration branch.

## Commit messages

This project follows [Conventional Commits](https://www.conventionalcommits.org/):

```
type(scope): short imperative summary
```

Common types: `feat`, `fix`, `docs`, `test`, `chore`, `refactor`, `ci`, `build`.
Keep each commit atomic — one logical change per commit.

Examples:

```
feat(api): add /search endpoint
test(api): add integration tests for the search contract
build(docker): add Dockerfile with CPU-only torch
```

## Before opening a Pull Request

Run the same checks CI runs, and make sure they pass:

```bash
ruff check .          # lint
ruff format --check . # formatting
pytest -q             # tests
```

Or use the Makefile shortcuts:

```bash
make lint
make test
```

CI (GitHub Actions) runs lint, format check and the test suite on every push and
pull request; a PR should be green before it is merged.

## Code style

- Python, PEP 8, with `ruff` for linting and formatting (config in `pyproject.toml`).
- Type hints on public functions; docstrings on public modules, classes and functions.
- Keep entry points (`ingest`, `api`) thin — business logic belongs in the core
  modules so it stays importable and testable.
