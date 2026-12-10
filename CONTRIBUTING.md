# Contributing to BacToTheFuture

Thank you for your interest in improving BacToTheFuture!

## Development setup

With [pixi](https://pixi.sh):

```bash
pixi run test          # core tests
pixi run -e docs docs  # live documentation preview
pixi run -e docs doctest
```

Or with a virtual environment and `pip`:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[test,docs]" ruff
pytest -q -m "not slow"
pytest -q --doctest-modules src
ruff check src tests
zensical build --strict
```

## Coding style

- Keep lines at or under 79 characters (`[tool.ruff]` in `pyproject.toml`).
- Write NumPy-style docstrings (`Parameters`, `Returns`, `Raises`, `Examples`)
  for all public functions and classes so `mkdocstrings` renders the API docs
  and doctests verify the examples.
- Import heavy optional dependencies lazily inside functions using
  `bactothefuture._utils.require(...)`.

## Commit messages

Release notes are generated automatically with [git-cliff](cliff.toml) using
[Conventional Commits](https://www.conventionalcommits.org/) with a leading
gitmoji:

```text
feat(pipeline): ✨ add multi-channel fluorescence quantification
fix(io): 🐛 keep axes and voxel size when saving uint32 labels
docs(cli): 📝 document batch and score subcommands
test(pipeline): ✅ cover config validation and cache invalidation
```

## Pull requests

1. Fork `imcf/BacToTheFuture` and branch from `dev` (or `main`).
2. Add tests covering new behaviour or bug fixes.
3. Verify `pytest`, doctests, `ruff check`, and `zensical build --strict` pass.
4. Open a pull request against `imcf/BacToTheFuture`.
