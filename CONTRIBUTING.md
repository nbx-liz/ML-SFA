# Contributing to ML-SFA

Bug reports, corrections to results and new models are welcome.

## Development setup

```bash
git clone https://github.com/nbx-liz/ML-SFA.git
cd ML-SFA
uv sync --frozen --dev
git config core.hooksPath .githooks
```

The development environment includes PyTorch and PyMC, so all models and tests
are available. The Git hook runs Ruff on staged Python files.

## Workflow

1. Open an issue first when a change affects the public API, numerical results
   or dependencies. Describe the purpose, compatibility, alternatives and
   acceptance criteria there.
2. Branch from `develop`, for example `fix/kernel-bandwidth`.
3. Write a failing test, then the implementation.
4. Run `make ci`.
5. Open a pull request against `develop`. Commit messages follow
   [Conventional Commits](https://www.conventionalcommits.org/):
   `<type>(<scope>): <description>`.

`main` holds releases only.

## Quality gates

`make ci` runs these checks. CI also builds the package and tests its
installation:

| Command | Check |
|---|---|
| `make lint` | Ruff lint |
| `make format-check` | Ruff formatting |
| `make typecheck` | mypy in strict mode |
| `make test` | pytest with at least 80% coverage of lines and branches |

Mark tests that take minutes with `slow`; they are skipped by default, and
`uv run pytest -m ""` runs them too.

CI also runs the tests with the lowest versions that `pyproject.toml` allows, and
the core package on macOS and Windows. The newest versions run every week, for
pull requests to `main`, and for branches named `ci/...`.

## Tests

- `tests/unit/`: one module at a time.
- `tests/integration/`: estimators on simulated data with known efficiency.
- `tests/regression/`: one file per fixed bug, `test_reg_<issue>_<topic>.py`.
  The test must fail without the fix.
- `tests/docs/`: runs the Python examples of the README and of `docs/`, and
  checks the API reference and the links against the repository.
- `tests/notebooks/`: runs the notebooks and checks their stored outputs.

Fix the seed of every simulation and estimator. When a statistical test fails,
find the cause before touching its threshold.

## Adding a model

In short; [docs/add-model.md](docs/add-model.md) has the details and an example.

1. Subclass `BaseSFAEstimator` in `src/ml_sfa/models/` and implement its
   abstract methods.
2. Export it from `ml_sfa.models`. Import it lazily when it needs an optional
   dependency.
3. Test recovery of the true efficiency on `simulate_sfa` data and compare it
   with `ParametricSFA` as the baseline.
4. Cite the paper that defines the method in the docstring.

## Language

Code, docstrings, commit messages, issues, pull requests and user documentation
are in English. `BLUEPRINT.md` and the design and research notes under `docs/`
are partly in Japanese.
