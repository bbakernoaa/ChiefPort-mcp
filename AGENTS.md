# Repository instructions

Before creating a commit, run both of the following from the repository root
using the project's virtual environment, and resolve any failures:

```sh
python -m pytest -q
pre-commit run --all-files
```

Install the project and development tools with `python -m pip install -e '.[dev]'`.
Do not create a commit until both checks pass. If either cannot run, report the blocker.
