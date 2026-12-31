# Contributing to Spacetimer

We want to make contributing to this project as easy and transparent as
possible.

## Pull Requests

We actively welcome your pull requests.

1. Fork the repo and create your branch from `main`.
2. If you've changed APIs or CLI options, update the documentation.
3. Make sure your code formats, lints, and type-checks cleanly (see [Development & Code Style](#development--code-style)).
4. Verify end-to-end changes with `verify/verify_public_install.sh` when applicable.
5. Include `# Copyright (c) Meta Platforms, Inc. and affiliates.` at the top of any new `.py` or `.sh` source file.
6. If you haven't already, complete the Contributor License Agreement ("CLA").

## Development & Code Style

Install the development tools (Ruff and Pyrefly, configured in `pyproject.toml`):

```bash
uv pip install -e ".[dev]"
```

Before opening a pull request, run formatting, linting, and type checking from the repository root:

```bash
ruff format --check .
ruff check .
pyrefly check
```

To apply formatting and auto-fixable lint changes locally:

```bash
ruff format .
ruff check --fix .
```

## Contributor License Agreement ("CLA")

In order to accept your pull request, we need you to submit a CLA. You only need
to do this once to work on any of Meta's open source projects.

Complete your CLA here: <https://code.facebook.com/cla>

## Issues

We use GitHub issues to track public bugs. Please ensure your description is
clear and has sufficient instructions to be able to reproduce the issue.

Meta has a [bounty program](https://bugbounty.meta.com/) for the safe
disclosure of security bugs. In those cases, please go through the process
outlined on that page and do not file a public issue.

## License

By contributing to Spacetimer, you agree that your contributions will be licensed
under the LICENSE file in the root directory of this source tree.
