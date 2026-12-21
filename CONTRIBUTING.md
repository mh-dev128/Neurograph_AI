# Contributing

1. Create a virtual environment and install `requirements.txt` plus `torch`.
2. Run `python -m pytest -q` and `ruff check src tests scripts dashboard` before opening a change.
3. Every new feature needs a test, and every feature must be causal: a value at day t may not use data after t.
4. Report negative results as well as positive ones in `research/`.
