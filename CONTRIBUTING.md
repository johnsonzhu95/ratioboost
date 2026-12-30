# Contributing

```bash
git clone <repository url>
cd ratioboost
pip install -e ".[dev]"
pytest
ruff check . && ruff format --check .
```

The default test run uses simulated data only. Set `RATIOBOOST_DATA` to a directory to include the
checks on the public datasets; missing files are downloaded into it.

Some expectations for changes:

- Inputs of a detector must not use labels. `build_inputs` is computed once for all splits, so a
  leak there would affect every result.
- Results have to be reproducible from a configuration file and a seed. If a change alters the
  numbers in `results/`, rerun the affected configuration and commit the new tables together with
  the code.
- New detectors need a test on simulated data and an entry in `docs/detectors.md`.
