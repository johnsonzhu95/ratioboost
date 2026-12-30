# Reproducing the results

```bash
pip install -e ".[benchmarks]"
```

| Command | Content | Time |
|---|---|---|
| `ratioboost run configs/aaer/main.yaml --out runs/aaer/main` | Misstatements, 2003-2008 | 27 min |
| `ratioboost run configs/aaer/later_years.yaml --out runs/aaer/later_years` | Misstatements, 2009-2014 | 39 min |
| `ratioboost run configs/aaer/train_once.yaml --out runs/aaer/train_once` | One model for 2003-2014 | 6 min |
| `ratioboost run configs/aaer/ablation.yaml --out runs/aaer/ablation` | Views, pairing, raw items | 10 min |
| `ratioboost run configs/aaer/sensitivity.yaml --out runs/aaer/sensitivity` | Learner settings | 9 min |
| `ratioboost run configs/bankruptcy/main.yaml --out runs/bankruptcy/main` | Bankruptcy, 2016-2018 | < 1 min |
| `ratioboost run configs/bankruptcy/validation.yaml --out runs/bankruptcy/validation` | Model choice, 2008-2015 | < 1 min |

Add the bootstrap comparison with `ratioboost compare runs/aaer/main`, and the audits with

```bash
ratioboost audit rescaling configs/aaer/audit.yaml --out runs/aaer/rescaling.csv
ratioboost audit stability configs/aaer/audit.yaml --out runs/aaer/stability.csv
ratioboost audit rescaling configs/bankruptcy/audit.yaml --out runs/bankruptcy/rescaling.csv
```

Times were measured on two CPU cores; `--jobs` sets the number of parallel trainings. The misstatement
runs need about 4 GB of memory.

## Determinism

Boosters are single-threaded and every random choice is seeded, so results do not depend on `--jobs`.
Library versions can change individual scores slightly. The versions behind the stored tables are in
`manifest.json` next to them.

## Protocol for the misstatement data

- Training uses fiscal years 1991 to *t* - 2 for test year *t*, because enforcement releases appear with
  a delay.
- Misstated training years whose enforcement case also covers the test year are relabelled as negative,
  as in Bao et al. (2020).
- Peer ranks and the residuals of TRACE use the cross-section of the respective year. Neither uses
  labels.
- The orientation of the ratio pairs is estimated once on the statement data of the whole panel, also
  without labels.

## Notes on the later years

Enforcement releases for the most recent years were still incomplete when the dataset was compiled. The
number of labelled misstatements falls from 31 in 2009 to 4 in 2014, so averages over 2009-2014 rest on
few events.

## Figures

`python tools/make_figures.py` rebuilds the images in `docs/assets` from the stored tables.
