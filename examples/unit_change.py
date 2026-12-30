"""What happens to a trained detector when statements arrive in thousands instead of millions?

Uses the bankruptcy data (9 MB download on first use).
"""

import pandas as pd

from ratioboost import TrainOnce, load_dataset, make_detector
from ratioboost.audit import rescaling_audit


def main() -> None:
    panel = load_dataset("bankruptcy")
    split = next(TrainOnce(periods=[2018], train_start=2001, train_end=2014).split(panel))
    parts = {
        "RatioBoost": rescaling_audit(make_detector("ratioboost"), panel, split),
        "LightGBM (raw)": rescaling_audit(make_detector("lightgbm"), panel, split),
    }
    table = pd.concat(parts, names=["detector"]).reset_index(level=0)
    print(table.drop(columns="period").round(3).to_string(index=False))


if __name__ == "__main__":
    main()
