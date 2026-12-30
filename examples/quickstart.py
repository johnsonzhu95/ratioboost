"""Train, rank and explain on simulated data. Runs in a few seconds without any download."""

from ratioboost import RatioBoost, RollingOrigin, load_dataset
from ratioboost.metrics import evaluate


def main() -> None:
    panel = load_dataset("synthetic")
    split = next(RollingOrigin(periods=[14], train_start=1, gap=2).split(panel))

    model = RatioBoost(n_ensembles=3).fit(panel, split.train, split.y_train)
    scores = model.score(panel, split.test)
    print({k: round(v, 3) for k, v in evaluate(split.y_test, scores, budget=0.05).items()})

    shortlist = model.shortlist(panel, period=14, budget=0.02)
    explanation = model.explain(panel, split.test)
    print("\nMost important items\n", explanation.importance("item").head(5).round(3), sep="")
    print("\n" + explanation.memo(shortlist[0], title="Highest ranked firm"))


if __name__ == "__main__":
    main()
