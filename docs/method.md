# Method

RatioBoost implements Scale-Invariant Ratio Boosting (SIRB). It scores entity-period observations
from their financial statements and is built around one requirement: the ranking must not change when
nothing but the monetary unit changes.

## Representation

Let $x_a$ be the monetary items of a statement, including derived ones such as the market value.

**Level view.** For every unordered pair of items

$$\ell_{ab} = \operatorname{asinh}\left(\frac{x_a}{x_b}\right) \quad \text{if } x_b > 0,
\qquad \text{missing otherwise.}$$

The denominator is the item that is strictly positive more often in the panel, which keeps as many
ratios defined as possible. `asinh` is odd and strictly increasing: it compresses heavy tails, keeps
the sign of losses and negative equity, and can be inverted exactly. With $m$ items there are
$m(m-1)/2$ features. Any threshold on a two-item ratio is a threshold on a level feature, so trees on
the level view can represent every tree on hand-picked ratios with positive items.

**Dynamic view.** $\delta_{ab,t} = \ell_{ab,t} - \ell_{ab,t-1}$, the change in statement composition
since the previous period of the same entity.

**Peer view.** Percentile ranks within the cross-section of a period, for size, price and growth
characteristics declared in the schema. Ratios discard size on purpose; the ranks bring back an
entity's position relative to its peers.

## What is invariant to what

| Change | Level | Dynamic | Peer | Score |
|---|---|---|---|---|
| One filer reports in another unit | unchanged | unchanged | changes | changes through the ranks only |
| All filers of a period switch the unit | unchanged | unchanged | unchanged | unchanged |
| Uniform inflation between periods | unchanged | unchanged | unchanged | unchanged |

Missing-value patterns are covered as well, because the sign of a denominator does not depend on the
unit. `tests/test_representation.py` checks each row of the table.

## Learner

LightGBM with logistic loss, trained several times with different seeds. Rare events make single
ensembles noisy at the top of the ranking, so the final score is the mean of the normalised
within-period ranks of the ensembles.

## Explanations

TreeSHAP gives exact feature attributions $\phi_f$ in log-odds. Hundreds of related ratios share
credit, which makes feature rankings hard to read and unstable between retrainings. The attributions
are therefore passed on to the statement items by a fixed matrix $M$: a ratio hands one half to its
numerator and one half to its denominator, a peer feature hands everything to its item.

- Rows of $M$ sum to one, so item attributions add up to the same total as the feature attributions.
- The equal split is the only linear, conserving rule that does not depend on which item is written on
  top of the fraction.

Items are summed further into the groups of the schema, e.g. statement sections.

## Audits

- `rescaling_audit` retransforms a test period in another monetary unit and scores it with the
  unchanged model.
- `stability_audit` compares the importance rankings of consecutive models (rank correlation and
  overlap of the most important units).
- `deletion_audit` masks the features with the largest attributions and compares the loss in accuracy
  with that of masking random features.
