# Using your own panel

You need one row per entity and period. Periods are integers; for quarterly data use a running index
such as `4 * year + quarter`, or set `time_step`.

## Describe the columns

```yaml
# schema.yaml
entity: bank_id
time: quarter
monetary: [total_assets, loans, provisions, deposits, equity, interest_income]
counts: [shares]
prices: [share_price]
products:
  market_value: [shares, share_price]
peers:
  - {name: "size:total_assets", item: total_assets}
  - {name: "growth:loans", item: loans, kind: growth}
groups:
  Assets: [total_assets, loans, provisions]
  Funding: [deposits, equity]
  Income: [interest_income]
  Market: [market_value, shares, share_price]
label: distress_next_year
case: resolution_id
```

| Field | Meaning |
|---|---|
| `monetary` | Items in currency units. They span the pairwise ratio basis. |
| `counts`, `prices` | Quantities that must not enter ratios directly. Prices change with the unit, counts do not. |
| `products` | Derived monetary items. |
| `peers` | Characteristics ranked within each period. |
| `groups` | Optional partition of all items for aggregated explanations. |
| `label` | 0, 1 or missing. Rows without a label still provide history and peers. |
| `case` | Optional identifier of an event that spans several rows. |
| `ratios` | Optional ready-made ratios, used by baseline detectors only. |

The schema is validated on construction: roles must not overlap, groups must cover every item, and
products and peer features must refer to declared items.

## Pick an honest protocol

- **Gap.** Set `gap` to the time it takes until labels are known. If enforcement cases are published
  two years after the fact, a model for 2008 may only use labels up to 2006.
- **Cases.** If an event covers several rows, provide `case`. Training rows of events that are still
  running in the test period are relabelled by default, because the event was not known at that time.
- **Budget.** Judge detectors at the share of entities you can actually inspect. A better AUC does not
  imply a better shortlist.

```yaml
# benchmark.yaml
dataset: {file: panel.csv, schema: schema.yaml}
split: {kind: rolling, periods: [96, 97, 98, 99], train_start: 60, gap: 4}
seeds: 5
detectors:
  - {name: ratioboost, label: RatioBoost}
  - {name: ratioboost, label: RatioBoost (with raw items), params: {include_raw: true}}
  - {name: lightgbm, label: LightGBM (raw)}
```

```bash
ratioboost run benchmark.yaml --out runs/banks
ratioboost compare runs/banks --reference RatioBoost
ratioboost explain benchmark.yaml --period 99 --out runs/banks/notes.md
```

## Scale-free or not?

The representation removes absolute size except for within-period ranks. That pays off when units
differ between filers or drift over time, and when the signal sits in the composition of the
statements. When all values share one reliable unit and size itself drives the event, the raw items
carry extra information. The bankruptcy benchmark is such a case; `include_raw: true` adds the items
and gives up the invariance. Decide on periods before the test window, as in
`configs/bankruptcy/validation.yaml`, and run `ratioboost audit rescaling` to see what the choice costs
when the unit changes.
