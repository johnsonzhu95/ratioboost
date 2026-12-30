import pytest

from ratioboost import PanelSchema
from ratioboost.datasets import aaer, bankruptcy, synthetic


@pytest.mark.parametrize("module", [aaer, bankruptcy, synthetic])
def test_yaml_round_trip(module, tmp_path):
    module.SCHEMA.to_yaml(tmp_path / "schema.yaml")
    assert PanelSchema.from_yaml(tmp_path / "schema.yaml") == module.SCHEMA


def test_items_of_the_misstatement_schema():
    assert len(aaer.SCHEMA.ratio_items) == 27
    assert len(aaer.SCHEMA.items) == 29
    assert len(aaer.SCHEMA.raw) == 28


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"monetary": ("a",)}, "at least two"),
        ({"counts": ("a",)}, "only one role"),
        ({"products": {"m": ("a", "missing")}}, "must combine"),
        ({"groups": {"g": ("a",)}}, "partition"),
        ({"peers": [{"name": "p", "item": "missing"}]}, "unknown items"),
        ({"raw": ("a", "missing")}, "without a role"),
    ],
)
def test_invalid_schemas_are_rejected(change, message):
    options = {"entity": "id", "time": "t", "monetary": ("a", "b"), **change}
    with pytest.raises(ValueError, match=message):
        PanelSchema(**options)
