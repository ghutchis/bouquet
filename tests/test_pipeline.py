"""Setup of a run: bouquet.pipeline.prepare."""

import pytest

from bouquet.config import Configuration
from bouquet.pipeline import prepare


@pytest.mark.parametrize(("optimizer", "shared"), [("mmff", True), ("uff", False)])
def test_one_method_in_both_roles_shares_one_calculator(tmp_path, optimizer, shared):
    config = Configuration(
        smiles="CCCC",
        energy_method="mmff",
        optimizer_method=optimizer,
        out_dir=tmp_path,
        seed=1,
    )
    prepared = prepare(config)
    assert (prepared.relax_calc is prepared.calc) == shared
