# Copyright (c) 2026 Geoffrey Hutchison
# SPDX-License-Identifier: MIT
"""scripts/posthoc_polish.py: trail-name parsing and manifest loading."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import posthoc_polish as pp  # noqa: E402


def test_parse_trail_name_handles_underscores():
    mols = {"PEG_n3", "oli_PEG_n3_d09", "a003_d01", "n3"}
    # high-d arm names contain underscores
    assert pp._parse_trail_name("g/prod_nocat_PEG_n3_seed2.xyz", mols) == (
        "prod_nocat",
        "PEG_n3",
        2,
    )
    # mol ids contain underscores; the LONGEST matching id wins
    assert pp._parse_trail_name("grad_oli_PEG_n3_d09_seed5.xyz", mols) == (
        "grad",
        "oli_PEG_n3_d09",
        5,
    )
    assert pp._parse_trail_name("grad_a003_d01_seed1.xyz", mols) == ("grad", "a003_d01", 1)
    assert pp._parse_trail_name("grad_unknown_seed1.xyz", mols) is None
    assert pp._parse_trail_name("notatrail.xyz", mols) is None


def test_load_smiles_accepts_both_manifest_schemas(tmp_path):
    a = tmp_path / "a.csv"
    a.write_text("mol_id,raw_smiles,d\nm1,CCO,1\n")
    b = tmp_path / "b.csv"
    b.write_text("name,smiles,d\nhuc-n1,CCN,5\nm1,CCC,1\n")
    out = pp.load_smiles([a, b])
    assert out == {"m1": "CCO", "huc-n1": "CCN"}  # first manifest wins on duplicates
