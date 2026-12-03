import pytest

from pottsmix.msa import aa2int, int2aa, load_amino_acid_mapping


def test_amino_acid_mapping_round_trip():
    ## loading the mapping also checks that the data file ships with the package
    mapping = load_amino_acid_mapping()
    assert len(mapping) == 21
    assert sorted(mapping.values()) == list(range(21))

    for aa, idx in mapping.items():
        assert aa2int(aa) == idx
        assert int2aa(idx) == aa


def test_unknown_amino_acid_maps_to_gap():
    assert aa2int("B") == aa2int("-") == 0


def test_int2aa_rejects_unknown_index():
    with pytest.raises(ValueError):
        int2aa(21)
