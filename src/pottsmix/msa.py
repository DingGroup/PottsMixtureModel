"""Reading multiple sequence alignments (MSAs) and encoding them as integers.

Amino acids are encoded as the states of a Potts model with K = 21 states: 0 is
the gap "-" and 1-20 are the amino acids in alphabetical order of their one-letter
codes, A, C, D, ..., Y (package data ``amino_acid_code.json``).
"""

import json
from functools import lru_cache
from importlib import resources

import numpy as np
from Bio import SeqIO


def read_a3m(filename):
    """Read an MSA in A3M format.

    Parameters
    ----------
    filename : str
        Path of the A3M file.

    Returns
    -------
    dict
        The sequences by their identifiers, in the order of the file. Insertions,
        lowercase in A3M, are kept.
    """
    seqs = {}
    for record in SeqIO.parse(filename, "fasta"):
        seqs[record.id] = str(record.seq)
    return seqs


def process_msa(msa, max_gap_pos=0.7, max_gap_seq=0.7):
    """Remove the insertions, and the sequences and positions with too many gaps,
    from an MSA.

    Removes the insertions (lowercase letters) and turns X into gaps, then drops
    the sequences with more than ``max_gap_seq`` gaps and, among those kept, the
    positions with more than ``max_gap_pos`` gaps. Changes ``msa`` in place.

    Parameters
    ----------
    msa : dict
        Sequences by their identifiers, as from ``read_a3m``.
    max_gap_pos : float
        Largest fraction of gaps kept at a position.
    max_gap_seq : float
        Largest fraction of gaps kept in a sequence.

    Returns
    -------
    positions_to_keep : list of int
        The positions kept, in the alignment without insertions.
    msa : dict
        The filtered MSA.
    """

    N = len(msa)
    L = len(msa["query"])

    ## remove insertions (lowercase letters) from sequences
    for id in msa:
        msa[id] = "".join([char for char in msa[id] if not char.islower()])

    ## replace X with gaps
    for id in msa:
        msa[id] = msa[id].replace("X", "-")

    ## verify all sequences are of the same length
    lengths = [len(msa[id]) for id in msa]
    assert np.all(np.array(lengths) == lengths[0]), (
        "All sequences must be of the same length after removing insertions."
    )

    ## remove sequences with more than max_gap_seq gaps
    for id in list(msa.keys()):
        seq = msa[id]
        gap_count = seq.count("-")
        gap_fraction = gap_count / len(seq)
        if gap_fraction > max_gap_seq:
            msa.pop(id)

    print(f"Number of sequences kept: {len(msa)} out of {N}")

    ## compute the frequency of each position being a gap
    L = lengths[0]
    gap_freq = np.zeros(L)
    for id, seq in msa.items():
        for i, aa in enumerate(seq):
            if aa == "-":
                gap_freq[i] += 1

    gap_freq /= len(msa)

    print(f"Gap frequencies per position: {gap_freq}")

    ## remove positions with more than max_gap_pos gaps
    positions_to_keep = [i for i in range(L) if gap_freq[i] <= max_gap_pos]
    print(f"Number of positions kept: {len(positions_to_keep)} out of {L}")

    for id, seq in msa.items():
        msa[id] = "".join([seq[i] for i in positions_to_keep])

    return positions_to_keep, msa


@lru_cache(maxsize=1)
def load_amino_acid_mapping():
    """Load the mapping of amino acids to integers.

    Returns
    -------
    dict
        The integer of every one-letter amino acid code and of the gap "-".
    """
    path = resources.files("pottsmix.data").joinpath("amino_acid_code.json")
    with path.open("r") as f:
        aa_mapping = json.load(f)
    return aa_mapping


@lru_cache(maxsize=1)
def _get_reverse_mapping():
    """Get reverse mapping (int to aa)."""
    return {v: k for k, v in load_amino_acid_mapping().items()}


def aa2int(aa):
    """Convert an amino acid to its integer.

    Parameters
    ----------
    aa : str
        One-letter amino acid code, or "-" for a gap.

    Returns
    -------
    int
        The integer of ``aa``; 0, that of the gap, for an unknown code.
    """
    aa_mapping = load_amino_acid_mapping()
    if aa not in aa_mapping:
        return aa_mapping["-"]  # treat unknown amino acids as gaps
    return aa_mapping[aa]


def int2aa(index):
    """Convert an integer to its amino acid.

    Parameters
    ----------
    index : int
        Integer in [0, 20].

    Returns
    -------
    str
        The one-letter amino acid code, or "-" for 0.

    Raises
    ------
    ValueError
        If ``index`` stands for no amino acid.
    """
    reverse_mapping = _get_reverse_mapping()
    if index not in reverse_mapping:
        raise ValueError(f"Unknown amino acid index: {index}")
    return reverse_mapping[index]
