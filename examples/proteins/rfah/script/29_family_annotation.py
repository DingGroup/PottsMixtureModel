"""Paralog family (RfaH, NusG or UpxY) of every sequence of the filtered MSA.

RfaH is a specialized paralog of NusG, and the AF2 MSA of RfaH holds both, with UpxY
and other NusG-like proteins. This labels every sequence:

1. From UniProt: the protein and gene names of the sequence's UniProtKB entry (UniRef90
   representative, or the entry of an A3M name such as D0YWV3_PHODD; UniParc ids are
   mapped to UniProtKB), fetched with the UniProt ID-mapping API, or read from
   --uniprot_tsv if it exists. A name or gene with RfaH/rfaH is RfaH; with UpxY, UpxY;
   with NusG/nusG, except "NusG-like N-terminal domain-containing protein", NusG.
   Entries deleted from UniProtKB, and other names, are unlabelled.
2. Every other sequence takes the label of its most identical labelled sequence
   (identity over the positions where both are non-gap). The leave-one-out accuracy of
   this rule on the labelled sequences is printed.

Writes output/phylogeny/family.tsv: tree name (names.tsv), MSA id, UniProt accession,
the UniProt label ("-" if none), the family used (the UniProt label, else the nearest
labelled sequence's), and the identity to that neighbour (1 for UniProt labels).
"""

import argparse
import csv
import json
import os
import pickle
import re
import time
import urllib.parse
import urllib.request
from collections import Counter

import numpy as np

parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
parser.add_argument("--uniprot_tsv", default="./output/phylogeny/uniprot_names.tsv")
args = parser.parse_args()

with open("./output/phylogeny/names.tsv") as f:
    rows = list(csv.reader(f, delimiter="\t"))[1:]
names = [r[0] for r in rows]
msa_ids = [r[1] for r in rows]


def accession(mid):
    m = mid.split("/")[0].replace("UniRef90_", "")
    return m.split("_")[0] if re.match(r"^[A-Z0-9]{6,10}_[A-Z0-9]+$", m) else m


acc = ["-" if m == "query" else accession(m) for m in msa_ids]

API = "https://rest.uniprot.org/idmapping"
FIELDS = "accession,protein_name,gene_names,organism_name,lineage"


def id_mapping(frm, ids):
    data = urllib.parse.urlencode({"from": frm, "to": "UniProtKB", "ids": ",".join(ids)})
    job = json.load(urllib.request.urlopen(f"{API}/run", data.encode()))["jobId"]
    while True:
        status = json.load(urllib.request.urlopen(f"{API}/status/{job}"))
        if status.get("jobStatus") in (None, "FINISHED"):
            break
        time.sleep(3)
    url = f"{API}/uniprotkb/results/stream/{job}?format=tsv&fields={FIELDS}"
    return urllib.request.urlopen(url).read().decode().splitlines()


if not os.path.exists(args.uniprot_tsv):
    ids = sorted({a for a in acc if a != "-"})
    kb = [a for a in ids if not a.startswith("UPI")]
    upi = [a for a in ids if a.startswith("UPI")]
    lines = id_mapping("UniProtKB_AC-ID", kb)
    lines += id_mapping("UniParc", upi)[1:]
    with open(args.uniprot_tsv, "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"fetched UniProt names for {len(kb)} accessions and {len(upi)} UniParc ids")


def label(name, genes):
    gene = genes.split(" ")[0].lower() if genes else ""
    if "RfaH" in name or gene.startswith("rfah"):
        return "RfaH"
    if "UpxY" in name:
        return "UpxY"
    if "NusG-like" in name:
        return None
    if "NusG" in name or "nusG" in name or gene.startswith("nusg"):
        return "NusG"
    return None


uniprot = {}
with open(args.uniprot_tsv) as f:
    for r in csv.reader(f, delimiter="\t"):
        if len(r) < 4 or r[0] == "From" or r[2] == "deleted":
            continue
        lab = label(r[2], r[3])
        if lab:
            uniprot.setdefault(r[0], lab)

with open("./output/msa.pkl", "rb") as f:
    X = np.asarray(pickle.load(f)["msa"])
assert len(X) == len(names)
lab = [uniprot.get(a) for a in acc]
lab[0] = "RfaH"  ## the query, E. coli RfaH (P0AFW0)
known = np.array([i for i, v in enumerate(lab) if v])
K = X[known]


def nearest(i):
    both = (K != 0) & (X[i] != 0)
    ident = ((K == X[i]) & both).sum(1) / np.maximum(both.sum(1), 1)
    ident[known == i] = -1
    j = int(np.argmax(ident))
    return lab[known[j]], ident[j]


loo = np.mean([nearest(i)[0] == lab[i] for i in known])
family, nn_ident = [], []
for i, v in enumerate(lab):
    if v:
        family.append(v)
        nn_ident.append(1.0)
    else:
        f, s = nearest(i)
        family.append(f)
        nn_ident.append(s)
print(
    f"UniProt labels: {len(known)} of {len(X)} ({Counter(v for v in lab if v)});"
    f" leave-one-out accuracy of the nearest-labelled rule {loo:.3f}"
)
print(f"families: {Counter(family)}")
with open("./output/phylogeny/family.tsv", "w") as f:
    f.write("tree_name\tmsa_id\taccession\tuniprot_label\tfamily\tnn_identity\n")
    for row in zip(names, msa_ids, acc, lab, family, nn_ident):
        f.write("\t".join([*row[:3], row[3] or "-", row[4], f"{row[5]:.3f}"]) + "\n")
print("Saved ./output/phylogeny/family.tsv")
