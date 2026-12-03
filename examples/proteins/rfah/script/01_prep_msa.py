import argparse
import os
import pickle

import numpy as np
import yaml

from pottsmix.msa import aa2int, int2aa, process_msa, read_a3m

parser = argparse.ArgumentParser(description="Prepare MSA for training and validation.")
parser.add_argument(
    "--name", type=str, required=True, help="Name of the protein family to process."
)
args = parser.parse_args()
name = args.name

with open("./script/conf.yaml", "r") as f:
    config = yaml.safe_load(f)

print(f"Processing {name}...")
msa = read_a3m(f"./data/{config['msa_file'][name]}")
print(f"MSA for {name} read: {len(msa)} sequences")

positions_kept, msa = process_msa(msa, max_gap_pos=1.0, max_gap_seq=0.25)


ids = []
msa_int = []
for id, seq in msa.items():
    ids.append(id)
    msa_int.append([aa2int(aa) for aa in seq])

msa = np.array(msa_int, dtype=np.int8)

## split into train and validation
num_seqs = msa.shape[0]
num_train = int(0.8 * num_seqs)
rng = np.random.default_rng(seed=0)
train_indices = rng.choice(num_seqs, num_train, replace=False)
val_indices = np.setdiff1d(np.arange(num_seqs), train_indices)

idx_query = ids.index("query")
if idx_query not in train_indices:
    ## ensure the query sequence is in the training set: swap it with the first
    ## training sequence, which moves to the query's place in the validation set
    j = int(np.where(val_indices == idx_query)[0][0])
    train_indices[0], val_indices[j] = idx_query, train_indices[0]

train_indices = np.sort(train_indices)
val_indices = np.sort(val_indices)

msa_train = msa[train_indices]

msa_val = msa[val_indices]

ids_train = [ids[i] for i in train_indices]
ids_val = [ids[i] for i in val_indices]


os.makedirs("./output", exist_ok=True)
with open("./output/msa.pkl", "wb") as f:
    pickle.dump(
        {
            "positions_kept": positions_kept,
            "ids": ids,
            "msa": msa,
            "ids_train": ids_train,
            "msa_train": msa_train,
            "ids_val": ids_val,
            "msa_val": msa_val,
        },
        f,
    )

## save msa_train in a3m format
with open("./output/msa_train.a3m", "w") as f:
    for id, seq in zip(ids_train, msa_train):
        seq_str = "".join([int2aa(aa) for aa in seq])
        f.write(f">{id}\n{seq_str}\n")

## save msa_val in a3m format
with open("./output/msa_val.a3m", "w") as f:
    for id, seq in zip(ids_val, msa_val):
        seq_str = "".join([int2aa(aa) for aa in seq])
        f.write(f">{id}\n{seq_str}\n")
