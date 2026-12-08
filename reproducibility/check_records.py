"""Check benchmark splits, and optionally summarize locally regenerated Table 8 runs."""

import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean

import numpy as np


ROOT = Path(__file__).resolve().parent
SEEDS = (4732924, 4732925, 4732926)
BUDGETS = (12, 24)
HGB_SIZES = {"ACM": (907, 2118), "DBLP": (1217, 2840), "IMDB": (1371, 3202)}
ROWS = (
    ("DWASim-PAP", "full_PAP"),
    ("DWASim-PRP", "full_PRP"),
    ("DWASim-EqP", "full_uniform"),
    ("DWASim-FitP", "full_F1"),
    ("Cosine-FitP", "cosine_F1"),
    ("Bray-Curtis-EqP", "magnitude_uniform"),
    ("Jaccard-EqP", "support_uniform"),
    ("DWASim-EqPC", "all_uniform"),
    ("Gradient-fitted mixture", "soft_neighbor"),
    ("Structural MLP", "encoder_knn"),
    ("Sampled HAN", "sampled_han_knn"),
)
METRICS = ("accuracy", "macro_f1", "ndcg10")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_json(path):
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_hgb(workspace):
    for dataset, sizes in HGB_SIZES.items():
        path = ROOT / "splits" / "hgb" / f"{dataset}.npz"
        with np.load(path, allow_pickle=False) as data:
            train, test = (data[f"{part}_ids"] for part in ("train", "test"))
            for ids, size in zip((train, test), sizes):
                require(ids.dtype.kind in "iu" and ids.shape == (size,)
                        and len(np.unique(ids)) == size, f"{dataset}: invalid ID list")
            require(not np.intersect1d(train, test).size, f"{dataset}: overlapping splits")
            if workspace is not None:
                rebuilt = workspace / "data" / "processed" / dataset / "labels.npz"
                with np.load(rebuilt, allow_pickle=False) as labels:
                    for part in ("train", "test"):
                        key = f"{part}_ids"
                        require(np.array_equal(data[key], labels[key]), f"{dataset}: {key} differs")


def check_mag_splits(workspaces):
    recorded = {}
    source_hashes = None
    for budget in BUDGETS:
        src = ROOT / "splits" / "ogbn-mag" / str(budget)
        meta = read_json(src / "prepared.json")
        require(meta["settings"]["per_class"] == budget, f"Invalid budget {budget}")
        require(meta["seed"] == SEEDS[0], f"Unexpected construction seed at {budget}")
        if source_hashes is None:
            source_hashes = meta["source_hashes"]
        require(source_hashes == meta["source_hashes"], "Different source versions")
        if workspaces[budget] is not None:
            rebuilt = read_json(workspaces[budget] / "prepared.json")
            require(rebuilt["source_hashes"] == source_hashes, f"{budget}: source files differ")
        pools = {}
        for split, size in (("train", budget * 349), ("valid", 2048), ("test", 41939)):
            filename = f"{split}_ids.npy"
            path = src / filename
            require(sha256(path) == meta["ids_hash"][split], f"{budget}: changed {filename}")
            ids = np.load(path, allow_pickle=False)
            require(ids.shape == (size,) and len(np.unique(ids)) == size,
                    f"{budget}: invalid {filename}")
            if workspaces[budget] is not None:
                generated = np.load(workspaces[budget] / filename, allow_pickle=False)
                require(np.array_equal(ids, generated), f"{budget}: different {filename}")
            pools[split] = ids
        for a, b in (("train", "valid"), ("train", "test"), ("valid", "test")):
            require(not np.intersect1d(pools[a], pools[b]).size, f"{budget}: overlapping IDs")
        recorded[budget] = pools
    for split in ("valid", "test"):
        require(np.array_equal(recorded[12][split], recorded[24][split]), f"{split} differs")
    require(np.isin(recorded[12]["train"], recorded[24]["train"]).all(), "Reference pools not nested")


def table8_rows(workspaces):
    all_metrics = {}
    for budget in BUDGETS:
        src = workspaces[budget]
        for seed in SEEDS:
            suffix = "" if seed == SEEDS[0] else f"_{seed}"
            settings = read_json(src / f"fit{suffix}" / "locked.json")
            require(settings["fit_seed"] == seed and settings["epochs"] == 40,
                    f"Unexpected fit settings at {budget}/{seed}")
            all_metrics[budget, seed] = read_json(src / f"evaluation{suffix}" / "metrics.json")["metrics"]
    for idx, (name, key) in enumerate(ROWS):
        seeds = SEEDS if idx >= 8 else SEEDS[:1]
        vals = [mean(all_metrics[budget, seed][key][metric] for seed in seeds)
                for budget in BUDGETS for metric in METRICS]
        yield name, vals


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hgb-workspace", type=Path, help="optional prepared HGB workspace")
    parser.add_argument("--mag12", type=Path, help="optional newly prepared MAG budget-12 run")
    parser.add_argument("--mag24", type=Path, help="optional newly prepared MAG budget-24 run")
    parser.add_argument("--table8", action="store_true",
                        help="summarize locally generated metrics from both MAG runs")
    args = parser.parse_args()
    if args.table8 and (args.mag12 is None or args.mag24 is None):
        parser.error("--table8 requires both --mag12 and --mag24")
    check_hgb(args.hgb_workspace)
    workspaces = {12: args.mag12, 24: args.mag24}
    check_mag_splits(workspaces)
    print("HGB and ogbn-mag split checks passed.")
    if args.table8:
        print("Method\tAcc12\tMacro-F1-12\tNDCG@10-12\tAcc24\tMacro-F1-24\tNDCG@10-24")
        for name, values in table8_rows(workspaces):
            print(name + "\t" + "\t".join(f"{x:.4f}" for x in values))


if __name__ == "__main__":
    main()
