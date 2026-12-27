"""EnzymeBench_v1 shared dataset & dual-tier cache layer (global sequences/reactants across M1/M2/M3)."""
from pathlib import Path
import os, json, csv, hashlib, math, sys
import numpy as np
import pandas as pd

W = Path(os.environ.get("EB_ROOT", Path(__file__).resolve().parents[1]))
DATA_DIR = Path(os.environ.get("EB_DATA_DIR", W / "data" / "wave1_kcat_m123"))
SHARED_CACHE = Path(os.environ.get("EB_SHARED_CACHE", W / "cache"))
LOCAL_CACHE = Path(os.environ.get("EB_LOCAL_CACHE", W / "cache"))
WEIGHTS_DIR = Path(os.environ.get("EB_WEIGHTS_DIR", W / "weights"))
SHARED_WEIGHTS = Path(os.environ.get("EB_SHARED_WEIGHTS", W / "weights"))

LARGE_CACHES = {"esm33", "esm33long", "esm36", "o2esm33", "esm150_l28"}

def require(ok, msg):
    if not ok:
        raise ValueError(msg)

def digest(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()

def dump(path: Path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + "." + str(os.getpid()) + ".tmp")
    temp.write_text(json.dumps(data, indent=2, allow_nan=False, ensure_ascii=False) + "\n")
    temp.replace(path)

def is_large_cache(name: str) -> bool:
    base = name.replace("_offset", "").replace(".tmp", "").replace(".partial", "")
    return base in LARGE_CACHES

class Dataset:
    def __init__(self, split_name: str | None = None):
        self.split_name = split_name or os.environ.get("EB_SPLIT", "m1_random")
        manifest_path = DATA_DIR / "manifest.json"
        self.manifest = json.loads(manifest_path.read_text())

        # Global canonical sequence & reactant ordering shared identically across M1 / M2 / M3
        seq_df = pd.read_parquet(DATA_DIR / "unique_sequences.parquet")
        mol_df = pd.read_csv(DATA_DIR / "unique_reactants.csv")
        self.seq_ids = seq_df["seq_id"].astype(str).tolist()
        self.mol_ids = mol_df["reactant_id"].astype(str).tolist()
        self.names = {
            "p": seq_df["sequence"].astype(str).tolist(),
            "m": mol_df["reactant_smiles"].astype(str).tolist(),
        }
        seq_idx = {s: i for i, s in enumerate(self.names["p"])}
        mol_idx = {m: i for i, m in enumerate(self.names["m"])}
        require(len(seq_idx) == len(self.names["p"]), "duplicate unique sequences")
        require(len(mol_idx) == len(self.names["m"]), "duplicate unique reactants")

        self.samples = {}
        self.ids = {}
        self.meta_rows = {}
        split_dir = DATA_DIR / "splits" / self.split_name
        for part in ("train", "val", "test"):
            f = split_dir / f"{part}.csv"
            require(f.exists(), f"missing split file {f}")
            rows, ids, metas = [], [], []
            with f.open(newline="") as src:
                for r in csv.DictReader(src):
                    lid = r["label_id"]
                    s = r["sequence"]
                    m = r["reactant_smiles"]
                    y = float(r["log10_kcat_max"])
                    require(lid and s in seq_idx and m in mol_idx and math.isfinite(y), f"bad row {lid}")
                    ids.append(lid)
                    rows.append((seq_idx[s], mol_idx[m], y))
                    metas.append({
                        "label_id": lid,
                        "seq_id": r["seq_id"],
                        "in_tier3_primary": str(r.get("in_tier3_primary", "")).lower() == "true",
                        "in_tier4_gold_cand": str(r.get("in_tier4_gold_cand", "")).lower() == "true",
                    })
            self.samples[part] = rows
            self.ids[part] = ids
            self.meta_rows[part] = metas

        self.fingerprint = {k: digest("\0".join(v)) for k, v in self.names.items()}
        self.summary = {
            "bundle": self.manifest.get("bundle_name", "wave1_kcat_m123"),
            "split": self.split_name,
            "counts": {k: len(v) for k, v in self.samples.items()},
            "unique_proteins": len(self.names["p"]),
            "unique_smiles": len(self.names["m"]),
            "long_gt1022": sum(len(x) > 1022 for x in self.names["p"]),
            "order": self.fingerprint,
        }

    def cache_root(self, name: str) -> Path:
        if is_large_cache(name):
            LOCAL_CACHE.mkdir(parents=True, exist_ok=True)
            return LOCAL_CACHE
        SHARED_CACHE.mkdir(parents=True, exist_ok=True)
        return SHARED_CACHE

    def path(self, name: str) -> Path:
        # Read preference: check LOCAL_CACHE first for large caches, fall back to SHARED_CACHE
        if is_large_cache(name):
            lp = LOCAL_CACHE / (name + ".npy")
            if lp.exists() or lp.with_suffix(".json").exists():
                return lp
            sp = SHARED_CACHE / (name + ".npy")
            if sp.exists() or sp.with_suffix(".json").exists():
                return sp
            LOCAL_CACHE.mkdir(parents=True, exist_ok=True)
            return lp
        SHARED_CACHE.mkdir(parents=True, exist_ok=True)
        return SHARED_CACHE / (name + ".npy")

    def save(self, name: str, kind: str, x: np.ndarray, spec: dict):
        require(len(x) == len(self.names[kind]) and np.isfinite(x).all(), f"save validation failed: {name}")
        dest = self.cache_root(name) / (name + ".npy")
        tmp = dest.with_name(name + "." + str(os.getpid()) + ".tmp.npy")
        np.save(tmp, x)
        tmp.replace(dest)
        self.commit(name, kind, x, spec, dest=dest)

    def commit(self, name: str, kind: str, x: np.ndarray, spec: dict, dest: Path | None = None):
        dest = dest or (self.cache_root(name) / (name + ".npy"))
        dump(dest.with_suffix(".json"), {
            "kind": kind,
            "key": self.fingerprint[kind],
            "spec": spec,
            "shape": list(x.shape),
            "dtype": str(x.dtype),
        })
        print("READY", name, x.shape, "at", dest, flush=True)

    def read(self, name: str) -> np.ndarray:
        path = self.path(name)
        meta = json.loads(path.with_suffix(".json").read_text())
        x = np.load(path, mmap_mode="c")
        require(
            self.fingerprint[meta["kind"]] == meta["key"]
            and list(x.shape) == meta["shape"]
            and str(x.dtype) == meta["dtype"],
            f"cache mismatch: {name} at {path}",
        )
        return x

class Residues:
    def __init__(self, data: Dataset, name: str):
        self.x = data.read(name)
        off_path = data.path(name + "_offset")
        self.offset = np.load(off_path)
        require(
            len(self.offset) == len(data.names["p"]) + 1 and int(self.offset[-1]) == len(self.x),
            f"offset mismatch for {name}: len={len(self.offset)} vs {len(data.names['p'])+1}",
        )

    def __getitem__(self, i: int):
        return self.x[self.offset[i]:self.offset[i + 1]]

if __name__ == "__main__":
    ds = Dataset()
    dump(W / "meta" / f"dataset_{ds.split_name}.json", ds.summary)
    print(json.dumps(ds.summary, indent=2))
