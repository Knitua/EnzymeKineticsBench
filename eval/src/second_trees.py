"""MVKcat-ET & KinForm-H tree models adapted cleanly for EnzymeBench_v1."""
from shared import W, require, os, np, dump
import importlib.util, joblib
from sklearn.ensemble import ExtraTreesRegressor

def load_source(name: str, path: str):
    spec = importlib.util.spec_from_file_location(name, W / "upstream" / path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

def mv_matrix(d, p, m, out):
    import h5py, pandas as pd
    module = load_source("mvkcat", "Mvkcat/MVKcat-ET.py")
    emb = d.read("mvfull")
    h5 = out / "mv_tmp.h5"
    with h5py.File(h5, "w") as f:
        for i, x in enumerate(emb):
            f[str(i)] = x
    frame = pd.DataFrame({
        "Name": p,
        "Smiles": [d.names["m"][i] for i in m],
        "Sequence": [d.names["p"][i] for i in p],
        "Value": 1.0,
    })
    x = module.build_features(frame, h5)
    h5.unlink(missing_ok=True)
    require(x.shape == (len(p), 2087), f"MVKcat feature width {x.shape}")
    return x

def kin_matrix(d, p, m, n):
    module = load_source("kinpca", "KinForm/code/utils/pca.py")
    blocks, names = [], []
    for kind, tag, width in [("t5sites", "T5", 1024), ("esmc", "ESMC", 1152), ("esm2", "ESM2", 1280)]:
        z = d.read("kin_" + kind)[p]
        require(z.shape == (len(p), width * 2), kind)
        blocks.extend(np.split(z, 2, axis=1))
        names.extend([tag + "_binding", tag + "_global"])
    a, b, _ = module.make_design_matrices(slice(0, n), slice(n, None), blocks, names, {"use_pca": False}, d.read("smilestrfm")[m])
    x = np.vstack([a, b])
    require(x.shape == (len(p), 7936), f"KinForm-H feature width {x.shape}")
    return x

def run_trees(d, c, out, report):
    n = len(d.samples["train"])
    rows = [r for split in ("train", "val", "test") for r in d.samples[split]]
    p, m = [np.array([r[j] for r in rows]) for j in (0, 1)]
    x = mv_matrix(d, p, m, out) if c["model"] == "MVKcat-ET" else kin_matrix(d, p, m, n)
    require(np.isfinite(x).all() and len(x) == len(rows), "tree features invalid")
    workers = min(int(os.environ.get("SLURM_CPUS_PER_TASK", 16)), 32)
    print("FIT", c["model"], x.shape, "train=", n, "trees=", c["trees"], "workers=", workers, flush=True)
    model = ExtraTreesRegressor(n_estimators=c["trees"], random_state=c["seed"], n_jobs=workers, verbose=1)
    model.fit(x[:n], [r[2] for r in d.samples["train"]])
    joblib.dump(model, out / "model.joblib")
    dump(out / "fit.json", {"width": int(x.shape[1]), "n_train": n, "trees": c["trees"]})
    for split in ("val", "test"):
        end = n + len(d.samples[split])
        report(d, split, model.predict(x[n:end]), out)
        n = end
