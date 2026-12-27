"""UniKP (ExtraTrees on ProtT5 + SMILES-Transformer) & CataPro (MLP on ProtT5 + MolT5 + MACCS)."""
from shared import *
import torch

def trees(d: Dataset, c: dict, out: Path, report):
    from sklearn.ensemble import ExtraTreesRegressor
    import joblib
    smi = d.read("smilestrfm")
    prot = d.read("prott5")

    def xy(split):
        p, m, y = zip(*d.samples[split])
        return np.hstack([smi[list(m)], prot[list(p)]]), np.array(y, dtype=np.float32)

    workers = min(int(os.environ.get("SLURM_CPUS_PER_TASK", 16)), 32)
    model = ExtraTreesRegressor(n_estimators=c["trees"], random_state=c["seed"], n_jobs=workers, verbose=1)
    x, y = xy("train")
    require(x.shape == (len(d.samples["train"]), 2048) and np.isfinite(x).all(), f"UniKP train matrix {x.shape}")
    print("FIT UniKP", x.shape, "workers=", workers, flush=True)
    model.fit(x, y)
    # Skip joblib.dump (~11 GB/split) to save disk space; predictions & eval JSON are saved cleanly.
    for split in ("val", "test"):
        report(d, split, model.predict(xy(split)[0]), out)

class CataPro:
    def __init__(self, d: Dataset, c: dict, out: Path):
        sys.path.insert(0, str(W / "upstream/CataPro/training/kcat"))
        from model import KcatModel
        self.model = KcatModel(0.0).cuda()
        self.opt = torch.optim.Adam(self.model.parameters(), lr=c["lr"], weight_decay=c["weight_decay"])
        self.p = torch.from_numpy(np.array(d.read("prott5"), copy=True)).cuda()
        self.m = torch.from_numpy(np.hstack((d.read("molt5"), d.read("maccs"))).astype(np.float32)).cuda()
        require(self.p.shape == (len(d.names["p"]), 1024) and self.m.shape == (len(d.names["m"]), 935), "CataPro dims")

    def forward(self, rows):
        p, m, _ = zip(*rows)
        return self.model(self.p[list(p)], self.m[list(m)]).flatten(), None

    def loss(self, o, y):
        return ((o[0] - y).square().mean() + 1e-6).sqrt()
