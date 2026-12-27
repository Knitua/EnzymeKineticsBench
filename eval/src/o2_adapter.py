"""O2DENet-OmniESI (MESI) adapter for EnzymeBench_v1 (CUDA-accelerated, zero-leakage train-only masked view)."""
from dgl_shim import install_dgl_shim
install_dgl_shim()
from shared import *
from gcn_adapter import GraphAdapter, conv
import torch, types, copy
from torch.nn.utils.rnn import pad_sequence
from rdkit import Chem
from torch.nn import functional as F

class O2Adapter(GraphAdapter):
    def __init__(self, d: Dataset, c: dict, out: Path):
        from dgl.nn import GraphConv
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        base = W / "upstream/O2DENet"
        sys.path.insert(0, str(base))
        from configs import get_cfg_defaults
        from models import MESI
        from GraphAug import SMARTS_CORE
        cfg = get_cfg_defaults()
        for fname in ("model/MESI.yaml", "data/CatPred_kcat.yaml"):
            cfg.merge_from_file(str(base / "configs" / fname))
        require((cfg.SOLVER.MAX_EPOCH, cfg.SOLVER.BATCH_SIZE, float(cfg.SOLVER.LR)) == (c["epochs"], c["batch"], c["lr"]), "O2DENet source config mismatch")
        (out / "source.yaml").write_text(cfg.dump())
        self.model = MESI(**cfg)
        for layer in self.model.modules():
            if isinstance(layer, GraphConv):
                require(layer._norm in ("none", "both") and layer.weight is not None, "GCN norm")
                layer.forward = types.MethodType(conv, layer)
        self.omni = True
        self.d = d
        self.cfg = c
        self.patterns = [Chem.MolFromSmarts(a) for a in SMARTS_CORE]
        self.eligible = {}
        self.rng = np.random.default_rng(c["seed"])
        self.counts = d.read("bigraph")
        self.offset = np.vstack([np.zeros(2, dtype=int), self.counts.cumsum(0)])
        self.nodes = np.load(d.path("nodes"))
        self.edges = np.load(d.path("edges"))
        require(tuple(self.offset[-1]) == (len(self.nodes), self.edges.shape[1]), "graph integrity")
        self.rep = Residues(d, "esm33")
        self.aug = Residues(d, "o2esm33")
        # Verify paired view alignment on all train proteins (aug is ONLY accessed during self.model.training)
        train_prots = {r[0] for r in d.samples["train"]}
        require(all(len(self.aug[i]) == len(self.rep[i]) for i in train_prots), "paired view alignment")
        self.model.to(self.device)
        self.opt = torch.optim.Adam(self.model.parameters(), lr=c["lr"])

    def candidates(self, m: int):
        if m not in self.eligible:
            mol = Chem.MolFromSmiles(self.d.names["m"][m])
            mol = Chem.RenumberAtoms(mol, Chem.CanonicalRankAtoms(mol))
            require(mol.GetNumAtoms() == int(self.counts[m, 0]), "node alignment")
            core = {j for pat in self.patterns for match in mol.GetSubstructMatches(pat) for j in match}
            self.eligible[m] = np.array([i for i in range(mol.GetNumAtoms()) if i not in core], dtype=int)
        return self.eligible[m]

    def begin_epoch(self, epoch: int):
        self.rng = np.random.default_rng([self.cfg["seed"], epoch, 1])

    def forward(self, rows):
        g, p, dm, pm = self.pack(rows, self.device)
        h = copy.copy(g)
        h.ndata = {"h": g.ndata["h"].clone()}
        if self.model.training:
            masked = []
            for i, (_, m, _) in enumerate(rows):
                cand = self.candidates(m)
                k = round(len(cand) * self.cfg["node_mask"])
                if k:
                    masked.extend(i * dm.shape[1] + self.rng.choice(cand, size=k, replace=False))
            if masked:
                h.ndata["h"][masked, :-1] = 0.0
            x = pad_sequence([torch.from_numpy(np.array(self.aug[a], copy=True)) for a, _, _ in rows], batch_first=True).to(self.device, dtype=torch.float32, non_blocking=True)
            require(x.shape == p.shape, "protein views")
        else:
            x = p
        out = self.model(g, p, h, x, dm, pm)
        return out[3].flatten(), out[4], out[5]

    def loss(self, out, y):
        return F.mse_loss(out[0], y) + self.cfg["lam"] * F.mse_loss(out[2], out[1])
