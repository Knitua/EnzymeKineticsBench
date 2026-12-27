"""GraphAdapter for OmniESI & CatESO on EnzymeBench_v1 (native PyTorch CUDA GraphConv)."""
from dgl_shim import install_dgl_shim
install_dgl_shim()
from shared import *
import torch, types
from torch.nn.utils.rnn import pad_sequence

def conv(layer, g, x):
    norm = layer._norm
    if norm in ("left", "both"):
        x = x * g.out_scale.pow(-0.5 if norm == "both" else -1.0)
    if layer._in_feats > layer._out_feats:
        x = x @ layer.weight
    z = torch.zeros_like(x).index_add_(0, g.dst, x.index_select(0, g.src))
    if layer._in_feats <= layer._out_feats:
        z = z @ layer.weight
    if norm in ("right", "both"):
        z = z * g.in_scale.pow(-0.5 if norm == "both" else -1.0)
    if layer.bias is not None:
        z = z + layer.bias
    return layer._activation(z) if layer._activation else z

class Packed:
    def __init__(self, h, e, counts, device):
        self.batch_size = len(counts)
        self.counts = torch.as_tensor(counts)
        self.ndata = {"h": torch.from_numpy(h).to(device, non_blocking=True)}
        self.src, self.dst = torch.from_numpy(e).long().to(device, non_blocking=True)
        self.out_scale, self.in_scale = [
            torch.from_numpy(np.bincount(i, minlength=len(h)).astype("f")[:, None]).to(device, non_blocking=True)
            for i in e
        ]

    def batch_num_nodes(self):
        return self.counts

class GraphAdapter:
    def __init__(self, d: Dataset, c: dict, out: Path):
        name = c["model"]
        self.omni = (name == "OmniESI")
        from dgl.nn import GraphConv
        base = W / "upstream" / name
        sys.path.insert(0, str(base))
        if self.omni:
            from configs import get_cfg_defaults
            files = ["model/OmniESI_ensemble.yaml", "data/CatPred_kcat.yaml"]
        else:
            from run.configs import get_cfg_defaults
            files = ["model1/model.yaml", "model1/data.yaml"]
        import models
        cfg = get_cfg_defaults()
        for f in files:
            cfg.merge_from_file(str(base / "configs" / f))
        require(cfg.SOLVER.BATCH_SIZE == c["batch"] and cfg.SOLVER.MAX_EPOCH == c["epochs"] and float(cfg.SOLVER.LR) == c["lr"], "source config")
        (out / "source.yaml").write_text(cfg.dump())
        self.model = getattr(models, name)(**cfg)
        for layer in self.model.modules():
            if isinstance(layer, GraphConv):
                require(layer._norm in ("none", "both") and layer.weight is not None, "unsupported graph layer")
                layer.forward = types.MethodType(conv, layer)
        self.counts = d.read("bigraph")
        self.offset = np.vstack([np.zeros(2, dtype=int), self.counts.cumsum(0)])
        self.nodes = np.load(d.path("nodes"))
        self.edges = np.load(d.path("edges"))
        require(tuple(self.offset[-1]) == (len(self.nodes), self.edges.shape[1]), "incomplete graph files")
        self.rep = Residues(d, c["features"][0])
        self.model.cuda()
        self.opt = torch.optim.Adam(self.model.parameters(), lr=c["lr"])
        if not self.omni:
            self.cosine = torch.optim.lr_scheduler.CosineAnnealingLR(self.opt, T_max=c["epochs"], eta_min=c["lr"] * 0.01)

    def mol(self, i: int):
        a, b = self.offset[i]
        r, s = self.offset[i + 1]
        return self.nodes[a:r], self.edges[:, b:s]

    def pack(self, rows, device):
        mols = [self.mol(m) for _, m, _ in rows]
        lengths = [len(x) for x, _ in mols]
        width = max(lengths)
        n = [width] * len(rows) if self.omni else lengths
        h = np.zeros((sum(n), 75), dtype="f")
        off = 0
        edges = []
        for (x, e), cnt in zip(mols, n):
            h[off : off + len(x), :-1] = x
            h[off + len(x) : off + cnt, -1] = 1.0
            edges.append(e + off)
            loops = np.arange(off, off + cnt)
            edges.append(np.stack([loops, loops]))
            off += cnt
        g = Packed(h, np.hstack(edges), n, device)
        p = [torch.from_numpy(np.array(self.rep[i], copy=True)) for i, _, _ in rows]
        mask = lambda widths: (torch.arange(max(widths))[None, :] >= torch.tensor(widths)[:, None]).to(device, non_blocking=True)
        return g, pad_sequence(p, batch_first=True).to(device, dtype=torch.float, non_blocking=True), mask(lengths), mask(list(map(len, p)))

    def forward(self, rows):
        return self.model(*self.pack(rows, "cuda"))[-1].flatten(), None
