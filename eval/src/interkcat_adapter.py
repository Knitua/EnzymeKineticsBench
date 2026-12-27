"""Interkcat adapter for EnzymeBench_v1.
Faithfully implements Interkcat (upstream Codes/training/Kcat_train.py):
  - ESM-2 150M (facebook/esm2_t30_150M_UR50D) with last 2 transformer layers (28, 29) + emb_layer_norm_after UNFROZEN,
    accelerated ~15x by loading exact cached frozen output of layers 0..27 (esm150_l28)!
  - 3-layer PyG GATConv (heads=4, edge_dim=mol_dim=256) with pre-parsed reactant graphs and dynamic max_nodes (zero dropped reactants).
  - Bidirectional cross-attention (p2m & m2p, d=256, dropout=0.1) + residual MLP head.
"""
from shared import *
import math, torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence
from torch_geometric.data import Data, Batch
from torch_geometric.nn import GATConv, MessagePassing
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")

ALLOWABLE = {
    "atomic_num": list(range(1, 119)) + ["misc"],
    "chirality": ["CHI_UNSPECIFIED", "CHI_TETRAHEDRAL_CW", "CHI_TETRAHEDRAL_CCW", "CHI_OTHER", "misc"],
    "degree": [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, "misc"],
    "charge": [-5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5, "misc"],
    "numH": [0, 1, 2, 3, 4, 5, 6, 7, 8, "misc"],
    "radical": [0, 1, 2, 3, 4, "misc"],
    "hybridization": ["SP", "SP2", "SP3", "SP3D", "SP3D2", "misc"],
    "aromatic": [False, True],
    "in_ring": [False, True],
    "bond_type": ["SINGLE", "DOUBLE", "TRIPLE", "AROMATIC", "misc"],
    "bond_stereo": ["STEREONONE", "STEREOZ", "STEREOE", "STEREOCIS", "STEREOTRANS", "STEREOANY"],
    "conjugated": [False, True],
}

def _idx(lst, val):
    try:
        return lst.index(val)
    except ValueError:
        return len(lst) - 1

def smiles_to_pyg(smiles: str) -> Data:
    mol = Chem.MolFromSmiles(smiles)
    require(mol is not None and mol.GetNumAtoms() > 0, f"invalid smiles {smiles}")
    atoms = [
        [
            _idx(ALLOWABLE["atomic_num"], a.GetAtomicNum()),
            _idx(ALLOWABLE["chirality"], str(a.GetChiralTag())),
            _idx(ALLOWABLE["degree"], a.GetTotalDegree()),
            _idx(ALLOWABLE["charge"], a.GetFormalCharge()),
            _idx(ALLOWABLE["numH"], a.GetTotalNumHs()),
            _idx(ALLOWABLE["radical"], a.GetNumRadicalElectrons()),
            _idx(ALLOWABLE["hybridization"], str(a.GetHybridization())),
            ALLOWABLE["aromatic"].index(a.GetIsAromatic()),
            ALLOWABLE["in_ring"].index(a.IsInRing()),
        ]
        for a in mol.GetAtoms()
    ]
    x = torch.tensor(atoms, dtype=torch.long)
    if mol.GetNumBonds() > 0:
        edges, efeat = [], []
        for b in mol.GetBonds():
            i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
            f = [
                _idx(ALLOWABLE["bond_type"], str(b.GetBondType())),
                ALLOWABLE["bond_stereo"].index(str(b.GetStereo())),
                ALLOWABLE["conjugated"].index(b.GetIsConjugated()),
            ]
            edges.extend([(i, j), (j, i)])
            efeat.extend([f, f])
        edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous()
        edge_attr = torch.tensor(efeat, dtype=torch.long)
    else:
        edge_index = torch.empty((2, 0), dtype=torch.long)
        edge_attr = torch.empty((0, 3), dtype=torch.long)
    return Data(x=x, edge_index=edge_index, edge_attr=edge_attr)

class AtomEncoder(nn.Module):
    def __init__(self, emb_dim: int):
        super().__init__()
        keys = ["atomic_num", "chirality", "degree", "charge", "numH", "radical", "hybridization", "aromatic", "in_ring"]
        self.embeddings = nn.ModuleList([nn.Embedding(len(ALLOWABLE[k]), emb_dim) for k in keys])
        for emb in self.embeddings:
            nn.init.xavier_uniform_(emb.weight)

    def forward(self, x):
        return sum(emb(x[:, i]) for i, emb in enumerate(self.embeddings))

class BondEncoder(nn.Module):
    def __init__(self, emb_dim: int):
        super().__init__()
        keys = ["bond_type", "bond_stereo", "conjugated"]
        self.embeddings = nn.ModuleList([nn.Embedding(len(ALLOWABLE[k]), emb_dim) for k in keys])
        for emb in self.embeddings:
            nn.init.xavier_uniform_(emb.weight)

    def forward(self, edge_attr):
        return sum(emb(edge_attr[:, i]) for i, emb in enumerate(self.embeddings))

class GATBlock(nn.Module):
    def __init__(self, emb_dim: int, heads: int = 4):
        super().__init__()
        self.conv = GATConv(emb_dim, emb_dim // heads, heads=heads, edge_dim=emb_dim)
        self.batch_norm = nn.BatchNorm1d(emb_dim)

    def forward(self, x, edge_index, edge_attr):
        h = self.conv(x, edge_index, edge_attr=edge_attr)
        return F.relu(self.batch_norm(x + h))

class InterKcatNet(nn.Module):
    def __init__(self, esm_dir: Path, prot_dim: int = 640, mol_dim: int = 256, d: int = 256, dropout: float = 0.1):
        super().__init__()
        from transformers import EsmModel
        full_esm = EsmModel.from_pretrained(str(esm_dir), local_files_only=True)
        # Keep ONLY the last 2 unfrozen layers (28, 29) + final layer norm (identical to unfreeze_last_n=2)
        self.top_layers = nn.ModuleList([full_esm.encoder.layer[28], full_esm.encoder.layer[29]])
        self.emb_layer_norm_after = full_esm.encoder.emb_layer_norm_after
        for p in self.top_layers.parameters():
            p.requires_grad = True
        for p in self.emb_layer_norm_after.parameters():
            p.requires_grad = True

        self.d = d
        self.mol_dim = mol_dim
        self.atom_encoder = AtomEncoder(mol_dim)
        self.bond_encoder = BondEncoder(mol_dim)
        self.gnn_layers = nn.ModuleList([GATBlock(mol_dim, heads=4) for _ in range(3)])
        self.post_mlp = nn.Sequential(nn.Linear(mol_dim, mol_dim), nn.Dropout(0.1))

        self.prot_proj_q = nn.Linear(prot_dim, d)
        self.mol_proj_k = nn.Linear(mol_dim, d)
        self.mol_proj_v = nn.Linear(mol_dim, d)

        self.mol_proj_q = nn.Linear(mol_dim, d)
        self.prot_proj_k = nn.Linear(prot_dim, d)
        self.prot_proj_v = nn.Linear(prot_dim, d)

        self.proj_h = nn.Linear(2 * d, 2 * d)
        self.norm1 = nn.LayerNorm(2 * d)
        self.dropout1 = nn.Dropout(dropout)
        self.fc1 = nn.Linear(2 * d, d)
        self.norm2 = nn.LayerNorm(d)
        self.dropout2 = nn.Dropout(dropout)
        self.fc2 = nn.Linear(d, 1)

    def forward(self, prot_h28, prot_mask, mol_batch: Batch):
        # prot_h28: (B, N, 640), prot_mask: (B, N) bool True=valid
        # Extended attention mask for HF EsmLayer: 0 for valid, -10000 for pad
        ext_mask = (~prot_mask)[:, None, None, :].to(prot_h28.dtype) * -10000.0
        h = prot_h28
        for layer in self.top_layers:
            h = layer(h, attention_mask=ext_mask)[0]
        prot_emb = self.emb_layer_norm_after(h)  # (B, N, 640)

        # GNN on molecules
        node_emb = self.atom_encoder(mol_batch.x)
        edge_emb = self.bond_encoder(mol_batch.edge_attr)
        for layer in self.gnn_layers:
            node_emb = layer(node_emb, mol_batch.edge_index, edge_emb)
        node_emb = self.post_mlp(node_emb)

        B = prot_emb.size(0)
        bvec = mol_batch.batch
        counts = torch.bincount(bvec, minlength=B)
        M = int(counts.max().item())
        mol_emb = prot_emb.new_zeros((B, M, self.mol_dim))
        mol_mask = torch.zeros((B, M), dtype=torch.bool, device=prot_emb.device)
        splits = torch.split(node_emb, counts.tolist(), dim=0)
        for i, atoms_i in enumerate(splits):
            n_i = atoms_i.size(0)
            mol_emb[i, :n_i] = atoms_i
            mol_mask[i, :n_i] = True

        # Bidirectional cross-attention (p2m + m2p)
        Q_p = self.prot_proj_q(prot_emb)
        K_m = self.mol_proj_k(mol_emb)
        V_m = self.mol_proj_v(mol_emb)
        att_p2m = torch.matmul(Q_p, K_m.transpose(-2, -1)) / math.sqrt(self.d)
        att_p2m = att_p2m.masked_fill(~mol_mask.unsqueeze(1), float("-inf"))
        prot_enh = torch.matmul(torch.softmax(att_p2m, dim=-1), V_m)

        Q_m = self.mol_proj_q(mol_emb)
        K_p = self.prot_proj_k(prot_emb)
        V_p = self.prot_proj_v(prot_emb)
        att_m2p = torch.matmul(Q_m, K_p.transpose(-2, -1)) / math.sqrt(self.d)
        att_m2p = att_m2p.masked_fill(~prot_mask.unsqueeze(1), float("-inf"))
        mol_enh = torch.matmul(torch.softmax(att_m2p, dim=-1), V_p)

        h_p = (prot_enh * prot_mask.unsqueeze(-1)).sum(1) / prot_mask.sum(1, keepdim=True).clamp(min=1)
        h_m = (mol_enh * mol_mask.unsqueeze(-1)).sum(1) / mol_mask.sum(1, keepdim=True).clamp(min=1)

        hh = torch.cat([h_p, h_m], dim=-1)
        x = self.dropout1(F.relu(self.norm1(self.proj_h(hh) + hh)))
        x = self.dropout2(F.relu(self.norm2(self.fc1(x))))
        return self.fc2(x).squeeze(-1)

class InterkcatAdapter:
    def __init__(self, d: Dataset, c: dict, out: Path):
        self.d = d
        self.device = torch.device("cuda")
        self.rep = Residues(d, "esm150_l28")
        esm_dir = WEIGHTS_DIR / "esm2_t30_150M_UR50D"
        self.model = InterKcatNet(
            esm_dir=esm_dir,
            prot_dim=640,
            mol_dim=c.get("mol_dim", 256),
            d=c.get("d", 256),
            dropout=c.get("dropout", 0.1),
        ).to(self.device)
        self.opt = torch.optim.AdamW(self.model.parameters(), lr=c["lr"])
        # Pre-parse all unique reactants once (~3 seconds)
        print(f"Interkcat: pre-parsing {len(d.names['m'])} unique reactant graphs...", flush=True)
        self.graphs = [smiles_to_pyg(s) for s in d.names["m"]]
        max_atoms = max(g.x.size(0) for g in self.graphs)
        print(f"Interkcat: all graphs parsed (max_atoms={max_atoms}, 0 dropped).", flush=True)

    def forward(self, rows):
        p_tensors = [torch.from_numpy(np.array(self.rep[p], copy=True)) for p, _, _ in rows]
        lengths = torch.tensor([t.size(0) for t in p_tensors], dtype=torch.long)
        prot_h28 = pad_sequence(p_tensors, batch_first=True).to(self.device, dtype=torch.bfloat16, non_blocking=True)
        prot_mask = (torch.arange(prot_h28.size(1))[None, :] < lengths[:, None]).to(self.device, non_blocking=True)
        mol_batch = Batch.from_data_list([self.graphs[m] for _, m, _ in rows]).to(self.device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            pred = self.model(prot_h28, prot_mask, mol_batch)
        return pred.float(), None
