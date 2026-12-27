"""DLKcat adapter for EnzymeBench_v1 (CUDA-accelerated, training-only vocabulary, all disconnected reactants)."""
import torch, pickle
from torch.nn.utils.rnn import pad_sequence
from rdkit import Chem
from shared import np, os, dump, require
from second_trees import load_source

class DLKcat:
    def __init__(self, d, c, out):
        torch.set_num_threads(min(int(os.environ.get("SLURM_CPUS_PER_TASK", 4)), 12))
        source = load_source("dlkcat_model", "DLKcat/DeeplearningApproach/Code/model/model.py")
        vocab = {k: {} for k in ["atom", "bond", "word", "fp", "edge"]}

        def index(k, token):
            table = vocab[k]
            if is_train:
                return table.setdefault(token, len(table) + 1)
            return table.get(token, 0)

        def graph(smiles):
            mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
            count = mol.GetNumAtoms()
            require(count and len(Chem.GetMolFrags(mol)) == smiles.count(".") + 1, "component count")
            nodes = [index("atom", (a.GetSymbol(), "aromatic") if a.GetIsAromatic() else a.GetSymbol()) for a in mol.GetAtoms()]
            edges = [(b.GetBeginAtomIdx(), b.GetEndAtomIdx(), index("bond", str(b.GetBondType()))) for b in mol.GetBonds()]
            if count == 1:
                nodes = [index("fp", nodes[0])]
            else:
                for _ in range(2):
                    adj = [[] for _ in nodes]
                    for i, j, e in edges:
                        adj[i].append((nodes[j], e))
                        adj[j].append((nodes[i], e))
                    nodes = [index("fp", (a, tuple(sorted(b)))) for a, b in zip(nodes, adj)]
                    edges = [(i, j, index("edge", (tuple(sorted((nodes[i], nodes[j]))), e))) for i, j, e in edges]
            return torch.tensor(nodes, dtype=torch.long), torch.from_numpy(Chem.GetAdjacencyMatrix(mol)).float()

        self.proteins, self.ligands, audit = {}, {}, {}
        for split in ("train", "val", "test"):
            rows = d.samples[split]
            is_train = (split == "train")
            for p, m, _ in rows:
                if p not in self.proteins:
                    s = "-" + d.names["p"][p] + "="
                    self.proteins[p] = torch.tensor([index("word", s[i : i + 3]) for i in range(len(s) - 2)], dtype=torch.long)
                if m not in self.ligands:
                    self.ligands[m] = graph(d.names["m"][m])
            audit[split] = {
                "n": len(rows),
                "multi": sum("." in d.names["m"][m] for _, m, _ in rows),
                "oov_word_rows": sum(bool((self.proteins[p] == 0).any()) for p, _, _ in rows),
                "oov_fp_rows": sum(bool((self.ligands[m][0] == 0).any()) for _, m, _ in rows),
                "sizes": {k: len(t) for k, t in vocab.items()},
            }
            print("DLKcat INPUT", split, audit[split], flush=True)
        require(audit["train"]["sizes"] == audit["test"]["sizes"], "vocab leak")
        with (out / "vocab.pkl").open("wb") as f:
            pickle.dump(vocab, f)

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = source.KcatPrediction(self.device, len(vocab["fp"]) + 1, len(vocab["word"]) + 1, 20, 3, 11, 3, 3).to(self.device)
        with torch.no_grad():
            for emb in (self.model.embed_fingerprint, self.model.embed_word):
                emb.weight[0].zero_()
                emb.padding_idx = 0
            examples = [next(r for r in d.samples["train"] if ("." in d.names["m"][r[1]]) == flag) for flag in (False, True)]
            examples.append(max(d.samples["train"], key=lambda r: len(d.names["p"][r[0]])))
            expected = torch.cat([
                self.model.forward(tuple(t.to(self.device) for t in (*self.ligands[m], self.proteins[p])))
                for p, m, _ in examples
            ]).flatten()
            actual = self.forward(examples)[0]
            torch.testing.assert_close(actual, expected, rtol=1e-3, atol=5e-4)
            audit["max_forward_difference"] = float((actual - expected).abs().max().item())
            print("DLKcat MASK_CHECK", audit["max_forward_difference"], flush=True)
        dump(out / "coverage.json", audit)
        self.opt = torch.optim.Adam(self.model.parameters(), lr=c["lr"], weight_decay=c["weight_decay"])

    def begin_epoch(self, epoch):
        if epoch % 10 == 0:
            self.opt.param_groups[0]["lr"] *= 0.5

    def forward(self, rows):
        model = self.model
        graphs = [self.ligands[m] for _, m, _ in rows]
        words = [self.proteins[p] for p, _, _ in rows]

        def padded(xs):
            tokens = pad_sequence(xs, batch_first=True)
            lengths = torch.tensor([len(x) for x in xs])
            mask = torch.arange(tokens.size(1))[None, :] < lengths[:, None]
            return tokens.to(self.device, non_blocking=True), mask.unsqueeze(-1).to(self.device, non_blocking=True)

        fp, gmask = padded([g[0] for g in graphs])
        seq, smask = padded(words)
        adj = torch.zeros(len(rows), fp.size(1), fp.size(1))
        for i, (nodes, a) in enumerate(graphs):
            adj[i, : len(nodes), : len(nodes)] = a
        adj = adj.to(self.device, non_blocking=True)

        x = model.embed_fingerprint(fp)
        for layer in model.W_gnn:
            x = x + torch.bmm(adj, torch.relu(layer(x)))
        comp = (x * gmask).sum(1) / gmask.sum(1)
        z = model.embed_word(seq).unsqueeze(1)
        for layer in model.W_cnn:
            z = torch.relu(layer(z)) * smask.unsqueeze(1)
        h = torch.relu(model.W_attention(comp))
        hs = torch.relu(model.W_attention(z.squeeze(1)))
        att = torch.tanh((h[:, None, :] * hs).sum(-1, keepdim=True))
        prot = (hs * att * smask).sum(1) / smask.sum(1)
        x = torch.cat((comp, prot), 1)
        for layer in model.W_out:
            x = torch.relu(layer(x))
        return model.W_interaction(x).flatten(), None
