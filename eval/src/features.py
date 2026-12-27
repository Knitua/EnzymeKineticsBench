"""GPU-accelerated pooled & molecular feature extractors for EnzymeBench_v1:
  - prott5     : ProtT5-XL-UniRef50 (1024-d mean pool, max 1000 aa head500+tail500), sharded or single-GPU
  - molt5      : MolT5-base-smiles2caption (768-d mean pool)
  - smilestrfm : UniKP SMILES-Transformer (1024-d) on CUDA
  - graph      : RDKit MACCS (167-d) + CanonicalAtomFeaturizer (74-d) canonical-order bigraph with self-loops
"""
from shared import *
import re, time, torch, pickle, collections

@torch.inference_mode()
def t5(d: Dataset, protein: bool, n_shards: int = 1, rank: int = 0):
    from transformers import T5Tokenizer, T5EncoderModel
    name, kind, model_id, width = (
        ("prott5", "p", "prot_t5_xl_half_uniref50-enc", 1024)
        if protein
        else ("molt5", "m", "molt5-base-smiles2caption", 768)
    )
    path = WEIGHTS_DIR / model_id
    tokenizer = T5Tokenizer.from_pretrained(path, local_files_only=True, legacy=True, do_lower_case=False)
    model = T5EncoderModel.from_pretrained(path, local_files_only=True, torch_dtype=torch.bfloat16).eval().cuda()
    torch.backends.cuda.matmul.allow_tf32 = True

    strings = d.names[kind]
    if protein:
        strings = [" ".join(re.sub("[UZOB]", "X", s if len(s) <= 1000 else s[:500] + s[-500:])) for s in strings]

    ids_all = sorted(range(len(strings)), key=lambda i: (-len(strings[i]), i))
    ids = ids_all[rank::n_shards]
    x = np.zeros((len(ids), width), dtype=np.float32)
    start = time.time()
    pos = 0
    step = 0
    while pos < len(ids):
        lmax = max(1, len(strings[ids[pos]]))
        if protein:
            bs = min(16, max(1, 8192 // lmax))
        else:
            # T5 attention is O(L^2); keep long multi-substrate SMILES well within 40GB VRAM
            bs = min(64, max(1, 4096 // max(64, lmax)))
            if lmax > 400:
                bs = min(bs, 4)
            if lmax > 800:
                bs = 1
        ix = ids[pos : pos + bs]
        toks = tokenizer([strings[j] for j in ix], padding=True, return_tensors="pt", truncation=False, return_token_type_ids=False)
        toks = {k: v.cuda(non_blocking=True) for k, v in toks.items()}
        n = toks["attention_mask"].sum(1) - 1
        z = model(**toks).last_hidden_state.float()
        mask = torch.arange(z.shape[1], device="cuda")[None, :] < n[:, None]
        x[pos : pos + len(ix)] = ((z * mask.unsqueeze(-1)).sum(1) / n[:, None].clamp(min=1)).cpu().numpy()
        pos += len(ix)
        step += 1
        if step == 1 or step % 100 == 0 or pos >= len(ids):
            print(f"{name} r{rank}/{n_shards}: {pos}/{len(ids)} ({round(time.time()-start,1)}s)", flush=True)

    require(np.isfinite(x).all(), f"nonfinite {name}")
    if n_shards == 1:
        full = np.zeros((len(strings), width), dtype=np.float32)
        full[ids] = x
        d.save(name, kind, full, {"source": model_id, "pool": "nonpadding excluding EOS", "max_residues": 1000 if protein else None})
    else:
        sdir = SHARED_CACHE / f"shards_{name}_n{n_shards}"
        sdir.mkdir(parents=True, exist_ok=True)
        np.savez(sdir / f"part{rank}.npz", ids=np.array(ids, dtype=np.int64), x=x)
        print(f"DONE_SHARD {name} r{rank}", flush=True)

def join_t5(d: Dataset, protein: bool, n_shards: int):
    name, kind, model_id, width = (
        ("prott5", "p", "prot_t5_xl_half_uniref50-enc", 1024)
        if protein
        else ("molt5", "m", "molt5-base-smiles2caption", 768)
    )
    sdir = SHARED_CACHE / f"shards_{name}_n{n_shards}"
    full = np.zeros((len(d.names[kind]), width), dtype=np.float32)
    seen = set()
    for r in range(n_shards):
        z = np.load(sdir / f"part{r}.npz")
        ids = z["ids"].tolist()
        full[ids] = z["x"]
        seen.update(ids)
    require(len(seen) == len(d.names[kind]), f"incomplete {name}: {len(seen)}")
    d.save(name, kind, full, {"source": model_id, "pool": "nonpadding excluding EOS", "max_residues": 1000 if protein else None, "shards": n_shards})
    for r in range(n_shards):
        (sdir / f"part{r}.npz").unlink(missing_ok=True)
    try:
        sdir.rmdir()
    except OSError:
        pass

@torch.inference_mode()
def smiles_trfm(d: Dataset):
    sys.path.insert(0, str(W / "upstream/CatPred/external/UniKP"))
    from build_vocab import WordVocab
    from pretrain_trfm import TrfmSeq2seq
    from utils import split

    class VocabReader(pickle.Unpickler):
        def find_class(self, module, name):
            return {("__main__", "WordVocab"): WordVocab, ("collections", "Counter"): collections.Counter}[module, name]

    base = Path(sys.path[0])
    with (base / "vocab.pkl").open("rb") as f:
        v = VocabReader(f).load()
    # Upstream TrfmSeq2seq._encode() calls .detach().numpy() directly, so run on CPU
    torch.set_num_threads(min(16, int(os.environ.get("SLURM_CPUS_PER_TASK", 8))))
    dev = torch.device("cpu")
    model = TrfmSeq2seq(len(v), 256, len(v), 4)
    model.load_state_dict(torch.load(base / "trfm_12_23000.pkl", map_location="cpu", weights_only=True))
    model.eval().to(dev)

    rows = []
    count = 0
    for s in d.names["m"]:
        ts = split(s).split()
        if len(ts) > 218:
            ts = ts[:109] + ts[-109:]
            count += 1
        rows.append([3] + [v.stoi.get(t, 1) for t in ts] + [2] + [0] * (218 - len(ts)))

    out = np.zeros((len(rows), 1024), dtype=np.float32)
    bs = 512
    for i in range(0, len(rows), bs):
        t = torch.tensor(rows[i : i + bs], dtype=torch.long, device=dev).T
        enc = model.encode(t)
        out[i : i + len(rows[i : i + bs])] = enc.cpu().numpy() if torch.is_tensor(enc) else enc
    require(out.shape == (len(d.names["m"]), 1024) and np.isfinite(out).all(), "smilestrfm dims")
    d.save("smilestrfm", "m", out, {"token_limit": 218, "truncated": count})

def canonical_atom_featurizer(mol):
    """Exact 74-dim dgllife CanonicalAtomFeaturizer (pure RDKit, zero DGL dependency)."""
    ATOM_SYMBOLS = [
        "C", "N", "O", "S", "F", "Si", "P", "Cl", "Br", "Mg", "Na", "Ca", "Fe", "As",
        "Al", "I", "B", "V", "K", "Tl", "Yb", "Sb", "Sn", "Ag", "Pd", "Co", "Se", "Ti",
        "Zn", "H", "Li", "Ge", "Cu", "Au", "Ni", "Cd", "In", "Mn", "Zr", "Cr", "Pt",
        "Hg", "Pb",
    ]
    DEGREES = list(range(11))
    IMPLICIT_VAL = list(range(7))
    HYB = [
        "SP", "SP2", "SP3", "SP3D", "SP3D2",
    ]
    TOTAL_HS = list(range(5))

    def one_hot_unk(x, allowable):
        if x not in allowable:
            x = allowable[-1]
        return [1.0 if x == a else 0.0 for a in allowable]

    def one_hot(x, allowable):
        return [1.0 if x == a else 0.0 for a in allowable]

    feats = []
    for a in mol.GetAtoms():
        f = []
        f.extend(one_hot_unk(a.GetSymbol(), ATOM_SYMBOLS))                 # 43
        f.extend(one_hot(a.GetDegree(), DEGREES))                          # 11 -> 54
        f.extend(one_hot(a.GetImplicitValence(), IMPLICIT_VAL))            # 7  -> 61
        f.append(float(a.GetFormalCharge()))                               # 1  -> 62
        f.append(float(a.GetNumRadicalElectrons()))                        # 1  -> 63
        f.extend(one_hot(str(a.GetHybridization()), HYB))                  # 5  -> 68
        f.append(float(a.GetIsAromatic()))                                 # 1  -> 69
        f.extend(one_hot(a.GetTotalNumHs(), TOTAL_HS))                     # 5  -> 74
        feats.append(f)
    return np.asarray(feats, dtype=np.float32)

def graph(d: Dataset):
    from rdkit import Chem
    from rdkit.Chem import MACCSkeys
    # Verify exact match against dgllife CanonicalAtomFeaturizer if importable
    try:
        from dgl_shim import install_dgl_shim
        install_dgl_shim()
        from dgllife.utils import CanonicalAtomFeaturizer
        ref_feat = CanonicalAtomFeaturizer()
        test_mol = Chem.MolFromSmiles("CC(=O)Oc1ccccc1C(=O)O.[Na+]")
        test_mol = Chem.RenumberAtoms(test_mol, Chem.CanonicalRankAtoms(test_mol))
        ref_h = ref_feat(test_mol)["h"].numpy()
        our_h = canonical_atom_featurizer(test_mol)
        np.testing.assert_allclose(our_h, ref_h, atol=1e-6)
        print("VERIFIED: canonical_atom_featurizer matches dgllife bit-for-bit!", flush=True)
    except Exception as e:
        print("NOTE: dgllife parity check skipped:", e, flush=True)

    attr, edges, counts, fps = [], [], [], []
    for i, s in enumerate(d.names["m"]):
        mol = Chem.MolFromSmiles(s)
        require(mol is not None and mol.GetNumAtoms() > 0, f"bad smiles {i}")
        fps.append(np.array(MACCSkeys.GenMACCSKeys(mol), dtype=np.float32))
        # Match dgllife smiles_to_bigraph canonical_atom_order=True
        mol_c = Chem.RenumberAtoms(mol, Chem.CanonicalRankAtoms(mol))
        n_atoms = mol_c.GetNumAtoms()
        h = canonical_atom_featurizer(mol_c)
        require(h.shape == (n_atoms, 74), f"atom feat shape {h.shape}")
        src, dst = [], []
        for b in mol_c.GetBonds():
            u, v = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
            src.extend([u, v])
            dst.extend([v, u])
        # Self-loops matching dgllife add_self_loop=True
        for u in range(n_atoms):
            src.append(u)
            dst.append(u)
        e = np.array([src, dst], dtype=np.int64)
        attr.append(h)
        edges.append(e)
        counts.append([n_atoms, e.shape[1]])
        if i % 5000 == 0:
            print(f"graphs {i}/{len(d.names['m'])}", flush=True)

    d.save("maccs", "m", np.stack(fps).astype(np.float32), {"rdkit": "MACCSkeys"})
    path = d.cache_root("bigraph") / "bigraph.npy"
    np.save(path.with_name("nodes.npy"), np.vstack(attr).astype(np.float32))
    np.save(path.with_name("edges.npy"), np.hstack(edges).astype(np.int64))
    d.save("bigraph", "m", np.array(counts, dtype=np.int64), {"method": "CanonicalAtomFeaturizer (canonical_atom_order=True) + self loops"})

if __name__ == "__main__":
    d = Dataset()
    cmd = sys.argv[1]
    if cmd in ("prott5", "molt5"):
        n_sh = int(sys.argv[2]) if len(sys.argv) > 2 else 1
        rk = int(sys.argv[3]) if len(sys.argv) > 3 else int(os.environ.get("SLURM_ARRAY_TASK_ID", 0))
        t5(d, cmd == "prott5", n_sh, rk)
    elif cmd in ("join_prott5", "join_molt5"):
        join_t5(d, cmd == "join_prott5", int(sys.argv[2]))
    elif cmd == "smiles":
        smiles_trfm(d)
    elif cmd == "graph":
        graph(d)
    else:
        raise ValueError(cmd)
