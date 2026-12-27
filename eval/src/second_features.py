"""CUDA-accelerated sharded protein feature extractor for MVKcat-ET (mvfull) & KinForm-H (kin_t5sites, kin_esm2, kin_esmc).
Inputs are sequence-only, labels never enter this file.
"""
from shared import *
import re, time, torch, yaml

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
if DEVICE.type == "cuda":
    torch.backends.cuda.matmul.allow_tf32 = True

def get_t5():
    from transformers import T5Tokenizer, T5EncoderModel
    path = WEIGHTS_DIR / "prot_t5_xl_half_uniref50-enc"
    tokenizer = T5Tokenizer.from_pretrained(path, local_files_only=True, legacy=True, do_lower_case=False)
    model = T5EncoderModel.from_pretrained(path, local_files_only=True, torch_dtype=torch.bfloat16 if DEVICE.type == "cuda" else torch.float32).eval().to(DEVICE)

    def encode(seqs):
        batch = [" ".join(re.sub("[UZOB]", "X", s)) for s in seqs]
        a = tokenizer(batch, padding=True, return_tensors="pt", truncation=False, return_token_type_ids=False)
        require(a.attention_mask.sum(1).tolist() == [len(s) + 1 for s in seqs], "ProtT5 residue alignment")
        a = {k: v.to(DEVICE, non_blocking=True) for k, v in a.items()}
        x = model(**a).last_hidden_state.float().cpu()
        return [v[: len(s)].numpy().copy() for v, s in zip(x, seqs)]

    return encode

def get_sites():
    base = W / "upstream/KinForm/code/pseq2sites/Pseq2Sites"
    sys.path.insert(0, str(base))
    from modules.Encoders import Pseq2Sites
    from modules.helpers import prepare_prots_input
    cfg = yaml.safe_load((base / "configuration_temp.yml").read_text())
    model = Pseq2Sites(cfg).eval().to(DEVICE)
    ck = torch.load(base / "results/model/Pseq2Sites.pth", map_location="cpu", weights_only=True)
    model.load_state_dict(ck["state_dict"], strict=True)

    def predict(seqs, arr):
        items = [(str(j), f, s) for j, (f, s) in enumerate(zip(arr, seqs))]
        args = prepare_prots_input(cfg, items, training=False)
        args_dev = [a.to(DEVICE) if torch.is_tensor(a) else a for a in args]
        logits = model(*args_dev)[1]
        probs = (logits * args_dev[2]).sigmoid().float().cpu().numpy()
        return [np.round(prob[: len(s)].astype(np.float64), 6) for s, prob in zip(seqs, probs)]

    return predict

def get_esm2():
    import esm
    key = "esm2_t33_650M_UR50D"
    wpath = WEIGHTS_DIR / f"{key}.pt"
    if wpath.exists():
        model, alpha = esm.pretrained.load_model_and_alphabet_core(key, torch.load(wpath, map_location="cpu", weights_only=False), None)
    else:
        model, alpha = esm.pretrained.esm2_t33_650M_UR50D()
    model.eval().to(DEVICE)
    batch = alpha.get_batch_converter()

    def encode(seqs):
        tokens = batch([(str(j), s) for j, s in enumerate(seqs)])[2].to(DEVICE, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(DEVICE.type == "cuda")):
            x = model(tokens, repr_layers=[26], return_contacts=False)["representations"][26]
        x = x.float().cpu()
        return [v[1 : 1 + len(s)].numpy().copy() for v, s in zip(x, seqs)]

    return encode

def seq_kin(s: str) -> str:
    return s[:749] + s[-749:] if len(s) > 1499 else s

def shard_ids(d: Dataset, kind: str, rank: int, n: int):
    seqs = d.names["p"]
    ids = [i for i, s in enumerate(seqs) if kind != "mvlong" or len(s) > 1000]
    return sorted(ids, key=lambda i: (-len(seqs[i]), i))[rank::n]

def folder(d: Dataset, n: int) -> Path:
    p = SHARED_CACHE / f"b2-n{n}-{d.fingerprint['p'][:12]}"
    p.mkdir(parents=True, exist_ok=True)
    return p

def save_npz(p: Path, **cols):
    for k, x in cols.items():
        require(np.isfinite(x).all(), f"nonfinite {k}")
    tmp = p.with_suffix(f".{os.getpid()}.part.npz")
    np.savez(tmp, **cols)
    tmp.replace(p)

def pool(f: np.ndarray, w: np.ndarray) -> np.ndarray:
    require(f.ndim == 2 and w.shape == (len(f),) and np.isfinite(w).all() and w.sum() > 0, "site alignment")
    return np.concatenate([np.average(f, axis=0, weights=w), f.mean(0)]).astype("f")

@torch.inference_mode()
def compute(d: Dataset, kind: str, rank: int, n: int):
    path = folder(d, n)
    dest = path / f"{kind}-{rank}.npz"
    ids = shard_ids(d, kind, rank, n)
    if dest.exists():
        require(np.array_equal(np.load(dest)["ids"], ids), str(dest))
        print("READY", dest, flush=True)
        return
    seqs = d.names["p"]
    raw = [seqs[i] if kind == "mvlong" else seq_kin(seqs[i]) for i in ids]
    print(f"START {kind} r{rank}/{n}: {len(ids)} seqs, {sum(map(len, raw))} aa, dev={DEVICE}", flush=True)
    if kind == "t5sites":
        sites = get_sites()
    elif kind in ("esmc", "esm2"):
        z = np.load(path / f"t5sites-{rank}.npz")
        require(np.array_equal(z["ids"], ids), "site order")
        ww = z["sites"]
        offsets = z["offsets"]
        require(np.array_equal(np.diff(offsets), list(map(len, raw))), "site lengths")

    if kind in ("mvlong", "t5sites"):
        encoder = get_t5()
    elif kind == "esm2":
        encoder = get_esm2()
    elif kind == "esmc":
        from esmc_adapter import get_esmc
        encoder = get_esmc(str(DEVICE))
    else:
        raise ValueError(kind)

    vectors, ws = [], []
    i = 0
    start = time.time()
    max_tok_budget = 6144 if (DEVICE.type == "cuda" and kind != "mvlong") else 3072
    while i < len(ids):
        max_b = 16 if (DEVICE.type == "cuda" and kind != "esmc") else 4
        b = min(max_b, max(1, max_tok_budget // max(1, len(raw[i]))))
        chunk = raw[i : i + b]
        try:
            ff = encoder(chunk)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            ff = [encoder([s])[0] for s in chunk]
        require(len(ff) == len(chunk), f"{kind} lost input rows")
        if kind == "t5sites":
            weights = sites(chunk, ff)
            ws.extend(weights)
        for j, (s, f) in enumerate(zip(chunk, ff)):
            require(f.shape[0] == len(s), f"{kind} idx {ids[i+j]}: {len(s)} vs {f.shape}")
            require(np.isfinite(f).all(), f"{kind} idx {ids[i+j]}: nonfinite")
            if kind == "mvlong":
                vectors.append(f.mean(0).astype("f"))
            else:
                w = weights[j] if kind == "t5sites" else ww[offsets[i + j] : offsets[i + j + 1]]
                vectors.append(pool(f, w))
        i += len(chunk)
        if i == len(chunk) or i == len(ids) or i % 200 < len(chunk):
            print(f"PROGRESS {kind} r{rank}: {i}/{len(ids)} ({round(time.time()-start, 1)}s)", flush=True)

    data = {"ids": np.array(ids, dtype=np.int64), "features": np.stack(vectors).astype("f")}
    if kind == "t5sites":
        data.update(sites=np.concatenate(ws), offsets=np.cumsum([0] + list(map(len, raw)), dtype=np.int64))
    save_npz(dest, **data)
    print(f"DONE {kind} r{rank} ({len(ids)} seqs) in {round(time.time()-start, 1)}s", flush=True)

def join(d: Dataset, kind: str, n: int):
    path = folder(d, n)
    blocks, ix = [], []
    for r in range(n):
        z = np.load(path / f"{kind}-{r}.npz")
        require(np.array_equal(z["ids"], shard_ids(d, kind, r, n)), f"shard alignment {kind} {r}")
        blocks.append(z["features"])
        ix.extend(z["ids"].tolist())
    require(len(ix) == len(set(ix)), "duplicate shard ids")
    x = np.vstack(blocks).astype("f")
    if kind == "mvlong":
        a = d.read("prott5").copy()
        require(set(ix) == {i for i, s in enumerate(d.names["p"]) if len(s) > 1000}, "long sequences mismatch")
        a[ix] = x
        d.save("mvfull", "p", a, {
            "source": "ProtT5-XL-UniRef50 half encoder, last layer",
            "pool": "residue mean without EOS",
            "recomputed_long": len(ix),
            "max_residues": None,
        })
    else:
        require(sorted(ix) == list(range(len(d.names["p"]))), "incomplete protein coverage")
        d.save("kin_" + kind, "p", x[np.argsort(ix)], {
            "pool": "Pseq2Sites weighted mean + global mean",
            "layer": {"esm2": 26, "esmc": 24, "t5sites": "last"}[kind],
            "max_residues": 1499,
            "shards": n,
        })

if __name__ == "__main__":
    verb, kind, n = sys.argv[1], sys.argv[2], int(sys.argv[3])
    d = Dataset()
    if verb == "compute":
        rank = int(sys.argv[4]) if len(sys.argv) > 4 else int(os.environ.get("SLURM_ARRAY_TASK_ID", 0))
        compute(d, kind, rank, n)
    elif verb == "join" and kind == "kinall":
        for key in ("t5sites", "esm2", "esmc"):
            join(d, key, n)
    elif verb == "join":
        join(d, kind, n)
    else:
        raise ValueError(verb)
