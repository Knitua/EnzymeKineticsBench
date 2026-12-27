"""Multi-GPU sharded per-residue ESM cache builder for EnzymeBench_v1.
Supports:
  - esm33      : ESM-2 650M layer 33 (limit 1024, fp16)
  - esm33long  : ESM-2 650M layer 33 (limit 2048, seqs > 1022, fp16)
  - o2esm33    : ESM-2 650M layer 33 with deterministic 10% mask (limit 1024, fp16)
  - esm36      : ESM-2 3B layer 36 (limit 1024, fp16)
  - esm150_l28 : ESM-2 150M hidden_states[28] (frozen input to unfrozen layers 28-29 for Interkcat, limit 1024, fp16)
Usage:
  python esm_cache.py compute <kind> <n_shards> [rank]
  python esm_cache.py join <kind> <n_shards>
"""
from shared import *
import time, torch

def shard_dir(d: Dataset, kind: str, n: int) -> Path:
    p = LOCAL_CACHE / f"shards_{kind}_n{n}_{d.fingerprint['p'][:12]}"
    p.mkdir(parents=True, exist_ok=True)
    return p

def get_ids_and_lengths(d: Dataset, kind: str):
    names = d.names["p"]
    if kind == "esm33long":
        ids = [i for i, s in enumerate(names) if len(s) > 1022]
        limit = 2048
    else:
        ids = list(range(len(names)))
        limit = 1024
    # Sort longest-first for even shard load balancing
    ids = sorted(ids, key=lambda i: (-len(names[i]), i))
    lengths = np.array([min(len(s), limit - 1) for s in names], dtype=np.int64)
    # Note: for HF AutoTokenizer (esm150_l28 & esm36 HF), max_length=1024 includes [CLS] and [EOS], so max real residues = 1022!
    if kind in ("esm150_l28", "esm36_hf"):
        lengths = np.array([min(len(s), 1022) for s in names], dtype=np.int64)
    return ids, lengths, limit

def mask_positions(seq_idx: int, length: int):
    rng = np.random.default_rng([42, seq_idx])
    return np.sort(rng.choice(int(length), max(1, round(length * 0.10)), replace=False))

@torch.inference_mode()
def compute(d: Dataset, kind: str, n: int, rank: int):
    torch.backends.cuda.matmul.allow_tf32 = True
    ids_all, lengths, limit = get_ids_and_lengths(d, kind)
    ids = ids_all[rank::n]
    sdir = shard_dir(d, kind, n)
    dest = sdir / f"part{rank}.npy"
    meta_p = sdir / f"part{rank}.json"
    width = {"esm33": 1280, "esm33long": 1280, "o2esm33": 1280, "esm36": 2560, "esm150_l28": 640}[kind]
    total_res = int(lengths[ids].sum())
    if dest.exists() and meta_p.exists():
        meta = json.loads(meta_p.read_text())
        if meta.get("ids") == ids and np.load(dest, mmap_mode="r").shape == (total_res, width):
            print("READY_SHARD", kind, rank, len(ids), flush=True)
            return

    names = d.names["p"]
    tmp = sdir / f"part{rank}.{os.getpid()}.partial.npy"
    out = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.float16, shape=(total_res, width))
    start = time.time()
    print(f"START {kind} shard {rank}/{n}: {len(ids)} seqs, {total_res} residues", flush=True)

    if kind in ("esm33", "esm33long", "o2esm33"):
        import esm
        stem = "esm2_t33_650M_UR50D"
        wpath = WEIGHTS_DIR / f"{stem}.pt"
        if wpath.exists():
            model, alpha = esm.pretrained.load_model_and_alphabet_core(stem, torch.load(wpath, map_location="cpu", weights_only=False), None)
        else:
            model, alpha = esm.pretrained.esm2_t33_650M_UR50D()
        model.eval().cuda()
        encode = alpha.get_batch_converter()
        off = 0
        j = 0
        while j < len(ids):
            lmax = min(len(names[ids[j]]) + 2, limit)
            bs = min(len(ids) - j, 32, max(1, 8192 // lmax))
            batch = ids[j : j + bs]
            toks = encode([(str(p), names[p]) for p in batch])[2][:, :limit].clone()
            if kind == "o2esm33":
                for b, p in enumerate(batch):
                    pos = 1 + mask_positions(p, int(lengths[p]))
                    toks[b, pos] = alpha.mask_idx
            toks = toks.cuda(non_blocking=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                z = model(toks, repr_layers=[33], return_contacts=False)["representations"][33]
            z = z.half().cpu().numpy()
            require(np.isfinite(z).all(), f"nonfinite {kind} batch {j}")
            for b, p in enumerate(batch):
                k = int(lengths[p])
                out[off : off + k] = z[b, 1 : 1 + k]
                off += k
            j += bs
            if j == bs or j == len(ids) or j % 800 < bs:
                print(f"PROGRESS {kind} r{rank}: {j}/{len(ids)} ({round(time.time()-start,1)}s)", flush=True)
        require(off == total_res, "residue total mismatch")

    elif kind == "esm36":
        # Prefer optional local HuggingFace ESM2-3B directory if EB_LOCAL_ESM3B_DIR is set
        # or fair-esm esm2_t36_3B_UR50D.pt
        hf_local = Path(os.environ.get("EB_LOCAL_ESM3B_DIR", "")) if os.environ.get("EB_LOCAL_ESM3B_DIR") else Path("/nonexistent")
        wpath = WEIGHTS_DIR / "esm2_t36_3B_UR50D.pt"
        if wpath.exists():
            import esm
            model, alpha = esm.pretrained.load_model_and_alphabet_core("esm2_t36_3B_UR50D", torch.load(wpath, map_location="cpu", weights_only=False), None)
            model.eval().cuda()
            encode = alpha.get_batch_converter()
            off = 0
            j = 0
            while j < len(ids):
                lmax = min(len(names[ids[j]]) + 2, limit)
                bs = min(len(ids) - j, 16, max(1, 4096 // lmax))
                batch = ids[j : j + bs]
                toks = encode([(str(p), names[p]) for p in batch])[2][:, :limit].cuda(non_blocking=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    z = model(toks, repr_layers=[36], return_contacts=False)["representations"][36]
                z = z.half().cpu().numpy()
                require(np.isfinite(z).all(), f"nonfinite esm36 batch {j}")
                for b, p in enumerate(batch):
                    k = int(lengths[p])
                    out[off : off + k] = z[b, 1 : 1 + k]
                    off += k
                j += bs
                if j == bs or j == len(ids) or j % 400 < bs:
                    print(f"PROGRESS esm36 r{rank}: {j}/{len(ids)} ({round(time.time()-start,1)}s)", flush=True)
            require(off == total_res, "residue total mismatch")
        else:
            from transformers import AutoTokenizer, EsmModel
            src = str(hf_local) if hf_local.is_dir() else str(WEIGHTS_DIR / "esm2_t36_3B_UR50D")
            tok = AutoTokenizer.from_pretrained(src, local_files_only=True)
            model = EsmModel.from_pretrained(src, local_files_only=True, torch_dtype=torch.bfloat16).eval().cuda()
            # Note: HF EsmModel last_hidden_state includes emb_layer_norm_after = fair-esm repr_layers[36]!
            # For sequences of length >= 1023, fair-esm slices [:, :1024] keeping 1023 residues (no EOS).
            # We reproduce exact 1023-residue truncation by feeding seq[:1023] and taking indices 1:1+k!
            off = 0
            j = 0
            while j < len(ids):
                lmax = min(len(names[ids[j]]) + 2, 1025)
                bs = min(len(ids) - j, 16, max(1, 4096 // lmax))
                batch = ids[j : j + bs]
                seqs = [names[p][:1023] for p in batch]
                enc = tok(seqs, return_tensors="pt", padding=True, truncation=False, add_special_tokens=True)
                input_ids = enc["input_ids"][:, :1024].cuda(non_blocking=True)
                attn_mask = enc["attention_mask"][:, :1024].cuda(non_blocking=True)
                z = model(input_ids=input_ids, attention_mask=attn_mask).last_hidden_state
                z = z.half().cpu().numpy()
                require(np.isfinite(z).all(), f"nonfinite esm36_hf batch {j}")
                for b, p in enumerate(batch):
                    k = int(lengths[p])
                    out[off : off + k] = z[b, 1 : 1 + k]
                    off += k
                j += bs
                if j == bs or j == len(ids) or j % 400 < bs:
                    print(f"PROGRESS esm36(HF) r{rank}: {j}/{len(ids)} ({round(time.time()-start,1)}s)", flush=True)
            require(off == total_res, "residue total mismatch")

    elif kind == "esm150_l28":
        # Exact frozen input to encoder.layer[28] of facebook/esm2_t30_150M_UR50D (max_length=1024 incl CLS+EOS => <=1022 residues)
        from transformers import AutoTokenizer, EsmModel
        src = str(WEIGHTS_DIR / "esm2_t30_150M_UR50D")
        tok = AutoTokenizer.from_pretrained(src, local_files_only=True)
        model = EsmModel.from_pretrained(src, local_files_only=True, torch_dtype=torch.bfloat16).eval().cuda()
        # Keep only layers 0..27 (outputs hidden_states[28])
        model.encoder.layer = model.encoder.layer[:28]
        off = 0
        j = 0
        while j < len(ids):
            lmax = min(len(names[ids[j]]) + 2, 1024)
            bs = min(len(ids) - j, 64, max(1, 16384 // lmax))
            batch = ids[j : j + bs]
            enc = tok([names[p] for p in batch], return_tensors="pt", padding=True, truncation=True, max_length=1024, add_special_tokens=True)
            input_ids = enc["input_ids"].cuda(non_blocking=True)
            attn_mask = enc["attention_mask"].cuda(non_blocking=True)
            # Run embeddings + layers 0..27 directly (NO emb_layer_norm_after!)
            emb = model.embeddings(input_ids=input_ids, attention_mask=attn_mask)
            ext_mask = model.get_extended_attention_mask(attn_mask, input_ids.size())
            h = emb
            for layer in model.encoder.layer:
                h = layer(h, attention_mask=ext_mask)[0]
            h = h.half().cpu().numpy()
            require(np.isfinite(h).all(), f"nonfinite esm150_l28 batch {j}")
            for b, p in enumerate(batch):
                k = int(lengths[p])
                out[off : off + k] = h[b, 1 : 1 + k]
                off += k
            j += bs
            if j == bs or j == len(ids) or j % 1000 < bs:
                print(f"PROGRESS esm150_l28 r{rank}: {j}/{len(ids)} ({round(time.time()-start,1)}s)", flush=True)
        require(off == total_res, "residue total mismatch")

    out.flush()
    del out
    dump(meta_p, {"ids": ids, "total_res": total_res, "width": width})
    tmp.replace(dest)
    print(f"DONE_SHARD {kind} r{rank} in {round(time.time()-start,1)}s", flush=True)

def join(d: Dataset, kind: str, n: int):
    ids_all, lengths, limit = get_ids_and_lengths(d, kind)
    chosen = set(ids_all)
    width = {"esm33": 1280, "esm33long": 1280, "o2esm33": 1280, "esm36": 2560, "esm150_l28": 640}[kind]
    sdir = shard_dir(d, kind, n)
    off = np.cumsum([0] + [int(lengths[i]) if i in chosen else 0 for i in range(len(d.names["p"]))], dtype=np.int64)
    dest = d.cache_root(kind) / f"{kind}.npy"
    tmp = dest.with_name(f"{kind}.{os.getpid()}.partial.npy")
    out = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.float16, shape=(int(off[-1]), width))
    seen = set()
    for rank in range(n):
        meta = json.loads((sdir / f"part{rank}.json").read_text())
        q = ids_all[rank::n]
        require(q == meta["ids"], f"shard order mismatch {kind} rank {rank}")
        blk = np.load(sdir / f"part{rank}.npy", mmap_mode="r")
        pos = 0
        for p in q:
            k = int(lengths[p])
            chunk = blk[pos : pos + k]
            require(p not in seen and np.isfinite(chunk).all(), f"bad chunk {kind} seq {p}")
            out[off[p] : off[p + 1]] = chunk
            seen.add(p)
            pos += k
        require(pos == len(blk), f"block length mismatch rank {rank}")
    require(seen == chosen, f"incomplete coverage for {kind}: {len(seen)} vs {len(chosen)}")
    out.flush()
    np.save(d.cache_root(kind) / f"{kind}_offset.npy", off)
    tmp.replace(dest)
    d.commit(kind, "p", out, {"kind": kind, "limit": limit, "shards": n, "proteins": len(seen)}, dest=dest)
    # Clean up shard scratch files to free disk space
    for rank in range(n):
        (sdir / f"part{rank}.npy").unlink(missing_ok=True)
        (sdir / f"part{rank}.json").unlink(missing_ok=True)
    try:
        sdir.rmdir()
    except OSError:
        pass

if __name__ == "__main__":
    verb, kind, n = sys.argv[1], sys.argv[2], int(sys.argv[3])
    d = Dataset()
    if verb == "compute":
        rank = int(sys.argv[4]) if len(sys.argv) > 4 else int(os.environ.get("SLURM_ARRAY_TASK_ID", 0))
        compute(d, kind, n, rank)
    elif verb == "join":
        join(d, kind, n)
    else:
        raise ValueError(verb)
