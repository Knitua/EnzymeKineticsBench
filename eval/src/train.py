"""Unified training & automatic multi-slice evaluation driver for EnzymeBench_v1 Wave-1 kcat."""
from shared import *
from eval_suite import evaluate_predictions
import torch, random, time

def choose(d, c, out):
    name = c["model"]
    if name == "O2DENet-OmniESI":
        from o2_adapter import O2Adapter
        return O2Adapter(d, c, out)
    if name == "DLKcat":
        from dlk_adapter import DLKcat
        return DLKcat(d, c, out)
    if name == "CatPred":
        from catpred_adapter import CatPred
        return CatPred(d, c, out)
    if name == "CataPro":
        from pooled import CataPro
        return CataPro(d, c, out)
    if name == "Interkcat":
        from interkcat_adapter import InterkcatAdapter
        return InterkcatAdapter(d, c, out)
    from gcn_adapter import GraphAdapter
    return GraphAdapter(d, c, out)

def report(d, split_part, pred, out):
    return evaluate_predictions(d, split_part, pred, out)

def batches(data, batch, order=None, avoid_singleton=False):
    ix = list(range(len(data))) if order is None else list(order)
    n = len(ix)
    j = 0
    while j < n:
        end = min(j + batch, n)
        # Prevent BatchNorm1d crash on a trailing size-1 minibatch while keeping 100% training coverage
        if avoid_singleton and (n - end) == 1:
            end = n
        yield [data[i] for i in ix[j:end]]
        j = end

@torch.no_grad()
def infer(a, data, batch):
    a.model.eval()
    preds = []
    for b in batches(data, batch):
        preds.append(a.forward(b)[0].flatten().float().cpu())
    return torch.cat(preds).tolist()

def fit(d, c, out):
    if c["model"] in ("MVKcat-ET", "KinForm-H"):
        from second_trees import run_trees
        return run_trees(d, c, out, report)
    if c["model"] == "UniKP":
        from pooled import trees
        return trees(d, c, out, report)

    a = choose(d, c, out)
    m = a.model
    tr = d.samples["train"]
    va = d.samples["val"]
    batch = c["batch"]
    print("parameters", sum(p.numel() for p in m.parameters()), flush=True)

    # Probe with longest sequence and longest SMILES in train
    ix = [max(range(len(tr)), key=lambda i: len(d.names[k][tr[i][n]])) for n, k in enumerate(("p", "m"))]
    for i in range(len(tr)):
        if len(ix) >= batch:
            break
        if i not in ix:
            ix.append(i)
    sample = [tr[i] for i in ix]
    m.eval()
    with torch.no_grad():
        p = a.forward(sample)[0]
        require(len(p) == batch and torch.isfinite(p).all(), "probe forward failed")
        print("FORWARD_OK", len(p), "real train rows incl. longest seq & longest SMILES", flush=True)
    if "--probe" in sys.argv:
        return

    best = float("inf")
    patbest = best
    wait = 0
    start_epoch = 1
    rng = np.random.default_rng(c["seed"])
    yv = np.array([r[2] for r in va], dtype=np.float64)
    dev = next(m.parameters()).device
    grad_accum = int(c.get("grad_accum", 1))

    resume_dir = os.environ.get("EB_RESUME_FROM", "").strip()
    if resume_dir:
        rpath = Path(resume_dir)
        bpt = rpath / "best.pt"
        bjs = rpath / "best.json"
        hjs = rpath / "history.jsonl"
        require(bpt.exists() and bjs.exists(), f"missing resume checkpoint in {rpath}")
        m.load_state_dict(torch.load(bpt, map_location=dev, weights_only=True))
        binfo = json.loads(bjs.read_text())
        best = float(binfo["val_RMSE"])
        patbest = best
        torch.save(m.state_dict(), out / "best.pt")
        dump(out / "best.json", binfo)
        last_ep = int(binfo["epoch"])
        if hjs.exists():
            lines = [ln for ln in hjs.read_text().splitlines() if ln.strip()]
            if lines:
                (out / "history.jsonl").write_text("\n".join(lines) + "\n")
                last_rec = json.loads(lines[-1])
                last_ep = max(last_ep, int(last_rec["epoch"]))
                wait = int(last_rec.get("wait", 0))
        start_epoch = last_ep + 1
        # Advance LR scheduler if applicable so resumed epochs match schedule cleanly
        if hasattr(a, "cosine"):
            for _ in range(last_ep):
                a.cosine.step()
        if hasattr(a, "stepper"):
            steps_per_ep = math.ceil(len(tr) / batch)
            for _ in range(last_ep * steps_per_ep):
                a.stepper.step()
        print(f"RESUMED from {rpath}: start_epoch={start_epoch}, best_val_RMSE={best:.5f}, wait={wait}", flush=True)

    eval_only = os.environ.get("EB_EVAL_ONLY", "0") == "1"
    for epoch in range(start_epoch, (start_epoch if eval_only else c["epochs"] + 1)):
        if hasattr(a, "begin_epoch"):
            a.begin_epoch(epoch)
        m.train()
        start = time.monotonic()
        tot = 0.0
        count = 0
        a.opt.zero_grad(set_to_none=True)
        batch_list = list(batches(tr, batch, rng.permutation(len(tr)), avoid_singleton=True))
        n_steps = len(batch_list)
        for step, b in enumerate(batch_list, 1):
            y = torch.tensor([r[2] for r in b], dtype=torch.float32, device=dev)
            o = a.forward(b)
            require(o[0].shape == y.shape, f"pred shape {o[0].shape} vs {y.shape}")
            loss = a.loss(o, y) if hasattr(a, "loss") else torch.nn.functional.mse_loss(o[0], y)
            lv = float(loss.item())
            require(math.isfinite(lv), f"non-finite loss at epoch {epoch} step {step}")
            (loss / grad_accum).backward()
            if step % grad_accum == 0 or step == n_steps:
                a.opt.step()
                a.opt.zero_grad(set_to_none=True)
                if hasattr(a, "stepper"):
                    a.stepper.step()
            tot += lv * len(b)
            count += len(b)
            if (epoch == start_epoch and step in (1, 10, 50)) or step % 1000 == 0:
                print("TRAIN", epoch, step, count, round(tot / count, 6), round(time.monotonic() - start, 2), "s", flush=True)
        require(count == len(tr), "training coverage mismatch")
        if hasattr(a, "cosine"):
            a.cosine.step()

        val = infer(a, va, max(batch, 64) if c["model"] in ("CataPro", "DLKcat", "Interkcat") else batch)
        require(len(val) == len(va), "val coverage mismatch")
        rmse = float(np.sqrt(np.mean((yv - np.array(val)) ** 2)))
        require(math.isfinite(rmse), "non-finite val RMSE")
        if rmse < best:
            best = rmse
            torch.save(m.state_dict(), out / "model.tmp")
            (out / "model.tmp").replace(out / "best.pt")
            dump(out / "best.json", {"epoch": epoch, "val_RMSE": best})
        if rmse < patbest - c.get("min_delta", 0.0):
            wait = 0
            patbest = rmse
        else:
            wait += 1
        stats = {
            "epoch": epoch,
            "loss": tot / count,
            "val_RMSE": rmse,
            "best": best,
            "wait": wait,
            "elapsed_s": round(time.monotonic() - start, 2),
        }
        with (out / "history.jsonl").open("a") as f:
            f.write(json.dumps(stats) + "\n")
        print("EPOCH", stats, flush=True)
        if wait >= c.get("patience", 10**6):
            print(f"EARLY_STOP at epoch {epoch} (best={best:.5f})", flush=True)
            break

    m.load_state_dict(torch.load(out / "best.pt", map_location=dev, weights_only=True))
    eval_bs = max(batch, 64) if c["model"] in ("CataPro", "DLKcat", "Interkcat") else batch
    report(d, "val", infer(a, va, eval_bs), out)
    report(d, "test", infer(a, d.samples["test"], eval_bs), out)

if __name__ == "__main__":
    spec = json.loads((W / "configs/wave1_kcat.json").read_text())
    name = sys.argv[1]
    split = sys.argv[2] if len(sys.argv) > 2 and not sys.argv[2].startswith("--") else os.environ.get("EB_SPLIT", "m1_random")
    os.environ["EB_SPLIT"] = split
    seed = spec["seed"]
    c = dict(spec["models"][name], model=name, split=split, seed=seed, job=os.environ.get("SLURM_JOB_ID", "local"))
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = False
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True

    tag = f"{split}_s{seed}_{c['job']}"
    out = W / "runs" / split / name / tag
    out.mkdir(parents=True, exist_ok=True)
    d = Dataset(split)
    feat_meta = {}
    for k in c["features"]:
        mp = d.path(k).with_suffix(".json")
        if mp.exists():
            feat_meta[k] = json.loads(mp.read_text())
    dump(out / "config.json", dict(**c, dataset=d.summary, feature_metadata=feat_meta))
    print("START", name, split, torch.cuda.get_device_name() if torch.cuda.is_available() else "CPU", flush=True)
    fit(d, c, out)
    print("DONE", name, split, flush=True)
