"""CatPred adapter for EnzymeBench_v1 (D-MPNN + ESM-2 650M with esm33long up to 2047 aa, MVE loss)."""
from shared import *
import torch

class CatPred:
    def __init__(self, d: Dataset, cfg: dict, out: Path):
        sys.path.insert(0, str(W / "vendor"))
        from catpred.args import TrainArgs
        from catpred.models import MoleculeModel
        from catpred.features import MolGraph, BatchMolGraph
        from catpred.utils import build_optimizer, build_lr_scheduler

        self.Batch = BatchMolGraph
        self.Mol = MolGraph
        self.mols = {}
        self.d = d
        self.base = Residues(d, "esm33")
        self.long = Residues(d, "esm33long")
        ys = np.array([y for _, _, y in d.samples["train"]], dtype=np.float64)
        self.mu = float(ys.mean())
        self.sd = float(ys.std())

        train_csv = DATA_DIR / "splits" / d.split_name / "train.csv"
        meta_path = W / "meta" / f"dataset_{d.split_name}.json"
        if not meta_path.exists():
            dump(meta_path, d.summary)

        args = TrainArgs().parse_args([
            "--data_path", str(train_csv),
            "--dataset_type", "regression",
            "--smiles_columns", "reactant_smiles",
            "--target_columns", "log10_kcat_max",
            "--ensemble_size", "1",
            "--seq_embed_dim", "36",
            "--seq_self_attn_nheads", "6",
            "--loss_function", "mve",
            "--batch_size", str(cfg["batch"]),
            "--epochs", str(cfg["epochs"]),
            "--save_dir", str(out),
            "--add_esm_feats",
            "--seed", str(cfg["seed"]),
            "--pytorch_seed", str(cfg["seed"]),
        ])
        args.protein_records_path = str(meta_path)
        args.task_names = ["log10_kcat_max"]
        args.features_size = 0
        args.train_data_size = len(ys)
        self.model = MoleculeModel(args).cuda()
        self.opt = build_optimizer(self.model, args)
        self.stepper = build_lr_scheduler(self.opt, args)
        dump(out / "normalization.json", {
            "mean": self.mu,
            "std": self.sd,
            "source": f"{d.split_name}/train",
            "warmup": args.warmup_epochs,
            "init_lr": args.init_lr,
            "max_lr": args.max_lr,
            "final_lr": args.final_lr,
        })

    def forward(self, rows):
        mols, proteins = [], []
        for p, m, _ in rows:
            seq = self.d.names["p"][p]
            f = self.long[p] if len(seq) > 1022 else self.base[p]
            require(len(f) == min(len(seq), 2047), f"CatPred ESM alignment p={p}")
            proteins.append({"seq": seq[: len(f)], "esm2_feats": torch.from_numpy(np.array(f, copy=True)).float()})
            if m not in self.mols:
                self.mols[m] = self.Mol(self.d.names["m"][m])
            mols.append(self.mols[m])
        g = self.Batch(mols, [None] * len(mols), proteins)
        out = self.model([g])
        return out[:, 0] * self.sd + self.mu, out

    def loss(self, outputs, y):
        mu, var = outputs[1].unbind(1)
        return (torch.log(2 * math.pi * var) * 0.5 + (mu - (y - self.mu) / self.sd).square() / (2 * var)).mean()
