"""CUDA-accelerated pinned ESM-C 600M SDK backbone, residue output at KinForm's hidden_states[24]."""
from shared import W, WEIGHTS_DIR, require, sys, np
import torch
from torch import nn

sys.path.insert(0, str(W / "vendor/esmc-sdk"))
from esm.layers.transformer_stack import TransformerStack
from esm.layers.regression_head import RegressionHead
from esm.utils.constants.esm3 import SEQUENCE_VOCAB

class Backbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(64, 1152)
        self.transformer = TransformerStack(1152, 18, None, 36, n_layers_geom=0, use_flash_attn=False)
        self.sequence_head = RegressionHead(1152, 64)

    def forward(self, tokens):
        return self.transformer(self.embed(tokens), sequence_id=tokens.ne(1))[2][24]

@torch.inference_mode()
def get_esmc(device="cuda"):
    dev = torch.device(device if torch.cuda.is_available() else "cpu")
    model = Backbone().eval()
    wpath = WEIGHTS_DIR / "esmc.pth"
    if not wpath.exists():
        wpath = W / "weights/esmc.pth"
    model.load_state_dict(torch.load(wpath, map_location="cpu", weights_only=True), strict=True)
    # Later layers have no effect on hidden_states[24]
    model.transformer.blocks = model.transformer.blocks[:25]
    model.to(dev)
    tokens = {s: i for i, s in enumerate(SEQUENCE_VOCAB)}
    require([tokens[k] for k in ("<cls>", "<pad>", "<eos>")] == [0, 1, 2], "special tokens")

    def encode(seqs):
        # Match KinForm's per-protein encoding (zero padding -> zero SDPA NaN risk)
        out = []
        for s in seqs:
            t = torch.tensor([[0] + [tokens.get(aa, tokens["<unk>"]) for aa in s] + [2]], device=dev)
            if dev.type == "cuda":
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    h = model(t)
            else:
                h = model(t)
            out.append(h[0, 1 : len(s) + 1].float().cpu().numpy().copy())
        return out

    # Sanity check
    v = encode(["QLHVY"])[0]
    require(v.shape == (5, 1152) and np.isfinite(v).all(), "esmc sanity check failed")
    return encode
