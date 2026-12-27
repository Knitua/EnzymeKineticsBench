"""Download pretrained weights needed for Wave-1 evaluation via curl / mirror."""
import os, sys, subprocess
from pathlib import Path
import certifi

os.environ["SSL_CERT_FILE"] = certifi.where()
os.environ["REQUESTS_CA_BUNDLE"] = certifi.where()
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
from huggingface_hub import snapshot_download, hf_hub_download

WEIGHTS = Path(os.environ.get("EB_WEIGHTS_DIR", W / "weights"))
WEIGHTS.mkdir(parents=True, exist_ok=True)
MODE = sys.argv[1] if len(sys.argv) > 1 else "all"

def dl_url(url: str, dest: Path):
    if dest.exists() and dest.stat().st_size > 2_000_000_000:
        print("EXISTS:", dest, dest.stat().st_size, flush=True)
        return
    print("DOWNLOADING URL via curl:", url, "->", dest, flush=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    subprocess.run(["curl", "-fL", "--retry", "5", "--retry-delay", "3", "-C", "-", "-o", str(tmp), url], check=True)
    tmp.replace(dest)
    print("OK:", dest, dest.stat().st_size, flush=True)

# Both nodes need ESM-2 650M (.pt)
esm33_pt = WEIGHTS / "esm2_t33_650M_UR50D.pt"
dl_url("https://dl.fbaipublicfiles.com/fair-esm/models/esm2_t33_650M_UR50D.pt", esm33_pt)

if MODE in ("esm", "all"):
    print("SYNC HF molt5-base-smiles2caption...", flush=True)
    snapshot_download(
        repo_id="laituan245/molt5-base-smiles2caption",
        local_dir=str(WEIGHTS / "molt5-base-smiles2caption"),
        allow_patterns=["*.json", "*.model", "*.bin", "*.safetensors"],
    )
    print("OK molt5", flush=True)
    esm36_afp = Path(os.environ.get("EB_LOCAL_ESM3B_DIR", ""))
    if esm36_afp.is_dir():
        print("OK LOCAL ESM2-3B:", esm36_afp, flush=True)
    else:
        snapshot_download(
            repo_id="facebook/esm2_t36_3B_UR50D",
            local_dir=str(WEIGHTS / "esm2_t36_3B_UR50D"),
            allow_patterns=["*.json", "*.txt", "*.bin", "*.safetensors"],
        )

if MODE in ("plm", "all"):
    for repo_id, sub, pats in [
        ("facebook/esm2_t30_150M_UR50D", "esm2_t30_150M_UR50D", ["*.json", "*.txt", "*.bin", "*.safetensors"]),
        ("Rostlab/prot_t5_xl_half_uniref50-enc", "prot_t5_xl_half_uniref50-enc", ["*.json", "*.model", "*.bin", "*.safetensors"]),
    ]:
        print(f"SYNC HF {repo_id}...", flush=True)
        snapshot_download(repo_id=repo_id, local_dir=str(WEIGHTS / sub), allow_patterns=pats)
        print("OK HF", sub, flush=True)
    esmc_dst = WEIGHTS / "esmc.pth"
    if not (esmc_dst.exists() and esmc_dst.stat().st_size > 2_000_000_000):
        print("DOWNLOADING ESM-C 600M...", flush=True)
        p = hf_hub_download(
            repo_id="EvolutionaryScale/esmc-600m-2024-12",
            filename="data/weights/esmc_600m_2024_12_v0.pth",
            local_dir=str(WEIGHTS / "_esmc_tmp"),
        )
        Path(p).replace(esmc_dst)
    print("OK ESM-C:", esmc_dst, esmc_dst.stat().st_size, flush=True)

print(f"ALL_WEIGHTS_READY ({MODE})", flush=True)
