#!/usr/bin/env python3
"""Idempotent public portal updater for EnzymeKineticsBench (v1.0.2).

Validates results/wave1_kcat_results.json against the registered 14-model x 3-split
schema (rejecting unregistered models, invalid splits, duplicates, or missing/non-finite
metrics), merges tie-aware NDCG@3 from results/wave1_diagnostic_rescore.json, writes
results/wave1_portal_payload.json, and updates docs/index.html while preserving
window.ebWaveSnapshot and Discovery UI chrome intact.
"""
import datetime
import json
import math
import re
from pathlib import Path

REPO_DIR = Path(__file__).resolve().parents[2]
HTML_PATH = REPO_DIR / "docs/index.html"
RESULTS_JSON = REPO_DIR / "results/wave1_kcat_results.json"
DIAG_JSON = REPO_DIR / "results/wave1_diagnostic_rescore.json"
PAYLOAD_JSON = REPO_DIR / "results/wave1_portal_payload.json"

VALID_SPLITS = ("m1_random", "m2_enz100", "m3_seq40")
REQUIRED_METRICS = ("R2", "PCC", "Spearman", "RMSE", "MAE", "within10x")

WAVE1_MODELS = [
    {"id": "MVKcat-ET", "label": "MVKcat-ET", "family": "A", "family_name": "A · 表征+树"},
    {"id": "KinForm-H", "label": "KinForm-H", "family": "A", "family_name": "A · 表征+树"},
    {"id": "UniKP", "label": "UniKP", "family": "A", "family_name": "A · 表征+树"},
    {"id": "CatPred", "label": "CatPred", "family": "B", "family_name": "B · 深度学习"},
    {"id": "OmniESI", "label": "OmniESI", "family": "B", "family_name": "B · 深度学习"},
    {"id": "O2DENet-OmniESI", "label": "O²DENet + OmniESI", "family": "B", "family_name": "B · 深度学习"},
    {"id": "CatESO", "label": "CatESO (3B)", "family": "B", "family_name": "B · 深度学习"},
    {"id": "Interkcat", "label": "Interkcat", "family": "B", "family_name": "B · 深度学习"},
    {"id": "CataPro", "label": "CataPro", "family": "B", "family_name": "B · 深度学习"},
    {"id": "DLKcat", "label": "DLKcat", "family": "B", "family_name": "B · 深度学习"},
    {"id": "RACER-R5-SeqGraph", "label": "RACER-R5 (Seq+Graph)", "family": "B", "family_name": "B · 深度学习"},
    {"id": "ERBA-E5-3B", "label": "ERBA (E5 · 3B)", "family": "C", "family_name": "C · 3D 结构"},
    {"id": "KcatNet-3D", "label": "KcatNet-3D", "family": "C", "family_name": "C · 3D 结构"},
    {"id": "RACER-R5-ADiT", "label": "RACER-R5 (Full + ADiT-S)", "family": "C", "family_name": "C · 3D 结构"},
]
REGISTERED_IDS = {m["id"] for m in WAVE1_MODELS}

MODEL_ZOO_20 = [
    {"fam": "A", "fam_label": "A · 预训练表征 + 树", "model": "MVKcat-ET", "wave": "Wave-1", "status_key": "done_all", "status_text": "已评测 (M1/M2/M3)", "prot": "全长 ProtT5-XL + 28 维序列理化描述符", "mol": ". 拼接全底物 SMILES → Morgan 指纹 + 11 理化描述符", "col": "all_substrate_smiles (97.6%)"},
    {"fam": "A", "fam_label": "A · 预训练表征 + 树", "model": "KinForm-H", "wave": "Wave-1", "status_key": "done_all", "status_text": "已评测 (M1/M2/M3)", "prot": "ProtT5 + ESM-2 650M + ESM-C 600M + Pseq2Sites 位点加权", "mol": ". 拼接全底物 SMILES → SMILES-Transformer", "col": "all_substrate_smiles (97.6%)"},
    {"fam": "A", "fam_label": "A · 预训练表征 + 树", "model": "UniKP", "wave": "Wave-1", "status_key": "done_all", "status_text": "已评测 (M1/M2/M3)", "prot": "ProtT5-XL", "mol": ". 拼接全底物 SMILES → SMILES-Transformer", "col": "all_substrate_smiles (97.6%)"},
    {"fam": "B", "fam_label": "B · 端到端深度学习", "model": "CatPred", "wave": "Wave-1", "status_key": "done_all", "status_text": "已评测 (M1/M2/M3)", "prot": "ESM-2 650M + 序列注意力分支", "mol": "全部底物多组分分子图 (D-MPNN)", "col": "all_substrate_smiles (97.6%)"},
    {"fam": "B", "fam_label": "B · 端到端深度学习", "model": "CataPro", "wave": "Wave-1", "status_key": "done_all", "status_text": "已评测 (M1/M2/M3)", "prot": "ProtT5-XL", "mol": ". 拼接全底物 SMILES → MolT5 + MACCS", "col": "all_substrate_smiles (97.6%)"},
    {"fam": "B", "fam_label": "B · 端到端深度学习", "model": "DLKcat", "wave": "Wave-1", "status_key": "done_all", "status_text": "已评测 (M1/M2/M3)", "prot": "全长三肽 3-mer CNN（GPU 适配版）", "mol": ". 拼接全底物多组分分子图 (GNN)", "col": "all_substrate_smiles (97.6%)"},
    {"fam": "B", "fam_label": "B · 端到端深度学习", "model": "OmniESI", "wave": "Wave-1", "status_key": "done_all", "status_text": "已评测 (M1/M2/M3)", "prot": "ESM-2 650M", "mol": "全部底物多组分分子图（双向交互）", "col": "all_substrate_smiles (97.6%)"},
    {"fam": "B", "fam_label": "B · 端到端深度学习", "model": "O²DENet + OmniESI", "wave": "Wave-1", "status_key": "done_all", "status_text": "已评测 (M1/M2/M3)", "prot": "ESM-2 650M（+10% 残基掩码增强）", "mol": "全部底物多组分分子图（+5% 原子掩码）", "col": "all_substrate_smiles (97.6%)"},
    {"fam": "B", "fam_label": "B · 端到端深度学习", "model": "Interkcat", "wave": "Wave-1", "status_key": "done_all", "status_text": "已评测 (M1/M2/M3)", "prot": "ESM-2 150M（解冻顶 2 层 + 双向交叉注意力）", "mol": "已核源码：支持 . 拼接全底物多组分分子图 (RDKit)", "col": "all_substrate_smiles (97.6%)"},
    {"fam": "B", "fam_label": "B · 端到端深度学习", "model": "CatESO (3B)", "wave": "Wave-1", "status_key": "done_all", "status_text": "已评测 (M1/M2/M3)", "prot": "ESM-2 3B", "mol": "全部底物多组分分子图", "col": "all_substrate_smiles (97.6%)"},
    {"fam": "B", "fam_label": "B · 端到端深度学习", "model": "RACER-R5 (Seq+Graph)", "wave": "Wave-1", "status_key": "done_all", "status_text": "已评测 (M1/M2/M3)", "prot": "冻结全长 ESM-2 650M（mean+std + 8 头底物 Query 交叉注意力 + 16 头 TabM）", "mol": ". 拼接全底物 2048-bit Morgan + 128 维 2 层 RDKit 原子图（关闭产物对齐主榜）", "col": "all_substrate_smiles (97.6%)"},
    {"fam": "C", "fam_label": "C · 三维结构感知", "model": "ERBA (E5 · 3B)", "wave": "Wave-1", "status_key": "done_all", "status_text": "已评测 (M1/M2/M3)", "prot": "ESM-2 3B (LoRA) + FPocket 4.0 单体 3D 候选口袋 E-GNN (MRCA + G-MoE + ESDA)", "mol": "全部底物多组分分子图 (D-MPNN + 1024-bit Morgan)", "col": "all_substrate_smiles + 34,905 3D 结构库 (99.22%)"},
    {"fam": "C", "fam_label": "C · 三维结构感知", "model": "KcatNet-3D", "wave": "Wave-1", "status_key": "done_all", "status_text": "已评测 (M1/M2/M3)", "prot": "ProtT5-XL + ESM-2 650M + 3D PDB 8Å Cα 残基接触图 PNA", "mol": "已核源码：支持 . 拼接全底物 RDKit 43 维原子图 + SMILES-Trfm", "col": "all_substrate_smiles + 34,905 3D 结构库 (99.22%)"},
    {"fam": "C", "fam_label": "C · 三维结构感知", "model": "RACER-R5 (Full + ADiT-S)", "wave": "Wave-1", "status_key": "done_all", "status_text": "已评测 (M1/M2/M3)", "prot": "冻结全长 ESM-2 650M + 单体 3D PDB → 冻结 ADiT-S 编码器 + Match 协方差对比 + 16 头 TabM", "mol": "RDKit 3D 配体构象 + ADiT-S 原子 token + 2048-bit Morgan + 128 维原子图", "col": "all_substrate_smiles + 34,905 3D 结构库 (99.22%)"},
    {"fam": "C", "fam_label": "C · 三维结构感知", "model": "EnzymePlex", "wave": "Wave-2", "status_key": "planned", "status_text": "Wave-2 扩展", "prot": "蛋白序列 + 单体 3D 结构/口袋（复用本库 34,905 3D 资产）", "mol": "全底物 SMILES 图表征", "col": "all_substrate_smiles + 3D/FPocket 资产"},
    {"fam": "C", "fam_label": "C · 三维结构感知", "model": "GraphKcat", "wave": "Wave-2", "status_key": "planned", "status_text": "Wave-2 复合物专项", "prot": "复合物 3D（蛋白+配体对接如 Chai-1 / Boltz-2）+ pH/T", "mol": "单底物 3D 配体坐标 + SMILES", "col": "复合物对接子集（后续专项）"},
    {"fam": "C", "fam_label": "C · 三维结构感知", "model": "UniKineG", "wave": "Wave-2", "status_key": "planned", "status_text": "Wave-2 复合物专项", "prot": "ESM-2 + GVP + 分子对接统一 3D 坐标", "mol": "单底物 3D 配体坐标 + SMILES", "col": "复合物对接子集（后续专项）"},
    {"fam": "D", "fam_label": "D · 完整反应感知", "model": "PMAK", "wave": "Wave-2", "status_key": "planned", "status_text": "Wave-2 完整反应子榜", "prot": "ProtT5（残基感知注意力）", "mol": "完整有向反应 SMILES（底物 >> 产物）→ RXNFP", "col": "完整反应子集（与 A/B/C 强基线同子集单开子榜）"},
    {"fam": "D", "fam_label": "D · 完整反应感知", "model": "MCKcat", "wave": "Wave-2", "status_key": "planned", "status_text": "Wave-2 完整反应子榜", "prot": "ProtT5-XL（双向交叉注意力）", "mol": "完整有向反应 SMILES（底物 >> 产物）→ RXNFP", "col": "完整反应子集（与 A/B/C 强基线同子集单开子榜）"},
    {"fam": "D", "fam_label": "D · 完整反应感知", "model": "TurNuP", "wave": "Wave-2", "status_key": "planned", "status_text": "Wave-2 完整反应子榜", "prot": "微调 ESM-1b", "mol": "完整有向反应 SMILES（底物 >> 产物）→ DRFP 差分指纹", "col": "完整反应子集（与 A/B/C 强基线同子集单开子榜）"},
]


def validate_runs(raw_runs: list) -> dict:
    """Strictly validate model IDs, split names, uniqueness, and finite metrics across Tier 2/3/4."""
    runs_by_key = {}
    errors = []
    for idx, r in enumerate(raw_runs):
        mid = r.get("model")
        sp = r.get("split")
        if mid not in REGISTERED_IDS:
            errors.append(f"runs[{idx}]: unregistered model {mid!r}")
            continue
        if sp not in VALID_SPLITS:
            errors.append(f"runs[{idx}]: invalid split {sp!r} for model {mid!r}")
            continue
        key = (mid, sp)
        if key in runs_by_key:
            errors.append(f"runs[{idx}]: duplicate (model, split) entry {key}")
            continue
        test_obj = r.get("test")
        if not isinstance(test_obj, dict):
            errors.append(f"runs[{idx}]: missing test block for {key}")
            continue
        for tier_key in ("tier2_all", "tier3_primary", "tier4_gold_cand"):
            tb = test_obj.get(tier_key)
            if not isinstance(tb, dict):
                errors.append(f"runs[{idx}]: missing test.{tier_key} for {key}")
                continue
            for mk in REQUIRED_METRICS:
                val = tb.get(mk)
                if val is None or not isinstance(val, (int, float)) or not math.isfinite(val):
                    errors.append(f"runs[{idx}]: invalid/non-finite metric {tier_key}.{mk}={val!r} for {key}")
        runs_by_key[key] = r
    if errors:
        raise ValueError("Invalid wave1_kcat_results.json:\n  - " + "\n  - ".join(errors))
    return runs_by_key


def build_live_payload() -> dict:
    raw = json.loads(RESULTS_JSON.read_text(encoding="utf-8"))
    runs_by_key = validate_runs(raw.get("runs", []))

    if not DIAG_JSON.exists():
        raise FileNotFoundError(f"Required diagnostic rescore file missing: {DIAG_JSON}")
    diag = json.loads(DIAG_JSON.read_text(encoding="utf-8"))
    tie_map = (diag.get("m3_mutant_ranking_tie_aware_ndcg3") or {}).get("models")
    if not isinstance(tie_map, dict):
        raise ValueError("Invalid wave1_diagnostic_rescore.json: missing m3_mutant_ranking_tie_aware_ndcg3.models")
    m3_models_present = [mid for (mid, sp) in runs_by_key if sp == "m3_seq40"]
    missing_tie = [mid for mid in m3_models_present if mid not in tie_map or not isinstance(tie_map[mid].get("tie_aware_ndcg3"), (int, float)) or not math.isfinite(tie_map[mid]["tie_aware_ndcg3"])]
    if missing_tie:
        raise ValueError(f"Invalid wave1_diagnostic_rescore.json: missing finite tie_aware_ndcg3 for M3 models {missing_tie}")

    splits_out = {sp: [] for sp in VALID_SPLITS}
    for sp in VALID_SPLITS:
        for m in WAVE1_MODELS:
            mid = m["id"]
            rec = runs_by_key.get((mid, sp))
            if rec is not None:
                t = rec["test"]
                mr = dict(t["m3_mutant_ranking"]) if isinstance(t.get("m3_mutant_ranking"), dict) else None
                if mr is not None and mid in tie_map:
                    mr["mean_ndcg_at_3_v10"] = mr.get("mean_ndcg_at_3")
                    mr["mean_ndcg_at_3_tie_aware"] = tie_map[mid]["tie_aware_ndcg3"]
                    mr["n_tied_series"] = tie_map[mid]["n_tied_series"]
                entry = {
                    "id": mid,
                    "label": m["label"],
                    "family": m["family"],
                    "family_name": m["family_name"],
                    "status": "done",
                    "status_text": "已评测",
                    "tier2_all": t.get("tier2_all"),
                    "tier3_primary": t.get("tier3_primary"),
                    "tier4_gold_cand": t.get("tier4_gold_cand"),
                    "m2_multibin": t.get("m2_multibin"),
                    "m3_mutant_ranking": mr,
                }
            else:
                entry = {
                    "id": mid,
                    "label": m["label"],
                    "family": m["family"],
                    "family_name": m["family_name"],
                    "status": "queued",
                    "status_text": "待评测",
                    "tier2_all": None,
                    "tier3_primary": None,
                    "tier4_gold_cand": None,
                    "m2_multibin": None,
                    "m3_mutant_ranking": None,
                }
            splits_out[sp].append(entry)

    id_map = {
        "O²DENet + OmniESI": "O2DENet-OmniESI",
        "CatESO (3B)": "CatESO",
        "ERBA (E5 · 3B)": "ERBA-E5-3B",
        "RACER-R5 (Seq+Graph)": "RACER-R5-SeqGraph",
        "RACER-R5 (Full + ADiT-S)": "RACER-R5-ADiT",
    }
    zoo = []
    for row in MODEL_ZOO_20:
        r = dict(row)
        mid = id_map.get(r["model"], r["model"])
        done_splits = [sp.split("_")[0].upper() for sp in VALID_SPLITS if (mid, sp) in runs_by_key]
        if len(done_splits) == 3:
            r["status_key"] = "done_all"
            r["status_text"] = "已评测 (M1/M2/M3)"
        elif done_splits:
            rem = [s for s in ("M1", "M2", "M3") if s not in done_splits]
            r["status_key"] = "running"
            r["status_text"] = f"{'/'.join(done_splits)} 已完 · {'/'.join(rem)} 进行中"
        zoo.append(r)

    return {
        "version": "v1.0.4",
        "updated_at": raw.get("updated_at") or datetime.datetime.now().strftime("%Y-%m-%d %H:%M"),
        "completed_count": len(runs_by_key),
        "total_wave1": len(WAVE1_MODELS) * len(VALID_SPLITS),
        "splits": splits_out,
        "zoo": zoo,
    }


def main():
    payload = build_live_payload()
    PAYLOAD_JSON.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    html = HTML_PATH.read_text(encoding="utf-8")
    pat = re.compile(r"(const W1_DATA = window\.ebWaveSnapshot = )\{.*?\}(;)", re.S)
    if not pat.search(html):
        raise RuntimeError("Could not locate `const W1_DATA = window.ebWaveSnapshot = {...};` in docs/index.html")
    data_json = json.dumps(payload, ensure_ascii=False)
    html = pat.sub(lambda m: m.group(1) + data_json + m.group(2), html, count=1)

    tmp = HTML_PATH.with_suffix(".html.tmp")
    tmp.write_text(html, encoding="utf-8")
    tmp.replace(HTML_PATH)
    print(f"[PORTAL_UPDATED] {HTML_PATH} ({len(html):,} chars) | completed={payload['completed_count']}/{payload['total_wave1']}")


if __name__ == "__main__":
    main()
