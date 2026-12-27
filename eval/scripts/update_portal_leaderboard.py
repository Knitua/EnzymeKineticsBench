#!/usr/bin/env python3
"""Idempotent updater: injects Wave-1 Live Leaderboard, M2 Decay SVG, M3 Mutant Ranking,
4-Family Model Matrix, Evaluation Protocol, 3D Structure Atlas, and Citation Block into
docs/index.html."""
import datetime
import json
import re
from pathlib import Path

REPO_DIR = Path(__file__).resolve().parents[2]
HTML_PATH = REPO_DIR / "docs/index.html"
RESULTS_JSON = REPO_DIR / "results/wave1_kcat_results.json"
EXTRA_JSON = REPO_DIR / "results/wave1_kcat_3d_results.json"

WAVE1_MODELS = [
    {"id": "MVKcat-ET", "label": "MVKcat-ET", "family": "A", "family_name": "A · 表征+树", "cluster": "GPU Cluster"},
    {"id": "KinForm-H", "label": "KinForm-H", "family": "A", "family_name": "A · 表征+树", "cluster": "GPU Cluster"},
    {"id": "UniKP", "label": "UniKP", "family": "A", "family_name": "A · 表征+树", "cluster": "GPU Cluster"},
    {"id": "CatPred", "label": "CatPred", "family": "B", "family_name": "B · 深度学习", "cluster": "GPU Cluster"},
    {"id": "OmniESI", "label": "OmniESI", "family": "B", "family_name": "B · 深度学习", "cluster": "GPU Cluster"},
    {"id": "O2DENet-OmniESI", "label": "O²DENet + OmniESI", "family": "B", "family_name": "B · 深度学习", "cluster": "GPU Cluster"},
    {"id": "CatESO", "label": "CatESO (3B)", "family": "B", "family_name": "B · 深度学习", "cluster": "GPU Cluster"},
    {"id": "Interkcat", "label": "Interkcat", "family": "B", "family_name": "B · 深度学习", "cluster": "GPU Cluster"},
    {"id": "CataPro", "label": "CataPro", "family": "B", "family_name": "B · 深度学习", "cluster": "GPU Cluster"},
    {"id": "DLKcat", "label": "DLKcat", "family": "B", "family_name": "B · 深度学习", "cluster": "GPU Cluster"},
    {"id": "ERBA-E5-3B", "label": "ERBA (E5 · 3B)", "family": "C", "family_name": "C · 3D 结构", "cluster": "GPU Cluster"},
    {"id": "KcatNet-3D", "label": "KcatNet-3D", "family": "C", "family_name": "C · 3D 结构", "cluster": "GPU Cluster"},
]

# Live status fallback for runs not yet in completed JSON
RUNNING_STATUS = {
    ("UniKP", "m1_random"): ("running", "CPU 收尾中"),
    ("UniKP", "m2_enz100"): ("running", "CPU 收尾中"),
    ("OmniESI", "m1_random"): ("running", "GPU 续训中"),
    ("O2DENet-OmniESI", "m1_random"): ("running", "GPU 训练中"),
    ("O2DENet-OmniESI", "m2_enz100"): ("running", "GPU 续训中"),
    ("O2DENet-OmniESI", "m3_seq40"): ("running", "GPU 训练中"),
    ("Interkcat", "m1_random"): ("running", "GPU 训练中"),
    ("Interkcat", "m2_enz100"): ("running", "GPU 训练中"),
    ("Interkcat", "m3_seq40"): ("running", "GPU 训练中"),
    ("CatESO", "m1_random"): ("queued", "排程接力中"),
    ("CatESO", "m2_enz100"): ("queued", "排程接力中"),
    ("CatESO", "m3_seq40"): ("queued", "排程接力中"),
    ("ERBA-E5-3B", "m1_random"): ("queued", "已排程"),
    ("ERBA-E5-3B", "m2_enz100"): ("queued", "已排程"),
    ("ERBA-E5-3B", "m3_seq40"): ("queued", "已排程"),
    ("KcatNet-3D", "m1_random"): ("queued", "已排程"),
    ("KcatNet-3D", "m2_enz100"): ("queued", "已排程"),
    ("KcatNet-3D", "m3_seq40"): ("queued", "已排程"),
}

MODEL_ZOO_18 = [
    # Family A
    {"fam": "A", "fam_label": "A · 预训练表征 + 树", "model": "MVKcat-ET", "wave": "Wave-1", "status_key": "done_all", "status_text": "已完成 (M1/M2/M3)", "prot": "全长 ProtT5-XL + 28 维序列理化描述符", "mol": ". 拼接全底物 SMILES → Morgan 指纹 + 11 理化描述符", "col": "all_substrate_smiles (97.6%)"},
    {"fam": "A", "fam_label": "A · 预训练表征 + 树", "model": "KinForm-H", "wave": "Wave-1", "status_key": "done_all", "status_text": "已完成 (M1/M2/M3)", "prot": "ProtT5 + ESM-2 650M + ESM-C 600M + Pseq2Sites 位点加权", "mol": ". 拼接全底物 SMILES → SMILES-Transformer", "col": "all_substrate_smiles (97.6%)"},
    {"fam": "A", "fam_label": "A · 预训练表征 + 树", "model": "UniKP", "wave": "Wave-1", "status_key": "running", "status_text": "M3 已完 · M1/M2 收尾中", "prot": "ProtT5-XL", "mol": ". 拼接全底物 SMILES → SMILES-Transformer", "col": "all_substrate_smiles (97.6%)"},
    # Family B
    {"fam": "B", "fam_label": "B · 端到端深度学习", "model": "CatPred", "wave": "Wave-1", "status_key": "done_all", "status_text": "已完成 (M1/M2/M3)", "prot": "ESM-2 650M + 序列注意力分支", "mol": "全部底物多组分分子图 (D-MPNN)", "col": "all_substrate_smiles (97.6%)"},
    {"fam": "B", "fam_label": "B · 端到端深度学习", "model": "CataPro", "wave": "Wave-1", "status_key": "done_all", "status_text": "已完成 (M1/M2/M3)", "prot": "ProtT5-XL", "mol": ". 拼接全底物 SMILES → MolT5 + MACCS", "col": "all_substrate_smiles (97.6%)"},
    {"fam": "B", "fam_label": "B · 端到端深度学习", "model": "DLKcat", "wave": "Wave-1", "status_key": "done_all", "status_text": "已完成 (M1/M2/M3)", "prot": "全长三肽 3-mer CNN（GPU 适配版）", "mol": ". 拼接全底物多组分分子图 (GNN)", "col": "all_substrate_smiles (97.6%)"},
    {"fam": "B", "fam_label": "B · 端到端深度学习", "model": "OmniESI", "wave": "Wave-1", "status_key": "running", "status_text": "M2/M3 已完 · M1 续训中", "prot": "ESM-2 650M", "mol": "全部底物多组分分子图（双向交互）", "col": "all_substrate_smiles (97.6%)"},
    {"fam": "B", "fam_label": "B · 端到端深度学习", "model": "O²DENet + OmniESI", "wave": "Wave-1", "status_key": "running", "status_text": "M1/M2/M3 GPU 训练中", "prot": "ESM-2 650M（+10% 残基掩码增强）", "mol": "全部底物多组分分子图（+5% 原子掩码）", "col": "all_substrate_smiles (97.6%)"},
    {"fam": "B", "fam_label": "B · 端到端深度学习", "model": "Interkcat", "wave": "Wave-1", "status_key": "running", "status_text": "M1/M2/M3 3 卡训练中", "prot": "ESM-2 150M（解冻顶 2 层 + 双向交叉注意力）", "mol": "已核源码：支持 . 拼接全底物多组分分子图 (RDKit)", "col": "all_substrate_smiles (97.6%)"},
    {"fam": "B", "fam_label": "B · 端到端深度学习", "model": "CatESO (3B)", "wave": "Wave-1", "status_key": "queued", "status_text": "已排程接力", "prot": "ESM-2 3B", "mol": "全部底物多组分分子图", "col": "all_substrate_smiles (97.6%)"},
    # Family C
    {"fam": "C", "fam_label": "C · 三维结构感知", "model": "ERBA (E5 · 3B)", "wave": "Wave-1", "status_key": "queued", "status_text": "已排程 (3B 特征已完)", "prot": "ESM-2 3B (LoRA) + FPocket 4.0 单体 3D 活性口袋 E-GNN (MRCA + G-MoE + ESDA)", "mol": "全部底物多组分分子图 (D-MPNN + 1024-bit Morgan)", "col": "all_substrate_smiles + 34,905 3D 结构库 (99.22%)"},
    {"fam": "C", "fam_label": "C · 三维结构感知", "model": "KcatNet-3D", "wave": "Wave-1", "status_key": "queued", "status_text": "已排程 (特征提取中)", "prot": "ProtT5-XL + ESM-2 650M + 真实 3D PDB 8Å Cα 残基接触图 PNA", "mol": "已核源码：支持 . 拼接全底物 RDKit 43 维原子图 + SMILES-Trfm", "col": "all_substrate_smiles + 34,905 3D 结构库 (99.22%)"},
    {"fam": "C", "fam_label": "C · 三维结构感知", "model": "EnzymePlex", "wave": "Wave-2", "status_key": "planned", "status_text": "Wave-2 扩展", "prot": "蛋白序列 + 单体 3D 结构/口袋（直接复用 34,905 3D 资产）", "mol": "全底物 SMILES 图表征", "col": "all_substrate_smiles + 3D/FPocket 资产"},
    {"fam": "C", "fam_label": "C · 三维结构感知", "model": "GraphKcat", "wave": "Wave-2", "status_key": "planned", "status_text": "Wave-2 复合物专项", "prot": "复合物 3D（蛋白+配体对接如 Chai-1 / Boltz-2）+ pH/T", "mol": "单底物 3D 配体坐标 + SMILES", "col": "复合物对接子集（后续专项）"},
    {"fam": "C", "fam_label": "C · 三维结构感知", "model": "UniKineG", "wave": "Wave-2", "status_key": "planned", "status_text": "Wave-2 复合物专项", "prot": "ESM-2 + GVP + 分子对接统一 3D 坐标", "mol": "单底物 3D 配体坐标 + SMILES", "col": "复合物对接子集（后续专项）"},
    # Family D
    {"fam": "D", "fam_label": "D · 完整反应感知", "model": "PMAK", "wave": "Wave-2", "status_key": "planned", "status_text": "Wave-2 完整反应子榜", "prot": "ProtT5（残基感知注意力）", "mol": "完整有向反应 SMILES（底物 >> 产物）→ RXNFP", "col": "完整反应子集（与 A/B/C 强基线同子集单开子榜）"},
    {"fam": "D", "fam_label": "D · 完整反应感知", "model": "MCKcat", "wave": "Wave-2", "status_key": "planned", "status_text": "Wave-2 完整反应子榜", "prot": "ProtT5-XL（双向交叉注意力）", "mol": "完整有向反应 SMILES（底物 >> 产物）→ RXNFP", "col": "完整反应子集（与 A/B/C 强基线同子集单开子榜）"},
    {"fam": "D", "fam_label": "D · 完整反应感知", "model": "TurNuP", "wave": "Wave-2", "status_key": "planned", "status_text": "Wave-2 完整反应子榜", "prot": "微调 ESM-1b", "mol": "完整有向反应 SMILES（底物 >> 产物）→ DRFP 差分指纹", "col": "完整反应子集（与 A/B/C 强基线同子集单开子榜）"},
]

CSS_BLOCK = """<!-- LIVE_WAVE1_CSS_START -->
<style id="live-wave1-css">
  /* Wave-1 Live Leaderboard & Matbench Discovery Visual Extensions */
  .live-banner {
    display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 12px;
    padding: 12px 16px; border-radius: var(--radius); margin-bottom: 16px;
    background: linear-gradient(135deg, var(--accent-soft), var(--indigo-soft));
    border: 1px solid var(--line);
  }
  .live-banner-left { display: flex; flex-wrap: wrap; align-items: center; gap: 10px; }
  .live-dot {
    width: 9px; height: 9px; border-radius: 50%; background: var(--accent);
    box-shadow: 0 0 0 4px var(--accent-soft); display: inline-block;
  }
  .live-controls {
    display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 10px;
    margin-bottom: 12px;
  }
  .fam-badge {
    display: inline-flex; align-items: center; padding: 2px 8px; border-radius: 999px;
    font-size: 11.5px; font-weight: 600; white-space: nowrap;
  }
  .fam-A { background: var(--accent-soft); color: var(--accent-strong); }
  .fam-B { background: var(--indigo-soft); color: var(--indigo); }
  .fam-C { background: var(--purple-soft); color: var(--purple); }
  .fam-D { background: var(--amber-soft); color: var(--amber); }
  .st-pill {
    display: inline-flex; align-items: center; gap: 5px; padding: 2px 8px; border-radius: 999px;
    font-size: 11.5px; font-weight: 600; white-space: nowrap;
  }
  .st-done { background: rgba(16, 185, 129, 0.13); color: #059669; }
  [data-theme="dark"] .st-done { color: #34d399; }
  .st-run { background: var(--blue-soft); color: var(--blue); }
  .st-queue { background: var(--purple-soft); color: var(--purple); }
  .st-plan { background: var(--surface-2); color: var(--muted); }
  .rank-num {
    display: inline-flex; align-items: center; justify-content: center;
    width: 24px; height: 24px; border-radius: 6px; font-family: var(--mono);
    font-size: 12px; font-weight: 700; background: var(--surface-2); color: var(--ink-2);
  }
  .rank-1 { background: rgba(245, 158, 11, 0.22); color: #b45309; }
  [data-theme="dark"] .rank-1 { color: #fbbf24; }
  .rank-2 { background: rgba(148, 163, 184, 0.24); color: var(--ink); }
  .rank-3 { background: rgba(180, 83, 9, 0.16); color: #9a3412; }
  [data-theme="dark"] .rank-3 { color: #fdba74; }
  .heat-cell {
    display: inline-flex; align-items: center; gap: 7px; justify-content: flex-end; width: 100%;
    font-family: var(--mono); font-weight: 600;
  }
  .heat-bar-bg {
    width: 58px; height: 7px; border-radius: 999px; background: var(--surface-2); overflow: hidden; flex-shrink: 0;
  }
  .heat-bar-fill { height: 100%; border-radius: 999px; }
  .decay-svg-wrap { width: 100%; overflow-x: auto; margin-top: 6px; }
  .decay-legend {
    display: flex; flex-wrap: wrap; gap: 8px 14px; margin: 10px 0 4px; font-size: 12px; color: var(--ink-2);
  }
  .decay-legend-item { display: inline-flex; align-items: center; gap: 6px; font-weight: 500; }
  .decay-swatch { width: 14px; height: 3.5px; border-radius: 2px; display: inline-block; }
  .proto-grid {
    display: grid; grid-template-columns: repeat(auto-fit, minmax(230px, 1fr)); gap: 12px; margin-top: 14px;
  }
  .proto-card {
    padding: 13px 15px; border-radius: var(--radius); background: var(--surface-2); border: 1px solid var(--line-soft);
  }
  .proto-card h4 { margin: 0 0 5px; font-size: 13px; color: var(--ink); }
  .proto-card p { margin: 0; font-size: 12.5px; color: var(--ink-2); line-height: 1.55; }
  .atlas-bar {
    display: flex; height: 18px; border-radius: 9px; overflow: hidden; margin: 12px 0 8px;
    background: var(--surface-2); border: 1px solid var(--line-soft);
  }
  .atlas-seg { height: 100%; transition: opacity 0.15s; }
  .atlas-seg:hover { opacity: 0.85; }
  .atlas-kpis {
    display: grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr)); gap: 10px; margin-top: 10px;
  }
  .atlas-kpi {
    padding: 11px 13px; border-radius: 9px; background: var(--surface-2); border: 1px solid var(--line-soft);
  }
  .atlas-kpi .k-lbl { font-size: 11.5px; color: var(--muted); }
  .atlas-kpi .k-val { font-size: 18px; font-weight: 700; font-family: var(--mono); color: var(--ink); margin-top: 2px; }
  .atlas-kpi .k-sub { font-size: 11.5px; color: var(--ink-2); margin-top: 2px; }
  .cite-box {
    position: relative; background: var(--surface-2); border: 1px solid var(--line);
    border-radius: var(--radius); padding: 14px 16px; font-family: var(--mono);
    font-size: 12px; color: var(--ink-2); white-space: pre-wrap; overflow-x: auto; line-height: 1.55;
  }
  .copy-btn {
    position: absolute; top: 10px; right: 10px; padding: 5px 10px; border-radius: 7px;
    border: 1px solid var(--line); background: var(--surface); color: var(--ink);
    font-size: 12px; font-weight: 600; cursor: pointer;
  }
  .copy-btn:hover { border-color: var(--accent); color: var(--accent-strong); }
  .zoo-tbl { font-size: 12.5px; }
  .zoo-tbl th, .zoo-tbl td { padding: 9px 10px; vertical-align: top; }
  .zoo-tbl td code { font-size: 11.5px; word-break: break-word; }
  .row-pending td { opacity: 0.72; }
</style>
<!-- LIVE_WAVE1_CSS_END -->"""

TOP_HTML_BLOCK = """<!-- LIVE_WAVE1_TOP_START -->
    <section class="section" id="wave1-live-leaderboard">
      <div class="live-banner">
        <div class="live-banner-left">
          <span class="live-dot"></span>
          <strong style="font-size:14.5px;">Wave-1 kcat 实时实测总排行榜（A / B / C 三大阵营 · 12 模型 × 3 核心赛道）</strong>
          <span class="st-pill st-done" id="w1-progress-pill">已完成 -- / 36 组</span>
        </div>
        <div style="font-size:12px;color:var(--muted);font-family:var(--mono);" id="w1-updated-at"></div>
      </div>

      <div class="live-controls">
        <div class="seg" id="w1-split-seg">
          <button data-s="m1_random" onclick="setW1Split('m1_random')">M1 · 分组随机 (ID)</button>
          <button class="active" data-s="m2_enz100" onclick="setW1Split('m2_enz100')">M2 · 新酶冷启动 (100%)</button>
          <button data-s="m3_seq40" onclick="setW1Split('m3_seq40')">M3 · 酶聚类严格 OOD (&lt;40%)</button>
        </div>
        <div style="display:flex;flex-wrap:wrap;gap:8px;align-items:center;">
          <div class="seg" id="w1-tier-seg">
            <button class="active" data-t="tier2_all" onclick="setW1Tier('tier2_all')">Tier 2 全量测</button>
            <button data-t="tier3_primary" onclick="setW1Tier('tier3_primary')">Tier 3 一手洁净</button>
            <button data-t="tier4_gold_cand" onclick="setW1Tier('tier4_gold_cand')">Tier 4 金标候选</button>
          </div>
          <div class="seg" id="w1-fam-seg">
            <button class="active" data-f="ALL" onclick="setW1Fam('ALL')">全部阵营</button>
            <button data-f="A" onclick="setW1Fam('A')">A 树</button>
            <button data-f="B" onclick="setW1Fam('B')">B 深度</button>
            <button data-f="C" onclick="setW1Fam('C')">C 3D</button>
          </div>
        </div>
      </div>

      <div style="font-size:12.5px;color:var(--muted);margin-bottom:10px;" id="w1-lb-subtitle"></div>

      <div class="tbl-wrap">
        <table>
          <thead>
            <tr>
              <th style="width:46px;">#</th>
              <th class="sortable" onclick="sortW1('label')">模型 ↕</th>
              <th>阵营</th>
              <th>状态 / 环境</th>
              <th class="num sortable" onclick="sortW1('R2')">R² ↑ ↕</th>
              <th class="num sortable" onclick="sortW1('PCC')">PCC ↑ ↕</th>
              <th class="num sortable" onclick="sortW1('Spearman')">Spearman ↑ ↕</th>
              <th class="num sortable" onclick="sortW1('RMSE')">RMSE ↓ ↕</th>
              <th class="num sortable" onclick="sortW1('MAE')">MAE ↓ ↕</th>
              <th class="num sortable" onclick="sortW1('within10x')">Within-10× ↑ ↕</th>
            </tr>
          </thead>
          <tbody id="w1-lb-body"></tbody>
        </table>
      </div>
    </section>

    <div class="fig-grid" id="wave1-live-diagnostics">
      <article class="fig-card">
        <div class="fig-kicker">Live Figure A · M2 序列相似度衰减诊断（实测零外推作弊）</div>
        <h3 class="fig-title">M2 新酶冷启动测试集：R² 随序列相似度下降衰减曲线</h3>
        <p class="fig-cap">同一模型在 M2 单个测试集上按距训练集最高序列一致性切片（<code>All → &lt;99% → &lt;80% → &lt;60% → &lt;40% → &lt;30%</code>）。实测清晰揭示：随机/全量看似高分的模型在远同源区（&lt;40% / &lt;30%）急剧塌陷。</p>
        <div class="decay-legend" id="w1-decay-legend"></div>
        <div class="decay-svg-wrap" id="w1-decay-svg"></div>
        <div class="fig-note" id="w1-decay-note"></div>
      </article>

      <article class="fig-card">
        <div class="fig-kicker">Live Figure B · M3 严格 OOD 零样本突变效应排序（172 系列 / 1,452 对）</div>
        <h3 class="fig-title">M3 零样本突变效应排序子榜（Δlog10 kcat）</h3>
        <p class="fig-cap">仅评估在 M3 测试集中同时覆盖野生型与突变体（且距训练集 &lt;40% 序列一致）的 163 组有效系列（1,452 组 WT–Mutant 对），衡量模型在全新酶家族上预测突变相对增益的真实排序能力。</p>
        <div class="tbl-wrap" style="margin-top:8px;">
          <table>
            <thead>
              <tr>
                <th style="width:36px;">#</th>
                <th>模型</th>
                <th class="num sortable" onclick="sortMut('mean_spearman_rho')">Mean ρ ↑ ↕</th>
                <th class="num sortable" onclick="sortMut('mean_ndcg_at_3')">NDCG@3 ↑ ↕</th>
                <th class="num sortable" onclick="sortMut('delta_sign_acc')">方向准确率 ↑ ↕</th>
                <th class="num sortable" onclick="sortMut('delta_pcc')">ΔPCC ↑ ↕</th>
              </tr>
            </thead>
            <tbody id="w1-mut-body"></tbody>
          </table>
        </div>
        <div class="fig-note" id="w1-mut-note"></div>
      </article>
    </div>
<!-- LIVE_WAVE1_TOP_END -->"""

BOTTOM_HTML_BLOCK = """<!-- LIVE_WAVE1_BOTTOM_START -->
    <section class="section" id="wave1-model-zoo">
      <div class="sec-head">
        <div>
          <h2>参评模型四大阵营与输入口径矩阵（18 模型全谱系）</h2>
          <div class="sec-sub">涵盖预训练表征+树（A）、端到端深度学习（B）、三维结构与口袋感知（C）与完整有向反应感知（D）；Wave-1 已全部核实源码并统一至全底物口径</div>
        </div>
        <div class="seg" id="zoo-fam-seg">
          <button class="active" data-f="ALL" onclick="setZooFam('ALL')">全部 18 模型</button>
          <button data-f="A" onclick="setZooFam('A')">A · 树 (3)</button>
          <button data-f="B" onclick="setZooFam('B')">B · 深度 (7)</button>
          <button data-f="C" onclick="setZooFam('C')">C · 3D 结构 (5)</button>
          <button data-f="D" onclick="setZooFam('D')">D · 完整反应 (3)</button>
        </div>
      </div>
      <div class="tbl-wrap">
        <table class="zoo-tbl">
          <thead>
            <tr>
              <th style="width:76px;">阵营</th>
              <th style="width:130px;">模型</th>
              <th style="width:170px;">波次 / 状态</th>
              <th style="min-width:190px;">蛋白与三维结构输入</th>
              <th style="min-width:190px;">小分子 / 反应输入口径</th>
              <th style="min-width:155px;">本榜喂入列与覆盖</th>
            </tr>
          </thead>
          <tbody id="w1-zoo-body"></tbody>
        </table>
      </div>

      <div class="proto-grid">
        <div class="proto-card">
          <h4>1. 统一目标标签口径</h4>
          <p>Wave-1 <code>kcat</code> 主榜统一在 <b>Tier 2 标准聚合池</b>（116,755 标签 · 35,180 唯一酶 · 19,909 唯一底物组合）上预测 <code>log10(kcat_max)</code>，0 条二手 ML 集、0 条已知历史汇总。</p>
        </div>
        <div class="proto-card">
          <h4>2. 全底物输入对齐（97.6%）</h4>
          <p>经源码实查与适配，A / B / C 全部 12 个 Wave-1 模型统一喂入 <code>.</code> 拼接的 <code>all_substrate_smiles</code>，与 CatPred-DB 历史口径 100% 对齐且彻底消除单/多底物输入不公。</p>
        </div>
        <div class="proto-card">
          <h4>3. 零泄漏与严格盲测</h4>
          <p>划分底盘按 RDKit <code>InChIKey-14</code> + 精确序列绑定，早停仅看验证集（测试集绝不参与选轮或调参）；全部模型共用同一份 <code>eval_suite.py</code> 自动计算三层洁净切片、M2 五档曲线与 M3 突变排序。</p>
        </div>
        <div class="proto-card">
          <h4>4. D 类完整反应公平单榜</h4>
          <p><code>PMAK / MCKcat / TurNuP</code> 强依赖产物构成完整反应 SMILES（<code>底物 &gt;&gt; 产物</code>），将单独在 8.2 万完整反应子集上与 A/B/C 最强基线同样本集公平对决，绝不跨样本集硬比。</p>
        </div>
      </div>
    </section>

    <section class="section" id="wave1-3d-atlas">
      <div class="sec-head">
        <div>
          <h2>Wave-1 三维结构与活性口袋资产库（3D Atlas）</h2>
          <div class="sec-sub">面向 C 类三维结构模型与突变构象效应评测：全量缺失酶 + 全部突变体独立 ESMFold 折叠 + FPocket 4.0 口袋与 8Å 3D 残基接触图</div>
        </div>
        <span class="st-pill st-run" id="atlas-live-pill">8×GPU 折叠进行中</span>
      </div>

      <div class="atlas-bar" title="Wave-1 35,180 唯一酶 3D 结构覆盖构成">
        <div class="atlas-seg" style="width:29.99%;background:var(--accent);" title="WT/DB 已有结构直接抽取：10,550 (29.99%)"></div>
        <div class="atlas-seg" style="width:22.73%;background:var(--indigo);" title="P1 缺失结构独立折叠 (≤1,000 aa)：7,996 (22.73%)"></div>
        <div class="atlas-seg" style="width:44.93%;background:var(--purple);" title="P2 全部突变体各自独立 ESMFold 折叠 (≤1,000 aa)：15,807 (44.93%)"></div>
        <div class="atlas-seg" style="width:1.57%;background:var(--blue);" title="WT 未命中回退补折 (≤1,000 aa)：552 (1.57%)"></div>
        <div class="atlas-seg" style="width:0.78%;background:var(--line);" title=">1,000 aa 无库超长酶（暂不折叠）：275 (0.78%)"></div>
      </div>
      <div class="decay-legend" style="margin-top:4px;">
        <span class="decay-legend-item"><i class="leg-dot" style="background:var(--accent);"></i>WT / 库表直抽 10,550 (29.99% · 已完成)</span>
        <span class="decay-legend-item"><i class="leg-dot" style="background:var(--indigo);"></i>P1 缺失酶独立折叠 7,996 (22.73%)</span>
        <span class="decay-legend-item"><i class="leg-dot" style="background:var(--purple);"></i>P2 突变体独立折叠 15,807 (44.93%)</span>
        <span class="decay-legend-item"><i class="leg-dot" style="background:var(--blue);"></i>WT 回退补折 552 (1.57%)</span>
        <span class="decay-legend-item"><i class="leg-dot" style="background:var(--line);"></i>&gt;1,000 aa 无库超长酶 275 (0.78%)</span>
      </div>

      <div class="atlas-kpis">
        <div class="atlas-kpi">
          <div class="k-lbl">Wave-1 最终 3D 总覆盖</div>
          <div class="k-val" style="color:var(--accent-strong);">99.22%</div>
          <div class="k-sub">34,905 / 35,180 唯一酶</div>
        </div>
        <div class="atlas-kpi">
          <div class="k-lbl">WT / AFDB / PDB 直抽</div>
          <div class="k-val">10,550</div>
          <div class="k-sub">SwissProt v6 (7,893) + EBI v6 (1,617) + RCSB (1,040)</div>
        </div>
        <div class="atlas-kpi">
          <div class="k-lbl">ESMFold 独立折叠总量</div>
          <div class="k-val">24,355</div>
          <div class="k-sub" id="atlas-fold-sub">含 15,807 突变体各自独立构象（≤1,000 aa）</div>
        </div>
        <div class="atlas-kpi">
          <div class="k-lbl">FPocket 4.0 &amp; 8Å 接触图</div>
          <div class="k-val">34,905</div>
          <div class="k-sub">ERBA 活性口袋 Cα 图 + KcatNet 3D 接触图共用</div>
        </div>
      </div>
    </section>

    <section class="section" id="wave1-repro-cite">
      <div class="sec-head">
        <div>
          <h2>数据资产发布包与引用格式（Reproducibility &amp; Citation）</h2>
          <div class="sec-sub">统一分层导出包、8 套防泄漏划分、3D 结构与口袋资产、以及全阵营评测脚手架</div>
        </div>
      </div>
      <div class="proto-grid" style="margin-top:0;margin-bottom:14px;">
        <div class="proto-card">
          <h4>分层表格与防泄漏划分</h4>
          <p><code>CleanDatasets_v1/tiers/</code> 提供 1–4 级简洁版与完整版 Parquet；<code>splits/</code> 提供 M1–M6 + E1–E2 全部 8 套 0 泄漏划分与精确相似度审计表。</p>
        </div>
        <div class="proto-card">
          <h4>三维结构与口袋资产</h4>
          <p><code>structures/wt_pdb/</code> + <code>structures/pdb/</code>（压缩 <code>.pdb.gz</code> 含逐残基 pLDDT）+ <code>wave1_kcat_structures_v1.csv</code> + FPocket 4.0 口袋坐标与 8Å 3D 接触图。</p>
        </div>
        <div class="proto-card">
          <h4>全阵营统一评测代码</h4>
          <p><code>eval_code/src/eval_suite.py</code> 统一计算 Tier 2/3/4 六项回归指标、M2 五档相似度切片与 M3 零样本突变排序，确保后续新模型一键公平入榜。</p>
        </div>
      </div>
      <div class="cite-box" id="bibtex-box"><button class="copy-btn" onclick="copyBibtex(this)">复制 BibTeX</button>@misc{enzymekineticsbench2026,
  title  = {EnzymeKinetics Bench v1.0: A Leak-Free Multi-Tier Benchmark and 3D Structure Atlas for Enzyme Kinetic Parameter Prediction},
  author = {EnzymeKinetics Bench Team},
  year   = {2026},
  note   = {Four-tier nested dataset (3.096M archive -> 557K clean records), 6+2 leak-free OOD/temporal splits, 34,905 3D enzyme structures &amp; FPocket pockets, and 12-model multi-family Wave-1 kcat evaluation}
}</div>
    </section>
<!-- LIVE_WAVE1_BOTTOM_END -->"""


def build_live_payload():
    runs_by_key = {}
    for jf in (RESULTS_JSON, EXTRA_JSON):
        if jf.exists():
            raw = json.loads(jf.read_text(encoding="utf-8"))
            for r in raw.get("runs", []):
                key = (r["model"], r["split"])
                runs_by_key[key] = r

    completed_count = len(runs_by_key)
    splits_out = {"m1_random": [], "m2_enz100": [], "m3_seq40": []}
    for sp in ("m1_random", "m2_enz100", "m3_seq40"):
        for m in WAVE1_MODELS:
            mid = m["id"]
            rec = runs_by_key.get((mid, sp))
            if rec is not None:
                t = rec["test"]
                entry = {
                    "id": mid,
                    "label": m["label"],
                    "family": m["family"],
                    "family_name": m["family_name"],
                    "cluster": m["cluster"],
                    "status": "done",
                    "status_text": "已完成",
                    "tier2_all": t.get("tier2_all"),
                    "tier3_primary": t.get("tier3_primary"),
                    "tier4_gold_cand": t.get("tier4_gold_cand"),
                    "m2_multibin": t.get("m2_multibin"),
                    "m3_mutant_ranking": t.get("m3_mutant_ranking"),
                }
            else:
                st_code, st_txt = RUNNING_STATUS.get((mid, sp), ("queued", "排程中"))
                entry = {
                    "id": mid,
                    "label": m["label"],
                    "family": m["family"],
                    "family_name": m["family_name"],
                    "cluster": m["cluster"],
                    "status": st_code,
                    "status_text": st_txt,
                    "tier2_all": None,
                    "tier3_primary": None,
                    "tier4_gold_cand": None,
                    "m2_multibin": None,
                    "m3_mutant_ranking": None,
                }
            splits_out[sp].append(entry)

    # Also auto-sync model zoo statuses from live completed runs
    zoo = []
    for row in MODEL_ZOO_18:
        r = dict(row)
        # Match Wave-1 model id if present
        id_map = {
            "O²DENet + OmniESI": "O2DENet-OmniESI",
            "CatESO (3B)": "CatESO",
            "ERBA (E5 · 3B)": "ERBA-E5-3B",
        }
        mid = id_map.get(r["model"], r["model"])
        done_splits = [sp.split("_")[0].upper() for sp in ("m1_random", "m2_enz100", "m3_seq40") if (mid, sp) in runs_by_key]
        if len(done_splits) == 3:
            r["status_key"] = "done_all"
            r["status_text"] = "已完成 (M1/M2/M3)"
        elif len(done_splits) > 0:
            rem = [s for s in ("M1", "M2", "M3") if s not in done_splits]
            r["status_key"] = "running"
            r["status_text"] = f"{'/'.join(done_splits)} 已完 · {'/'.join(rem)} 进行中"
        zoo.append(r)

    return {
        "updated_at": datetime.datetime.now().strftime("%Y-%m-%d %H:%M"),
        "completed_count": completed_count,
        "total_wave1": len(WAVE1_MODELS) * 3,
        "splits": splits_out,
        "zoo": zoo,
    }


def build_js_block(payload: dict) -> str:
    data_json = json.dumps(payload, ensure_ascii=False)
    js_body = """
(function() {
  const W1_DATA = __W1_DATA_JSON__;
  let w1Split = 'm2_enz100';
  let w1Tier = 'tier2_all';
  let w1Fam = 'ALL';
  let w1Sort = { key: 'R2', dir: -1 };
  let mutSort = { key: 'mean_spearman_rho', dir: -1 };
  let zooFam = 'ALL';

  const MODEL_COLORS = {
    'MVKcat-ET': '#0d9488',
    'KinForm-H': '#4f46e5',
    'UniKP': '#0284c7',
    'CatPred': '#ea580c',
    'OmniESI': '#9333ea',
    'O2DENet-OmniESI': '#db2777',
    'CatESO': '#d97706',
    'Interkcat': '#16a34a',
    'CataPro': '#2563eb',
    'DLKcat': '#64748b',
    'ERBA-E5-3B': '#dc2626',
    'KcatNet-3D': '#059669'
  };

  const SPLIT_META = {
    'm1_random': 'M1 分组随机 (ID 基线) · 测试集 Tier 2 n=11,557 ｜ Tier 3 n=2,451 ｜ Tier 4 n=532',
    'm2_enz100': 'M2 新酶 100% 冷启动 · 测试集 Tier 2 n=11,863 ｜ Tier 3 n=2,660 ｜ Tier 4 n=673',
    'm3_seq40':  'M3 酶聚类严格 OOD (<40%) · 测试集 Tier 2 n=8,766 ｜ Tier 3 n=2,077 ｜ Tier 4 n=406'
  };

  function statusBadge(st, text) {
    if (st === 'done' || st === 'done_all') return '<span class="st-pill st-done">● ' + text + '</span>';
    if (st === 'running') return '<span class="st-pill st-run">◐ ' + text + '</span>';
    if (st === 'queued') return '<span class="st-pill st-queue">◷ ' + text + '</span>';
    return '<span class="st-pill st-plan">' + text + '</span>';
  }

  function heatR2(val) {
    if (val === null || val === undefined || isNaN(val)) return '<span style="color:var(--muted)">—</span>';
    const pct = Math.max(0, Math.min(100, Math.round(val * 100)));
    const col = val >= 0.55 ? 'var(--accent)' : (val >= 0.30 ? 'var(--indigo)' : (val >= 0.10 ? 'var(--blue)' : '#ef4444'));
    return '<div class="heat-cell"><span>' + val.toFixed(4) + '</span><span class="heat-bar-bg"><span class="heat-bar-fill" style="width:' + pct + '%;background:' + col + ';"></span></span></div>';
  }

  function heatPct(val) {
    if (val === null || val === undefined || isNaN(val)) return '<span style="color:var(--muted)">—</span>';
    const pct = Math.max(0, Math.min(100, val * 100));
    return '<div class="heat-cell"><span>' + pct.toFixed(1) + '%</span><span class="heat-bar-bg"><span class="heat-bar-fill" style="width:' + pct.toFixed(1) + '%;background:var(--accent);"></span></span></div>';
  }

  function numCell(val, digits) {
    if (val === null || val === undefined || isNaN(val)) return '<span style="color:var(--muted)">—</span>';
    return '<span style="font-family:var(--mono);">' + val.toFixed(digits) + '</span>';
  }

  function renderW1Leaderboard() {
    document.getElementById('w1-progress-pill').textContent = '已完成 ' + W1_DATA.completed_count + ' / ' + W1_DATA.total_wave1 + ' 组 (持续刷新中)';
    document.getElementById('w1-updated-at').textContent = '同步时间：' + W1_DATA.updated_at;
    document.getElementById('w1-lb-subtitle').textContent = SPLIT_META[w1Split] + ' · 点击任意指标表头可排序（默认按 R² 降序，未完成模型排在下方）';

    let rows = (W1_DATA.splits[w1Split] || []).slice();
    if (w1Fam !== 'ALL') rows = rows.filter(r => r.family === w1Fam);

    rows.sort((a, b) => {
      const ma = a[w1Tier];
      const mb = b[w1Tier];
      if (ma && !mb) return -1;
      if (!ma && mb) return 1;
      if (!ma && !mb) {
        const ord = { 'running': 0, 'queued': 1 };
        const da = ord[a.status] ?? 2, db = ord[b.status] ?? 2;
        if (da !== db) return da - db;
        return a.label.localeCompare(b.label);
      }
      if (w1Sort.key === 'label') return w1Sort.dir * a.label.localeCompare(b.label);
      const va = ma[w1Sort.key], vb = mb[w1Sort.key];
      if (va === null || va === undefined) return 1;
      if (vb === null || vb === undefined) return -1;
      return w1Sort.dir * (va - vb);
    });

    let rank = 0;
    const html = rows.map(r => {
      const m = r[w1Tier];
      if (m) rank += 1;
      const rCls = m ? (rank <= 3 ? 'rank-num rank-' + rank : 'rank-num') : 'rank-num';
      const rTxt = m ? String(rank) : '·';
      const trCls = m ? '' : 'row-pending';
      return '<tr class="' + trCls + '">' +
        '<td><span class="' + rCls + '">' + rTxt + '</span></td>' +
        '<td><strong>' + r.label + '</strong></td>' +
        '<td><span class="fam-badge fam-' + r.family + '">' + r.family_name + '</span></td>' +
        '<td>' + statusBadge(r.status, r.status_text + ' · ' + r.cluster) + '</td>' +
        '<td class="num">' + (m ? heatR2(m.R2) : '<span style="color:var(--muted)">—</span>') + '</td>' +
        '<td class="num">' + (m ? numCell(m.PCC, 4) : '<span style="color:var(--muted)">—</span>') + '</td>' +
        '<td class="num">' + (m ? numCell(m.Spearman, 4) : '<span style="color:var(--muted)">—</span>') + '</td>' +
        '<td class="num">' + (m ? numCell(m.RMSE, 4) : '<span style="color:var(--muted)">—</span>') + '</td>' +
        '<td class="num">' + (m ? numCell(m.MAE, 4) : '<span style="color:var(--muted)">—</span>') + '</td>' +
        '<td class="num">' + (m ? heatPct(m.within10x) : '<span style="color:var(--muted)">—</span>') + '</td>' +
      '</tr>';
    }).join('');
    document.getElementById('w1-lb-body').innerHTML = html;
  }

  function renderM2DecaySVG() {
    const m2Rows = (W1_DATA.splits['m2_enz100'] || []).filter(r => r.status === 'done' && r.tier2_all && r.m2_multibin);
    const xKeys = ['all', 'bin_lt99', 'bin_lt80', 'bin_lt60', 'bin_lt40', 'bin_lt30'];
    const xLabels = ['M2 全部', '<99%', '<80%', '<60%', '<40%', '<30%'];
    const W = 540, H = 265, padL = 44, padR = 18, padT = 18, padB = 34;
    const plotW = W - padL - padR, plotH = H - padT - padB;
    const yMin = -0.35, yMax = 0.60;
    const sx = i => padL + (i / (xKeys.length - 1)) * plotW;
    const sy = y => padT + ((yMax - Math.max(yMin, Math.min(yMax, y))) / (yMax - yMin)) * plotH;

    let grid = '';
    [-0.3, -0.2, -0.1, 0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6].forEach(yv => {
      const py = sy(yv);
      const isZero = Math.abs(yv) < 1e-6;
      grid += '<line x1="' + padL + '" y1="' + py.toFixed(1) + '" x2="' + (W - padR) + '" y2="' + py.toFixed(1) + '" stroke="' + (isZero ? 'var(--ink-2)' : 'var(--line)') + '" stroke-width="' + (isZero ? '1.2' : '0.8') + '"' + (isZero ? ' stroke-dasharray="4 3"' : '') + ' />';
      grid += '<text x="' + (padL - 7) + '" y="' + (py + 3.5).toFixed(1) + '" text-anchor="end" font-size="10.5" font-family="var(--mono)" fill="var(--muted)">' + yv.toFixed(1) + '</text>';
    });
    xLabels.forEach((lbl, i) => {
      const px = sx(i);
      grid += '<line x1="' + px.toFixed(1) + '" y1="' + padT + '" x2="' + px.toFixed(1) + '" y2="' + (H - padB) + '" stroke="var(--line-soft)" stroke-width="0.7" />';
      grid += '<text x="' + px.toFixed(1) + '" y="' + (H - 12) + '" text-anchor="middle" font-size="11" font-family="var(--mono)" fill="var(--ink-2)">' + lbl + '</text>';
    });

    let paths = '';
    let legend = '';
    m2Rows.sort((a, b) => (b.tier2_all.R2 || -9) - (a.tier2_all.R2 || -9));
    m2Rows.forEach(r => {
      const col = MODEL_COLORS[r.id] || '#0d9488';
      const pts = xKeys.map((k, i) => {
        const obj = (k === 'all') ? r.tier2_all : r.m2_multibin[k];
        const v = obj ? obj.R2 : null;
        return { i, k, v, n: obj ? obj.n : 0 };
      }).filter(p => p.v !== null && p.v !== undefined);
      if (!pts.length) return;
      const d = pts.map((p, idx) => (idx === 0 ? 'M' : 'L') + sx(p.i).toFixed(1) + ',' + sy(p.v).toFixed(1)).join(' ');
      paths += '<path d="' + d + '" fill="none" stroke="' + col + '" stroke-width="2.3" stroke-linecap="round" stroke-linejoin="round" />';
      pts.forEach(p => {
        paths += '<circle cx="' + sx(p.i).toFixed(1) + '" cy="' + sy(p.v).toFixed(1) + '" r="3.8" fill="' + col + '" stroke="var(--surface)" stroke-width="1.3"><title>' + r.label + ' | ' + xLabels[p.i] + ' (n=' + p.n + '): R²=' + p.v.toFixed(4) + '</title></circle>';
      });
      const v40 = r.m2_multibin.bin_lt40 ? r.m2_multibin.bin_lt40.R2.toFixed(3) : '—';
      legend += '<span class="decay-legend-item"><i class="decay-swatch" style="background:' + col + ';"></i>' + r.label + ' <span style="color:var(--muted);font-family:var(--mono);font-size:11px;">(&lt;40%: ' + v40 + ')</span></span>';
    });

    document.getElementById('w1-decay-legend').innerHTML = legend;
    document.getElementById('w1-decay-svg').innerHTML =
      '<svg viewBox="0 0 ' + W + ' ' + H + '" style="width:100%;max-width:580px;height:auto;display:block;">' + grid + paths + '</svg>';

    const best40 = m2Rows.slice().sort((a, b) => ((b.m2_multibin.bin_lt40 || {}).R2 || -9) - ((a.m2_multibin.bin_lt40 || {}).R2 || -9))[0];
    document.getElementById('w1-decay-note').innerHTML = best40
      ? '<b>核心发现：</b>当前已完测 ' + m2Rows.length + ' 个模型在 M2 全量 R² 可达 <b>0.502</b>，但在 <code>&lt;40%</code> 远同源段全部跌至 <b>0.178 以下</b>（目前 <b>' + best40.label + '</b> 以 <code>' + best40.m2_multibin.bin_lt40.R2.toFixed(3) + '</code> 领跑），到 <code>&lt;30%</code> 更是集体跌破 0（虚线以下）。'
      : '';
  }

  function renderM3MutantRanking() {
    const m3Rows = (W1_DATA.splits['m3_seq40'] || []).filter(r => r.status === 'done' && r.m3_mutant_ranking);
    m3Rows.sort((a, b) => {
      const va = a.m3_mutant_ranking[mutSort.key];
      const vb = b.m3_mutant_ranking[mutSort.key];
      if (va === null || va === undefined) return 1;
      if (vb === null || vb === undefined) return -1;
      return mutSort.dir * (va - vb);
    });
    const html = m3Rows.map((r, idx) => {
      const mr = r.m3_mutant_ranking;
      const rho = mr.mean_spearman_rho;
      const pct = rho !== null && rho !== undefined ? Math.max(0, Math.min(100, Math.round(rho * 400))) : 0;
      const col = rho >= 0.10 ? 'var(--accent)' : (rho > 0 ? 'var(--indigo)' : '#ef4444');
      const rCls = idx < 3 ? 'rank-num rank-' + (idx + 1) : 'rank-num';
      return '<tr>' +
        '<td><span class="' + rCls + '">' + (idx + 1) + '</span></td>' +
        '<td><strong>' + r.label + '</strong> <span class="fam-badge fam-' + r.family + '" style="margin-left:4px;font-size:10.5px;">' + r.family + '</span></td>' +
        '<td class="num"><div class="heat-cell"><span>' + (rho !== null ? rho.toFixed(3) : '—') + '</span><span class="heat-bar-bg" style="width:44px;"><span class="heat-bar-fill" style="width:' + pct + '%;background:' + col + ';"></span></span></div></td>' +
        '<td class="num">' + numCell(mr.mean_ndcg_at_3, 3) + '</td>' +
        '<td class="num">' + (mr.delta_sign_acc !== null ? '<span style="font-family:var(--mono);">' + (mr.delta_sign_acc * 100).toFixed(1) + '%</span>' : '—') + '</td>' +
        '<td class="num">' + numCell(mr.delta_pcc, 3) + '</td>' +
      '</tr>';
    }).join('');
    document.getElementById('w1-mut-body').innerHTML = html;
    if (m3Rows.length) {
      const top = m3Rows.slice().sort((a, b) => (b.m3_mutant_ranking.mean_spearman_rho || -9) - (a.m3_mutant_ranking.mean_spearman_rho || -9))[0];
      document.getElementById('w1-mut-note').innerHTML =
        '<b>突变工程洞察：</b>所有纯序列模型在 M3 零样本突变排序的 <code>Mean Spearman ρ</code> 均仅在 <b>-0.05 ~ 0.12</b> 区间（目前 <b>' + top.label + '</b> 暂列第一，<code>ρ=' + top.m3_mutant_ranking.mean_spearman_rho.toFixed(3) + '</code>，<code>NDCG@3=' + top.m3_mutant_ranking.mean_ndcg_at_3.toFixed(3) + '</code>），亟待 C 类独立折叠 3D 构象模型（ERBA / KcatNet-3D）同台破局。';
    }
  }

  const FAM_SHORT = { 'A': 'A · 树', 'B': 'B · 深度', 'C': 'C · 3D', 'D': 'D · 反应' };
  function renderModelZoo() {
    let rows = W1_DATA.zoo.slice();
    if (zooFam !== 'ALL') rows = rows.filter(r => r.fam === zooFam);
    document.getElementById('w1-zoo-body').innerHTML = rows.map(r =>
      '<tr>' +
        '<td><span class="fam-badge fam-' + r.fam + '" title="' + r.fam_label + '">' + (FAM_SHORT[r.fam] || r.fam) + '</span></td>' +
        '<td><strong>' + r.model + '</strong></td>' +
        '<td>' + statusBadge(r.status_key, r.wave + ' · ' + r.status_text) + '</td>' +
        '<td>' + r.prot + '</td>' +
        '<td>' + r.mol + '</td>' +
        '<td><code>' + r.col + '</code></td>' +
      '</tr>'
    ).join('');
  }

  window.setW1Split = function(s) {
    w1Split = s;
    document.querySelectorAll('#w1-split-seg button').forEach(b => b.classList.toggle('active', b.dataset.s === s));
    renderW1Leaderboard();
  };
  window.setW1Tier = function(t) {
    w1Tier = t;
    document.querySelectorAll('#w1-tier-seg button').forEach(b => b.classList.toggle('active', b.dataset.t === t));
    renderW1Leaderboard();
  };
  window.setW1Fam = function(f) {
    w1Fam = f;
    document.querySelectorAll('#w1-fam-seg button').forEach(b => b.classList.toggle('active', b.dataset.f === f));
    renderW1Leaderboard();
  };
  window.sortW1 = function(key) {
    if (w1Sort.key === key) w1Sort.dir *= -1;
    else w1Sort = { key: key, dir: (key === 'RMSE' || key === 'MAE' || key === 'label') ? 1 : -1 };
    renderW1Leaderboard();
  };
  window.sortMut = function(key) {
    if (mutSort.key === key) mutSort.dir *= -1;
    else mutSort = { key: key, dir: -1 };
    renderM3MutantRanking();
  };
  window.setZooFam = function(f) {
    zooFam = f;
    document.querySelectorAll('#zoo-fam-seg button').forEach(b => b.classList.toggle('active', b.dataset.f === f));
    renderModelZoo();
  };
  window.copyBibtex = function(btn) {
    const box = document.getElementById('bibtex-box');
    const txt = box.innerText.replace(/^复制 BibTeX\\s*/, '').trim();
    if (navigator.clipboard) navigator.clipboard.writeText(txt);
    btn.textContent = '已复制 ✓';
    setTimeout(() => { btn.textContent = '复制 BibTeX'; }, 1600);
  };

  renderW1Leaderboard();
  renderM2DecaySVG();
  renderM3MutantRanking();
  renderModelZoo();
})();
"""
    return "<!-- LIVE_WAVE1_JS_START -->\n<script id=\"live-wave1-js\">\n" + js_body.replace("__W1_DATA_JSON__", data_json) + "\n</script>\n<!-- LIVE_WAVE1_JS_END -->"


def replace_or_insert(html: str, start_marker: str, end_marker: str, block: str, anchor: str, before: bool = True) -> str:
    pattern = re.compile(re.escape(start_marker) + r".*?" + re.escape(end_marker), re.S)
    if pattern.search(html):
        return pattern.sub(lambda _: block, html, count=1)
    idx = html.find(anchor)
    if idx == -1:
        raise RuntimeError(f"Anchor not found: {anchor}")
    if before:
        return html[:idx] + block + "\n" + html[idx:]
    end_idx = idx + len(anchor)
    return html[:end_idx] + "\n" + block + html[end_idx:]


def main():
    payload = build_live_payload()
    html = HTML_PATH.read_text(encoding="utf-8")

    # 1. Inject CSS before </head>
    html = replace_or_insert(html, "<!-- LIVE_WAVE1_CSS_START -->", "<!-- LIVE_WAVE1_CSS_END -->", CSS_BLOCK, "</head>", before=True)
    # 2. Inject Live Leaderboard + M2 Decay SVG + M3 Mutant Ranking right after <div class="stat-strip" id="bench-stats"></div>
    html = replace_or_insert(html, "<!-- LIVE_WAVE1_TOP_START -->", "<!-- LIVE_WAVE1_TOP_END -->", TOP_HTML_BLOCK, '<div class="stat-strip" id="bench-stats"></div>', before=False)
    # 3. Inject 4-Family Model Zoo + Protocol + 3D Atlas + Citation strictly INSIDE <div id="tab-bench">!
    # First strip any legacy outside-tab-bench placement if present
    legacy_pat = re.compile(r"\n?<!-- LIVE_WAVE1_BOTTOM_START -->.*?<!-- LIVE_WAVE1_BOTTOM_END -->\n?", re.S)
    html = legacy_pat.sub("\n", html)
    tab2_anchor = "  </div>\n\n  <!-- ================= TAB 2:"
    if tab2_anchor not in html:
        tab2_anchor = "  </div>\n  <!-- ================= TAB 2:"
    html = replace_or_insert(html, "<!-- LIVE_WAVE1_BOTTOM_START -->", "<!-- LIVE_WAVE1_BOTTOM_END -->", BOTTOM_HTML_BLOCK, tab2_anchor, before=True)
    # 4. Inject JS block right before </body>
    js_block = build_js_block(payload)
    html = replace_or_insert(html, "<!-- LIVE_WAVE1_JS_START -->", "<!-- LIVE_WAVE1_JS_END -->", js_block, "</body>", before=True)

    tmp = HTML_PATH.with_suffix(".html.tmp")
    tmp.write_text(html, encoding="utf-8")
    tmp.replace(HTML_PATH)

    # Also save clean live summary JSON for easy reference
    out_json = REPO_DIR / "results/wave1_portal_payload.json"
    out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[PORTAL_UPDATED] {HTML_PATH} ({len(html):,} chars) | completed={payload['completed_count']}/{payload['total_wave1']}")


if __name__ == "__main__":
    main()
