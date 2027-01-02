# EnzymeKineticsBench v1.0

**A Multi-Tier Benchmark with Controlled Evaluation Splits, 3D Structure Atlas, and Multi-Family Evaluation Suite for Enzyme Kinetic Parameter Prediction (`kcat`, `Km`, `kcat/Km`, `Ki`).**

> **Interactive Leaderboard & Dataset Explorer**: Visit the live GitHub Pages site at **https://knitua.github.io/EnzymeKineticsBench/** (or open [`docs/index.html`](docs/index.html) locally in any browser) to explore the live interactive leaderboard, M2 similarity decay curves, M3 zero-shot mutant ranking, data funnel statistics, and curation rules.

---

## Key Highlights

- **Four-Tier Nested Pyramid (`3.096M` multi-source raw records → `557K` clean records)**:
  - *Archive provenance note*: `3,095,909` represents raw source-level records harvested across 20+ databases (including cross-database mirrors and version duplicates, **not** independent experiment counts), standardized into `1,099,213` representative master records before five-step subtraction.
  - **Tier 1 · Broad Pool**: `671,452` records / `473,943` aggregated labels (full coverage archive).
  - **Tier 2 · Standard Pool (Official Main Benchmark)**: `557,268` records / `373,895` aggregated labels — **0 secondary ML duplicates, 0 known pre-aggregated labels** (records whose upstream source does not declare aggregation status are tracked separately), RDKit charge-neutralized stereochemical canonicalization, `>100×` cross-source conflict anchor isolation, and same-paper `kcat/Km` physical identity audit.
  - **Tier 3 · Primary-Curated Pool**: `130,099` records / `101,709` aggregated labels (primary expert-curated sources only, strictly nested `Tier 3 ⊆ Tier 2` for zero-leakage clean-slice reporting).
  - **Tier 4 · Metadata-Complete Curated Candidate (`tier4_gold_cand`)**: `26,330` records / `22,018` aggregated labels (all 7 experimental metadata fields complete: PMID, UniProt, pH, temperature, WT/Mutant, product, single measurement). **Not a fully manual paper-verified gold standard** — Tier 4 also has higher mutant share (`44.65%` vs `29.30%` in Tier 2) and stronger paper concentration, so cross-tier score shifts reflect both metadata completeness and distribution shift.
- **6 + 2 Evaluation Splits (`v1.0` Frozen Split Snapshot; `InChIKey-14` + Exact Sequence Bound)**:
  - **Mandatory (M1–M6)**: `M1` Grouped Random (ID), `M2` Cold Enzyme (`100%` unseen exact enzyme + 5-bin similarity curve `<99/<80/<60/<40/<30%`), `M3` Low-Homology Enzyme Sequence-Cluster OOD (nominal `<40%` MMseqs2 + 163-series / 1,452-pair zero-shot mutant ranking), `M4` Main-Substrate Chemical-Cluster OOD (nominal Tanimoto `<0.5`, under v1.1 per-SMILES strict tightening), `M5` Double-Blind Cold Start (`100%` unseen exact enzyme & unseen main-substrate key), `M6` Temporal Split (`2025–2026` target window, under v1.1 first-publication-date & table-binding revision).
  - **Extended (E1–E2)**: `E1` Cross-Subfamily OOD (`<70%`), `E2` Extreme Double-Blind OOD (`Enzyme <40% & Substrate <0.5`).
  - *Note*: `M4–M6`, `E1–E2`, and `Km / Ki` tasks are constructed in `v1.0` but **not** evaluated in Wave-1 `kcat`; known v1.0 boundary issues (`Ki` substrate/inhibitor role separation, 3 `Km` mixed-unit groups, `M4/E2` per-SMILES Tanimoto tightening, and `M6` exact publication date + table-identity audit) are scheduled for `v1.1` prior to multi-parameter training.
- **Wave-1 3D Structure & Active-Site Pocket Atlas (`34,905 / 35,180 = 99.22%` file coverage)**:
  - `10,550` WT / experimental & AlphaFold DB v6 structures (`7,893` SwissProt v6 + `1,617` EBI AFDB v6 + `1,040` RCSB PDB) — *v1.0 audit note*: `1,068` WT PDB files require gapped sequence alignment re-mapping (`804` recoverable via global alignment; `264` below quality threshold: `97` with `≥80%` coverage but `<90%` sequence identity plus `167` partial fragments, tracked in `v1.1`).
  - `24,355` independent ESMFold predictions (`≤1,000 aa`, 100% exact Cα sequence verified), including **`7,996` missing-structure enzymes**, **`15,807` independently folded mutant conformations**, and `552` WT fallbacks.
  - Unified **FPocket 4.0** candidate pocket coordinates (**`34,852 / 34,905 = 99.85%`** extraction rate) & **8 Å Cα 3D contact graphs** across `34,905` structures.

---

## Wave-1 `kcat` Live Leaderboard Snapshot (Tier 2 Standard Agg · Observed Max `log10(kcat_max)`)

All Wave-1 A/B/C models are trained strictly on the **Tier 2 Standard Training Pool** (`all_substrate_smiles`, `97.6%` coverage, `116,755` labels across `35,180` unique enzymes and `19,909` unique substrate sets) predicting the **observed maximum `kcat` across curated conditions** (`log10(kcat_max)`), evaluated via the unified [`eval/src/eval_suite.py`](eval/src/eval_suite.py).

> **Status (`v1.0` Frozen Single-Seed Snapshot + `v1.0.4` Diagnostics)**: `42 / 42` Wave-1 single-seed runs evaluated across all `14` models (`M1 / M2 / M3`). All 84 per-sample `val`/`test` prediction files are archived and independently reproduce every main metric below. Full metrics are stored in [`results/wave1_kcat_results.json`](results/wave1_kcat_results.json), independent audit rescoring in [`results/wave1_diagnostic_rescore.json`](results/wave1_diagnostic_rescore.json), and `v1.0.4` weighting / unseen-paper diagnostics in [`results/wave1_v104_weighting_and_paper_diag.json`](results/wave1_v104_weighting_and_paper_diag.json).
>
> **Important Methodological Notes (`v1.0.1–v1.0.4` Audit Patches)**:
> - **Single-seed point estimates**: 3,000-resample paired cluster bootstrap 95% CIs between #1 and #2 all span zero (`M1`: `MVKcat-ET − KinForm-H = +0.0006 [-0.0080, +0.0089]`; `M2`: `MVKcat-ET − CatESO = +0.0018 [-0.0254, +0.0279]`; `M3`: `CataPro − KcatNet-3D = +0.0184 [-0.0360, +0.0779]`).
> - **Weighting sensitivity & cross-paper generalization (`v1.0.4` zero-retrain)**:
>   - *Equal-paper weighting* (`1 / n_labels_in_paper`, unique max-PMID subset) shifts #1 on all three splits: `M1` **`KinForm-H` `0.6985`** (vs `MVKcat-ET 0.6976`), `M2` **`UniKP` `0.4872`** (vs `KinForm-H 0.4871`), `M3` **`RACER-R5 (Seq+Graph)` `0.1846`** (vs `CataPro 0.1821`). *40%-sequence-cluster equal weighting* similarly ranks `M1 KinForm-H (0.6978)`, `M2 KinForm-H (0.4789)`, and `M3 RACER-R5 (Seq+Graph) (0.2250)`.
>   - *Cross-paper split (`M2`)*: `8,089 / 11,863` M2 test labels share a PMID with training enzymes (`MVKcat-ET R² = 0.5927`); on strictly **unseen-paper** M2 test labels (`n = 3,223`), all 14 models drop sharply (`OmniESI 0.2268` #1, `CatESO 0.2259`, `MVKcat-ET 0.2208`).
> - **M2 `<40%` reference library sensitivity**: The main table below shows the frozen `v1.0` Tier-1 public reference (`n=970`, `CatPred 0.178`, `CatESO 0.176`). When rescored against the **actual Wave-1 `kcat` training sequences** with high-sensitivity MMseqs2 (`-s 7.5 --alignment-mode 3`, `n=1,153`, `205` no-hit), **`CatESO (3B)` ranks #1 (`R² = 0.1643`)**, followed by `ERBA-E5-3B` (`0.1368`) and `CatPred` (`0.1312`).
> - **M3 `<40%` high-sensitivity rescan**: Excluding `104` high-coverage (`≥80%` bidirectional, `≥40%` identity) counterexamples (`n=8,662`) keeps top-2 rankings unchanged: **`CataPro` `0.1892`** (was `0.1821`) and **`KcatNet-3D` `0.1777`** (was `0.1636`); excluding all `280` local `≥40%` hits (`n=8,486`) gives `CataPro 0.1896` and `KcatNet-3D 0.1833`.
> - **Tier 3 / Tier 4 slices & M3 mutant ranking**: Tier 3/4 scores in `wave1_kcat_results.json` slice Tier-2 `log10(kcat_max)` targets by Tier 3/4 membership (within-tier native Tier 3/4 max scores are additionally reported in `wave1_v104_weighting_and_paper_diag.json`). M3 mutant ranking evaluates **163 linked series / 1,452 WT–Mutant pairs** (from 172 extracted series). `eval/src/eval_suite.py` uses permutation-invariant **tie-aware expected-gain NDCG@3** (`CatESO` #1 at `0.661`, `DLKcat` `0.568 → 0.581`).
> - **Training archive transparency**: All 33 neural runs include `best.pt` and epoch histories (`4` runs achieved best validation RMSE on their final configured epoch; the 9 fixed-fit ExtraTrees runs omit `.joblib` binaries and are reproducible from `eval/src/pooled.py`).

| Model | Family | M1 Random `R²` | M2 Cold Enzyme `R²` | M2 `<40%` Slice `R²` | M3 `<40%` OOD `R²` | M3 Mutant `Mean ρ` | M3 `NDCG@3` |
|---|---|---:|---:|---:|---:|---:|---:|
| **MVKcat-ET** | A · PLM + Tree | **0.7352** | **0.5017** | 0.147 | 0.1467 | 0.018 | 0.581 |
| **KinForm-H** | A · PLM + Tree | 0.7346 | 0.4989 | 0.157 | 0.1481 | 0.066 | 0.571 |
| **UniKP** | A · PLM + Tree | 0.7224 | 0.4989 | 0.131 | 0.1504 | 0.119 | 0.609 |
| **Interkcat** | B · Deep Learning | 0.6949 | 0.4445 | -0.027 | 0.0868 | 0.091 | 0.586 |
| **CatESO (3B)** | B · Deep Learning | 0.6898 | 0.4998 | 0.176 | 0.0652 | **0.246** | **0.661** |
| **KcatNet-3D** | C · 3D Structure | 0.6858 | 0.4840 | 0.093 | 0.1636 | 0.137 | 0.602 |
| **OmniESI** | B · Deep Learning | 0.6767 | 0.4488 | 0.125 | 0.0580 | 0.104 | 0.590 |
| **ERBA (E5 · 3B)** | C · 3D Structure | 0.6702 | 0.4114 | 0.127 | 0.1012 | 0.072 | 0.567 |
| **O²DENet + OmniESI** | B · Deep Learning | 0.6656 | 0.4629 | 0.127 | 0.1276 | 0.047 | 0.574 |
| **RACER-R5 (Full + ADiT-S)** | C · 3D Structure | 0.6305 | 0.4155 | -0.062 | 0.0773 | -0.073 | 0.501 |
| **CatPred** | B · Deep Learning | 0.6141 | 0.4355 | **0.178** | 0.0549 | -0.051 | 0.531 |
| **RACER-R5 (Seq+Graph)** | B · Deep Learning | 0.6083 | 0.4171 | 0.015 | 0.1321 | -0.010 | 0.528 |
| **CataPro** | B · Deep Learning | 0.3445 | 0.3236 | 0.045 | **0.1821** | 0.116 | 0.596 |
| **DLKcat** | B · Deep Learning | 0.2234 | 0.2960 | -0.094 | 0.0684 | 0.051 | 0.568 |

---

## Repository Structure

```text
EnzymeKineticsBench/
├── docs/
│   ├── index.html                        # Interactive Matbench-Discovery-style portal & live leaderboard
│   └── DATA_RULES.md                     # Complete four-tier curation, subtraction & split specification
├── eval/
│   ├── configs/wave1_kcat.json           # Unified model hyperparameters & split definitions
│   ├── scripts/update_portal_leaderboard.py  # One-command portal HTML leaderboard updater
│   └── src/                              # Unified dataset loader, feature extractors, model adapters & eval_suite.py
└── results/
    ├── summary.json                      # Dataset pyramid, subtraction funnel & 8-split audit metadata
    ├── wave1_kcat_results.json           # Frozen v1.0 per-run Tier 2/3/4, M2 5-bin & M3 mutant ranking metrics
    ├── wave1_diagnostic_rescore.json     # v1.0.1–v1.0.4 zero-retrain audit rescoring (M2/M3 rescan, bootstrap CIs, tie-aware NDCG@3, weighting & unseen-paper)
    ├── wave1_v104_weighting_and_paper_diag.json  # v1.0.4 full 14-model paper-weighted, cluster40-weighted, seen/unseen-paper & native Tier 3/4 table
    ├── wave1_portal_payload.json         # Structured payload consumed by docs/index.html
    └── reports/                          # Lightweight CSV summary & quality-control tables
```

### Data & 3D Structure Artifacts (External Hosting)

Large binary datasets (`Tier 1–4` Parquet tables, `M1–M6` / `E1–E2` split CSVs, and the `34,905`-structure `.pdb.gz` + FPocket 4.0 atlas) exceed GitHub's 100 MB file limit and are excluded from Git. They will be distributed separately via Hugging Face Datasets / Zenodo alongside SHA-256 checksums.

### Running the Unified Evaluation Suite

```bash
export EB_ROOT=/path/to/EnzymeKineticsBench_workspace
export EB_DATA_DIR=$EB_ROOT/data/wave1_kcat_m123
export EB_LOCAL_CACHE=$EB_ROOT/cache
export EB_WEIGHTS_DIR=$EB_ROOT/weights

# Train & evaluate neural Wave-1 models (CatPred / OmniESI / O2DENet-OmniESI / CatESO / CataPro / DLKcat / Interkcat)
python eval/src/train.py CatPred m3_seq40

# Train & evaluate tree-based Wave-1 models (UniKP via train.py; MVKcat-ET & KinForm-H via second_trees.py)
python eval/src/second_trees.py MVKcat-ET m3_seq40
python eval/src/second_trees.py KinForm-H m3_seq40

# Refresh docs/index.html after validating Tier 2/3/4 metrics and wave1_diagnostic_rescore.json
python eval/scripts/update_portal_leaderboard.py
```

> **Provenance & Versioning Note**:
> - **Frozen `v1.0` public results** (`results/wave1_kcat_results.json`): 42 single-seed runs across 14 models × 3 splits (`M1/M2/M3`), independently recomputable from archived `val.csv`/`test.csv` predictions.
> - **Diagnostic rescores (`v1.0.1–v1.0.4`)** (`results/wave1_diagnostic_rescore.json`, `results/wave1_v104_weighting_and_paper_diag.json`): zero-retrain sensitivity analyses (M2 actual-train-ref `<40%`, M3 strict `n=8,662`, paired cluster bootstrap 95% CIs, permutation-invariant tie-aware NDCG@3, paper/cluster-40 weighting, M2 seen vs unseen paper generalization, and native within-tier Tier 3/4 scores).
> - **Internal `v1.1` & `v2.1_ready` database upgrades** (archived side-by-side without overwriting frozen `v1.0` baseline runs): same-dimension `Km`, entity-bound 3-role `Ki`, strict pairwise `M4/E1/E2`, Europe PMC `firstPublicationDate` + entity-disambiguated `M6`, 34,641-structure globally aligned 3D atlas + 6 controlled `ERBA`/`KcatNet-3D` ablation runs, and `v2_1_ready` training views (reordered S3/S4 conflict voting, condition/value-binned paper-aware S5 weighting, water/component role repair, `argmax` member-bound labels, 6 independent evidence flags, strict complete-SMILES final input gate with zero M1/M2/M3 train-test input overlap, zero-null 8-split assignment, and >100× returning-peak audit quarantine).

---

## Citation

```bibtex
@misc{enzymekineticsbench2026,
  title  = {EnzymeKinetics Bench v1.0: A Multi-Tier Benchmark with Controlled Evaluation Splits and 3D Structure Atlas for Enzyme Kinetic Parameter Prediction},
  author = {EnzymeKinetics Bench Team},
  year   = {2026},
  url    = {https://github.com/Knitua/EnzymeKineticsBench}
}
```
