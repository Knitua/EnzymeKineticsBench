# EnzymeKineticsBench v1.0

**A Leak-Free Multi-Tier Benchmark, 3D Structure Atlas, and Multi-Family Evaluation Suite for Enzyme Kinetic Parameter Prediction (`kcat`, `Km`, `kcat/Km`, `Ki`).**

> **Interactive Leaderboard & Dataset Explorer**: Visit the live GitHub Pages site at **https://knitua.github.io/EnzymeKineticsBench/** (or open [`docs/index.html`](docs/index.html) locally in any browser) to explore the live interactive leaderboard, M2 similarity decay curves, M3 zero-shot mutant ranking, data funnel statistics, and curation rules.

---

## Key Highlights

- **Four-Tier Nested Pyramid (`3.096M` archive → `557K` clean records)**:
  - **Tier 1 · Broad Pool**: `671,452` records / `473,943` aggregated labels (full coverage archive).
  - **Tier 2 · Standard Pool (Official Main Benchmark)**: `557,268` records / `373,895` aggregated labels — **0 secondary ML duplicates, 0 known pre-aggregated labels**, RDKit charge-neutralized stereochemical canonicalization, `>100×` cross-source unit-error anchor isolation, and same-paper `kcat/Km` physical identity audit.
  - **Tier 3 · Primary-Curated Pool**: `130,099` records / `101,709` aggregated labels (primary expert-curated sources only, strictly nested `Tier 3 ⊆ Tier 2` for zero-leakage clean-slice reporting).
  - **Tier 4 · Gold-Candidate Pool**: `26,330` records / `22,018` aggregated labels (all 7 experimental metadata fields complete: PMID, UniProt, pH, temperature, WT/Mutant, product, single measurement).
- **6 + 2 Leak-Free Evaluation Splits (`InChIKey-14` + Exact Sequence Bound)**:
  - **Mandatory (M1–M6)**: `M1` Grouped Random (ID), `M2` Cold Enzyme (`100%` unseen enzyme + 5-bin similarity curve `<99/<80/<60/<40/<30%`), `M3` Strict Enzyme Sequence-Cluster OOD (`<40%` MMseqs2 + 172-series zero-shot mutant ranking), `M4` Main-Substrate Chemical-Cluster OOD (Tanimoto `<0.5`), `M5` Double-Blind Cold Start (`100%` unseen enzyme & unseen main substrate), `M6` Temporal Extrapolation (`2025–2026` blind future test with Europe PMC JATS XML table verification).
  - **Extended (E1–E2)**: `E1` Cross-Subfamily OOD (`<70%`), `E2` Extreme Double-Blind OOD (`Enzyme <40% & Substrate <0.5`).
- **Wave-1 3D Structure & Active-Site Pocket Atlas (`34,905 / 35,180 = 99.22%` coverage)**:
  - `10,550` WT / experimental & AlphaFold DB v6 structures (`7,893` SwissProt v6 + `1,617` EBI AFDB v6 + `1,040` RCSB PDB).
  - `24,355` independent ESMFold predictions (`≤1,000 aa`), including **`7,996` missing-structure enzymes**, **`15,807` independently folded mutant conformations**, and `552` WT fallbacks.
  - Unified **FPocket 4.0** active-site pocket coordinates (**`34,852 / 34,905 = 99.85%`** pocket extraction success) & **8 Å Cα 3D contact graphs** across all `34,905` structures.

---

## Wave-1 `kcat` Live Leaderboard Snapshot (Tier 2 Standard Agg · `log10(kcat_max)`)

All Wave-1 A/B/C models are trained strictly on the **Tier 2 Standard Training Pool** (`all_substrate_smiles`, `97.6%` coverage, `116,755` labels across `35,180` unique enzymes and `19,909` unique substrate sets) and evaluated via the unified [`eval/src/eval_suite.py`](eval/src/eval_suite.py).

> **Status**: `34 / 42` Wave-1 runs completed (including `ERBA-E5-3B` 3/3, `KcatNet-3D` 3/3, `RACER-R5 (Seq+Graph)` 3/3, and 100% completed 3D Structure & FPocket 4.0 Atlas; final 8 runs including `RACER-R5 (Full + ADiT-S)` currently running). Full metrics (including Tier 3/4 slices, M2 5-bin decay, and M3 mutant ranking) are stored in [`results/wave1_kcat_results.json`](results/wave1_kcat_results.json).

| Model | Family | M1 Random `R²` | M2 Cold Enzyme `R²` | M2 `<40%` Slice `R²` | M3 `<40%` OOD `R²` | M3 Mutant `Mean ρ` | M3 `NDCG@3` |
|---|---|---:|---:|---:|---:|---:|---:|
| **MVKcat-ET** | A · PLM + Tree | **0.7352** | **0.5017** | 0.147 | 0.1467 | 0.018 | 0.581 |
| **KinForm-H** | A · PLM + Tree | 0.7346 | 0.4989 | 0.157 | 0.1481 | 0.066 | 0.571 |
| **UniKP** | A · PLM + Tree | 0.7224 | 0.4989 | 0.131 | 0.1504 | 0.119 | **0.609** |
| **KcatNet-3D** | C · 3D Structure | 0.6858 | 0.4840 | 0.093 | 0.1636 | **0.137** | 0.602 |
| **ERBA (E5 · 3B)** | C · 3D Structure | 0.6654 | 0.4114 | 0.127 | 0.1012 | 0.072 | 0.567 |
| **O²DENet + OmniESI** | B · Deep Learning | *running* | 0.4629 | 0.127 | 0.1276 | 0.047 | 0.574 |
| **OmniESI** | B · Deep Learning | 0.6414 | 0.4488 | 0.125 | 0.0580 | 0.104 | 0.590 |
| **Interkcat** | B · Deep Learning | *running* | 0.4445 | -0.027 | 0.0868 | 0.091 | 0.586 |
| **CatPred** | B · Deep Learning | 0.6141 | 0.4355 | **0.178** | 0.0549 | -0.051 | 0.531 |
| **RACER-R5 (Seq+Graph)** | B · Deep Learning | 0.6083 | 0.4171 | 0.015 | 0.1321 | -0.010 | 0.528 |
| **CataPro** | B · Deep Learning | 0.3445 | 0.3236 | 0.045 | **0.1821** | 0.116 | 0.596 |
| **DLKcat** | B · Deep Learning | 0.2234 | 0.2960 | -0.094 | 0.0684 | 0.051 | 0.568 |
| **CatESO (3B)** | B · Deep Learning | *running* | *running* | — | *running* | — | — |
| **RACER-R5 (Full + ADiT-S)** | C · 3D Structure | *running* | *running* | — | *running* | — | — |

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
    ├── wave1_kcat_results.json           # Per-run Tier 2/3/4, M2 5-bin & M3 mutant ranking evaluations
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

# Train & evaluate any supported Wave-1 model on m1_random / m2_enz100 / m3_seq40
python eval/src/train.py CatPred m3_seq40

# Refresh docs/index.html after new results arrive
python eval/scripts/update_portal_leaderboard.py
```

---

## Citation

```bibtex
@misc{enzymekineticsbench2026,
  title  = {EnzymeKinetics Bench v1.0: A Leak-Free Multi-Tier Benchmark and 3D Structure Atlas for Enzyme Kinetic Parameter Prediction},
  author = {EnzymeKinetics Bench Team},
  year   = {2026},
  url    = {https://github.com/Knitua/EnzymeKineticsBench}
}
```
