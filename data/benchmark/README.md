# Benchmark Data Sources

This directory contains PDB files for ProtQC validation. The full benchmark set will be assembled from the datasets below.

## Current Files

- `ubiquitin.pdb` — Human ubiquitin (1UBQ, 76 residues). Positive control: known stable, well-characterized fold.
- `gfp.pdb` — Green fluorescent protein (1EMA, 238 residues). Positive control: stable beta-barrel with internal chromophore cavity.

## Planned Benchmark Datasets

### Garcia et al. 2026 — De novo design success/failure labels

- **Paper:** Garcia, Kortemme et al. "Benchmarking computational protein design methods on a comprehensive experimental dataset." *Nature Methods* (2026).
- **Data:** 614 monomeric de novo designs with experimental success/failure labels (solubility, folding, thermal stability).
- **Format:** CSV with sequences, pLDDT scores, Rosetta energy terms, and binary success labels.
- **Access:** Supplementary data tables from the paper. No PDB files — structures must be predicted (ESMFold/ColabFold).
- **Use in ProtQC:** Primary calibration dataset for risk score weights and verdict thresholds. The success/failure labels provide ground truth for ROC analysis.

### Hermosilla et al. 2024 — Beta-barrel designs

- **Paper:** Hermosilla, Bhatt et al. "Computational design of mechanically coupled beta-barrel protein assemblies." *bioRxiv* (2024).
- **Data:** Designed beta-barrel proteins with PDB structures deposited on Zenodo.
- **Link:** https://zenodo.org/records/10203830
- **Format:** PDB files of designed structures plus Rosetta relaxed models.
- **Use in ProtQC:** Tests cavity detection on barrel architectures (internal channels are structural features, not defects). Validates that fpocket suspicious cavity flagging does not penalize legitimate barrel cavities.

### Chevalier et al. 2017 — Massively parallel mini-protein designs

- **Paper:** Chevalier, Silva et al. "Massively parallel de novo protein design for targeted therapeutics." *Nature* 550, 74-79 (2017).
- **Data:** ~22,000 mini-protein binder designs with experimental binding and stability data.
- **Link:** https://zenodo.org/records/1000218
- **Format:** PDB files of designed structures with associated experimental measurements.
- **Use in ProtQC:** Large-scale validation of risk score discrimination between experimentally successful and failed designs. Tests whether composite score outperforms pLDDT alone on a diverse mini-protein set.

## Data Preparation Notes

- PDB files from external sources should be placed in this directory or subdirectories named by dataset (e.g., `garcia2026/`, `hermosilla2024/`).
- For Garcia et al. (sequences only), generate structures with: `protqc analyze SEQUENCE --skip-md` or fold externally with ColabFold.
- All benchmark PDBs should be single-chain, monomeric, and free of ligands/cofactors unless testing specific scenarios.
