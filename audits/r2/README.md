# Post-hoc audits

These scripts and recorded outputs accompany **Sensitivity of Exact Latent-Prior Audits to Bin Admissibility in Bounded Time-Series Generation**. They are copied from the R2 companion verification archive. They inspect existing data, outputs and checkpoint tensors; they do not train a model.

## Included scripts

- `04_scripts/check_prior_and_data_r2.py`: empirical coverage, alternative bin masks, frozen-prior masses and train-fitted categorical comparisons.
- `04_scripts/check_output_sensitivity_r2.py`: four-channel output diagnostics, multiplicity correction and sign-flip sensitivity.
- `04_scripts/plot_audit_sensitivity_r2.py`: plots of mask sensitivity and held-out prior likelihood.
- Five supporting modules, seed-level CSVs, recorded aggregate outputs, and the R2 supplementary result tables.

`SOURCE_SHA256.csv` identifies the unchanged source bytes. The author-owned software is covered by the repository license; publishing these files does not change the rights applying to the source dataset or third-party artifacts.

## Read-only checks and figure reconstruction

From the repository root, with dependencies from `requirements-audit.txt` installed:

```bash
python audits/r2/04_scripts/check_prior_and_data_r2.py --help
python audits/r2/04_scripts/check_output_sensitivity_r2.py --help
python audits/r2/04_scripts/plot_audit_sensitivity_r2.py --inputs audits/r2/02_resultats --out audit_figures
```

The plot uses the recorded tables. It is not an independent recalculation from the checkpoints.

## Recalculation from external artifacts

The complete companion verification archive is required to repeat the data-dependent audits. Its prepared sensor rows, original trajectory arrays and checkpoints are not distributed in this Git release. Use its existing directory structure: `03_donnees/`, `06_traces/`, `07_fichiers_originaux/`, `01_manuscrit/`, and `02_resultats/`. Copy the release's `04_scripts/` into the companion archive's `04_scripts/`, preserving these sibling directories. The helper `verify_tables.py` deliberately resolves its input root from that layout.

From the companion archive root:

```bash
python 04_scripts/check_prior_and_data_r2.py --out verification
python 04_scripts/check_output_sensitivity_r2.py --out verification
python 04_scripts/check_iid_tolerance.py --out verification
python 04_scripts/plot_audit_sensitivity_r2.py --inputs verification --out verification/figures
```

Do not treat `--help` or the table-based plot as a fresh training reproduction. The original R2 scripts use the historical strict scores where documented; the tolerance calculation is a separate diagnostic. No DOI or journal acceptance is claimed.
