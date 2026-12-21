# Embryo Stage Classification — CNN + LSTM

Temporal classification from contiguous embryo frames, comparing weighted cross-entropy against cross-entropy with expected absolute ordinal stage distance.

> Educational research only. Not a diagnostic, treatment, embryo-selection, or clinical decision tool.

## Notebooks

- [Embryo_LSTM(AD23B1034).ipynb](Embryo_LSTM%28AD23B1034%29.ipynb)

## Reproduce the experiments

Create a Python 3.11 virtual environment:

```bash
python -m venv .venv
python -m pip install -r requirements.txt
jupyter notebook
```

Activate the environment before installing. For PyTorch/TensorFlow, use the framework's installation instructions appropriate to your CUDA and operating system versions. GPUs are recommended for full model training.

**Dataset configuration:** Set `EMBRYO_DATA_DIR and EMBRYO_ANN_DIR` to your downloaded dataset directory (local default: `data/embryo_dataset and data/embryo_dataset_annotations`). Existing Kaggle paths are used if available. Kaggle abhishekbuddiga06/embryo-dataset. Image folders by embryo ID and matching *_phases.csv annotation tables (phase, start, end).

The source data and pretrained models are not included. Review the underlying data licence/usage terms before downloading.

Run each notebook from top to bottom. The current notebook output cells are cleared rather than showing stale metrics from the earlier experiment. Historical runs remain in Git history.

## Lightweight validation

```bash
python -m pip install numpy
python -m unittest -v test_notebooks
```

This checks Python cell compilation, split boundaries, class weights, mask pairing and metric utilities. It does **not** rerun full experiments. No new clinical or benchmark performance claims are made without dataset/GPU execution.

## Methodological limitations

Embryo-disjoint splits; adjacent frame sequences only. tHB merged into tEB as in original design; group-level splitting may still not establish patient-level independence. Results on overlapping clips are not independent patient outcomes.
