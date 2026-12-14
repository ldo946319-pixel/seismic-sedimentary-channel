# Seismic–Process Channel Interpretation

## What is this repository for?

This repository provides Python code for characterizing deepwater channel architecture. A 2.5D U-Net predicts six internal reflection configuration classes from five adjacent seismic sections. Activity, flow, erosion, and sediment preservation information derived from Delft3D simulation outputs is then incorporated to extract three-dimensional candidate channel bodies within an interpreted channel envelope.

The code supports model training, fusion of seismic and sedimentary process information, and calculation of candidate voxel counts, projected areas, and intersection over union (IoU). These analyses help assess how process information affects the spatial extent of candidate channels.

## Installation

Python 3.11 is recommended. Run the following commands from the repository root:

```bash
python -m pip install -r requirements.txt
python -m pip install -e .
```

## Quick test

```bash
python examples/quick_test.py
```

This CPU-based test uses synthetic data to check network forward prediction, probability fusion, and three-dimensional connected-component filtering. No original data or pretrained model weights are required. A successful run prints `ALL QUICK CHECKS PASSED`.

To run all unit tests:

```bash
python -m pytest tests -q
```

## Usage

Before processing actual data, configure the data locations in `configs/retrain_labeme3_u5_20261019.json` and the path constants in the relevant scripts. Inputs include SEG-Y seismic data, annotations, interpreted boundaries, and Delft3D NetCDF outputs. See `docs/input-paths.txt` for the files required by each stage.

```bash
python scripts/run_final.py --help
python scripts/run_final.py train
```

Replace `train` with the desired stage name:

| Stage | Function |
|---|---|
| `train` | Model training and validation |
| `infer` | Six-class probability prediction and three-dimensional sampling |
| `simulation` | Read Delft3D outputs |
| `registration` | Spatial registration of simulation and seismic data |
| `process` | Construct sedimentary process priors |
| `flow` / `stages` | Flow statistics and process-stage segmentation |
| `attributes` | Extract seismic attributes |
| `fusion` | Fuse seismic and process support |
| `bodies` | Extract three-dimensional candidate channel bodies |
| `projection` | Calculate projected areas and IoU |
| `ablation` / `local-audit` | Ablation analysis and local checks |

Each stage reads its required input files and saves results to the output directory specified in the script.

## Outputs

Results are saved to the output directory specified for each stage. The main file types are:

- `.pt`: Trained model weights.
- `.npz`: Arrays containing six-class prediction support, process priors, fused support, three-dimensional candidate bodies, and projection masks.
- `.csv`: Connected-component statistics, projected areas, IoU, and sensitivity analysis results.
- `.json`: Model selection records, evaluation metrics, and computational checks.
