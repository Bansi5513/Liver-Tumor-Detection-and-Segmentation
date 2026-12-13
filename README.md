# Liver Tumor Detection and Segmentation in 3D Abdominal CT

Two-stage deep-learning pipeline (liver localisation, then a 3D U-Net tumor segmenter) trained on AbdomenAtlas 3.0.
We compare a baseline (M0), a proposed recipe (M3: small-tumor oversampling + Focal Tversky loss) and their ensemble.
Research prototype, not for clinical use.

## Repository layout
| Path | Contents |
|---|---|
| `notebook/liver_tumor_pipeline_final.ipynb` | Clean end-to-end code (data download, preprocessing, training, evaluation) |
| `notebook/run_log_executed_notebook.ipynb` | Same run with printed outputs (proof of the run) |
| `data_split/` | Patient-level train/val/test split (`splits.csv`), chosen cases, manifest |
| `results/` | `summary.csv`, `bootstrap.csv`, `per_case.csv`, `thresholds.json`, overlay figures |
| `eda/` | Dataset analysis figures and tables |
| `logs/` | Training logs for M0 and M3 |
| `charts_for_slides/` | Final result charts |
| `results_summary.xlsx` | All key numbers |
| `00_START_HERE.md` | Detailed project hand-off notes and key results |

## Reproducing the results
1. Open `notebook/liver_tumor_pipeline_final.ipynb` on **Kaggle** (GPU T4) or Colab (the notebook detects both).
2. Install dependencies: `pip install -r requirements.txt` (the notebook also installs them in its first cells).
3. Keep the settings at the top (`CHUNKS = 20`, `SEEDS = 1`) to match the reported run; the data is downloaded automatically from Hugging Face inside the notebook.
4. Run all cells (about 7.9 h on a T4). Patient-level split is fixed in `data_split/splits.csv`.
5. Outputs are written to `results/`, `logs/` and `eda/` and should match the files in this repository.

## Main results (177 test scans)
| | M0 | M3 | Ensemble |
|---|---|---|---|
| Tumor Dice | 0.549 | 0.550 | 0.568 |
| False positives / scan | 3.32 | 1.39 | 1.34 |
| Liver Dice | 0.937 | 0.937 | 0.937 |

Main finding: M3 reduces false alarms by about 1.9 per scan (95% CI -2.31 to -1.54) without a significant Dice change.

## Notes
- Trained model weights (5 files, about 174 MB) are not in the repository; they are shared separately (link: TODO).
- Data: AbdomenAtlas 3.0 (Hugging Face). Please follow its license.
- Single training seed; see limitations in `00_START_HERE.md`.
