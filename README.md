# Liver Tumor Detection and Segmentation in 3D CT

A two-stage 3D deep-learning pipeline for liver tumor detection and segmentation in abdominal CT (AbdomenAtlas 3.0).
Stage 1 localizes and crops the liver; Stage 2 (a residual 3D U-Net) segments tumors inside the crop, giving tumor location, count and size, not only a YES/NO decision.
We compare a baseline (**M0**), a proposed training recipe (**M3**) and the **ensemble** of the two.

> Research prototype. Not for clinical use.

## Main results (177 held-out test scans)

| | M0 (baseline) | M3 (proposed) | Ensemble |
|---|---|---|---|
| Liver Dice (Stage 1) | 0.937 | 0.937 | 0.937 |
| Tumor Dice | 0.549 | 0.550 | 0.568 |
| False positives per scan | 3.32 | 1.39 | 1.34 |
| Lesion precision | 33.9% | 54.5% | 55.4% |
| Lesion sensitivity (all sizes) | 64.5% | 63.7% | 63.9% |
| Sensitivity, lesions < 10 mm | 46.9% | 45.7% | 44.5% |
| Sensitivity, 10 to < 20 mm | 85.8% | 84.3% | 87.3% |
| Scan-level YES/NO accuracy | 65.0% | 82.5% | 83.1% |

**Main finding:** M3 reduced false positives by about 1.9 per scan versus M0 (paired bootstrap 95% CI -2.31 to -1.54).
M3 did **not** significantly change tumor Dice (+0.001, CI -0.019 to +0.021) or small-lesion detection.
Full tables: `results/summary.csv`, `results/bootstrap.csv`, `results_summary.xlsx`.

## Repository structure

| Path | Contents |
|---|---|
| `src/` | All pipeline code (data download, splits, preprocessing, training, evaluation) and `config_base.yaml` |
| `notebook/liver_tumor_pipeline_final.ipynb` | Clean notebook that writes the `src/` files and runs the whole pipeline on Kaggle/Colab |
| `notebook/run_log_executed_notebook.ipynb` | The same notebook with the printed output of the reported run |
| `data_split/` | Train/validation/test split (`splits.csv`), chosen cases, manifest, archive plan |
| `results/` | Metrics, bootstrap CIs, thresholds, per-case results, overlay figures and result charts |
| `eda/` | Dataset analysis figures and tables |
| `logs/` | Training logs of M0 and M3 |
| `results_summary.xlsx` | All key numbers in one workbook |

## Pipeline steps and scripts

| Step | Script | Purpose |
|---|---|---|
| 0 | `src/00_inspect_layout.py` | Check the file layout of the downloaded data |
| 1 | `src/01_download_subset.py` | Download masks and selected CT archives from Hugging Face |
| 2 | `src/02_build_manifest.py` | Build the case manifest and choose cases |
| 3 | `src/03_make_splits.py` | Stratified train/validation/test split (seed 42) |
| 4 | `src/04_preprocess.py` | Resample, clip HU, crop the liver |
| 5 | `src/05_train_tumor.py` | Train tumor models M0 and M3 |
| 6 | `src/06_train_liver.py` | Train the liver localization model |
| 7 | `src/07_evaluate.py` | Test evaluation, threshold selection, paired bootstrap |
| all | `src/run_all.py` | Runs every step in order (restartable) |

`common.py` and `lib_*.py` hold shared helpers; `eda_liver.py` produces the EDA outputs.

## Reproducing the results

**Prerequisites:** an NVIDIA GPU (reported run: Kaggle T4), about 35 GB of free temporary disk, internet access, Python 3.10+ and the packages in `requirements.txt`.

### Dataset access
1. Create a free [Hugging Face](https://huggingface.co/) account and a read token (Settings, Access Tokens).
2. Open the [AbdomenAtlas 3.0 Mini](https://huggingface.co/datasets/AbdomenAtlas/AbdomenAtlas3.0Mini) page and accept any terms shown.
3. Provide the token as `HF_TOKEN` (Kaggle secret or environment variable). The pipeline downloads the data itself; no manual download is needed.

### Option A: Kaggle notebook (what we used)
1. Upload `notebook/liver_tumor_pipeline_final.ipynb` to Kaggle.
2. Session options: GPU T4, Internet on.
3. Add your Hugging Face read token as a Kaggle secret named `HF_TOKEN`. Never put the token in the notebook or in this repository.
4. Keep the settings in the first code cell as provided (`CHUNKS = 20`, `SEEDS = 1`, `MODELS = "m0 m3"`). `RESUME` and `REDO` only apply if outputs of an earlier run are attached; with nothing attached a fresh run starts automatically.
5. Choose **Save Version, Save & Run All**. A fresh run takes about 8 to 9 hours.

### Option B: command line
```bash
git clone https://github.com/Bansi5513/Liver-Tumor-Detection-and-Segmentation.git
cd Liver-Tumor-Detection-and-Segmentation
pip install -r requirements.txt
export HF_TOKEN=<your Hugging Face read token>
cd src
cp config_base.yaml config.yaml        # then edit raw_root / work_dir paths if needed
python run_all.py --repo AbdomenAtlas/AbdomenAtlas3.0Mini --chunks 20 --hours 9 --models m0 m3 --seeds 1
```
`run_all.py` is safe to stop and restart: finished steps are skipped and training resumes. The individual steps can also be run on their own (see each script's docstring).

### Expected outputs
A completed run writes to `work/results/`: `summary.csv` (main metrics), `bootstrap.csv` (paired M3 vs M0 differences), `per_case.csv`, `thresholds.json` and overlay figures in `work/results/figures/`. Training logs are in `work/logs/` and the checkpoints in `work/ckpt/`; `run_all.py` also bundles the small result files into `results_bundle.zip`.
Reference copies of these outputs from our run are in `results/` and `logs/` in this repository.
Key numbers to expect: liver Dice 0.937; tumor Dice 0.549 / 0.550 / 0.568 (M0 / M3 / ensemble); false positives per scan 3.32 / 1.39 / 1.34.

### Notes on reproducibility
- The train/validation/test split is fixed in `data_split/splits.csv` (seed 42, stratified by tumor group). The split is at case level: one case is treated as one patient because patient identifiers are unavailable, so patient-level independence cannot be established.
- The number of training epochs is set by the time budget (`--hours`). Our run reached 431 epochs per tumor model in about 7.9 hours on a Kaggle T4, so different hardware will give a different epoch count and slightly different numbers.
- One training seed was used, so no run-to-run variance is reported.

## Method summary
- **Data:** AbdomenAtlas 3.0 Mini. 1,177 scans used (727 with liver tumors, 450 without): 882 train, 118 validation, 177 test.
- **Preprocessing:** reorientation, CT clipped to -100..250 HU, resampling to 1.0 x 1.0 x 1.5 mm (liver model on a 3 mm grid), liver crop with a 20 mm margin.
- **Model:** residual 3D U-Net (channels 24-48-96-192-320), patches 96 x 96 x 64, batch size 2, AdamW (lr 3e-4, warm-up and cosine decay), mixed precision.
- **M0:** Dice + BCE loss, 33% of patches centered on tumors.
- **M3:** 50% of patches on tumors (half of those on small lesions), Focal Tversky (alpha 0.6, beta 0.4, gamma 0.75) + BCE loss.
- **Ensemble:** average of the M0 and M3 probability maps. Probability thresholds were tuned on the validation set only (M0 0.8, M3 0.3, ensemble 0.5; `results/thresholds.json`).
- **Evaluation:** Dice/IoU, lesion-level detection (predicted component overlapping a reference lesion at IoU >= 0.10), scan-level decision, and 2,000 paired bootstrap resamples of the test scans.

## Limitations
- Tumor Dice is moderate (about 0.55 to 0.57); more than half of the tumors under 10 mm are missed.
- Sampling and loss were changed together in M3, so the improvement cannot be attributed to one of them.
- One seed, one enriched cohort (about 13% of the dataset), no external validation; about 41% of healthy scans are still flagged by M3.
- Scan-level accuracy was computed by us from `results/per_case.csv` and reflects the enriched test cohort.
- A safeguard skipped 917 of 215,500 training batches (0.4%) because of unstable half-precision training; no model weights were corrupted.

## Model weights
Trained weights are not distributed. Running the pipeline regenerates them (about 7.9 hours on a Kaggle T4 GPU; see "Reproducing the results").

## Data and license
- Dataset: [AbdomenAtlas 3.0 Mini](https://huggingface.co/datasets/AbdomenAtlas/AbdomenAtlas3.0Mini) on Hugging Face. Please read its page for the required citation and terms of use. No CT scans are included in this repository.
- Code: MIT License (see `LICENSE`).
