# Liver Tumor AI: team hand-off (read this first)

Everything you need to make the **PPT** and the **report** is in this folder. All numbers come from one finished run (7.9 h on a Kaggle T4 GPU) and were checked against the result files. **Use only these numbers.**

## 1. What the project is (one paragraph)
We built a two-stage deep-learning pipeline for **liver tumor detection and segmentation in 3D abdominal CT**. Stage 1 finds the liver and crops it. Stage 2 (a 3D U-Net) outlines every tumor voxel by voxel inside the liver, so we get tumor **location, count and size**, not only a YES/NO. We compare a baseline (**M0**), our proposed training recipe (**M3**) and the **ensemble** (average of M0 and M3).
It is a **research prototype, not for clinical use**.

## 2. What is in this folder
| Item | What it is | Use it for |
|---|---|---|
| `results_summary.xlsx` | All key numbers, claims/limitations, open questions | The single source of truth for numbers |
| `charts_for_slides/` | 5 ready-made PNG charts (200 dpi) | Drop straight into slides |
| `results/` | `summary.csv`, `bootstrap.csv`, `thresholds.json`, `per_case.csv`, `figures/overlays_*.png` (tumor outlines on CT slices) | Tables, visual examples |
| `eda/` | Dataset analysis figures (class balance, spacing, tumor volume, HU values, overlays) | Data slide / Data section |
| `logs/` | Training logs of M0 and M3 (loss and validation per epoch) | Training curves |
| `data_split/` | `splits.csv` (which scan is train/val/test), `chosen_cases.txt`, `manifest.csv` | Reproducibility, exact counts |
| `notebook/` | `liver_tumor_pipeline_final.ipynb` (clean code that produced the results) and `run_log_executed_notebook.ipynb` (the same run with its printed output) | Methods details, proof of the run |

**Not included (too big): trained model weights** (5 files, about 36 MB each, 174 MB total). Share them separately by Google Drive, and later as a GitHub Release (never in the repo itself).

## 3. Key facts
**Data (AbdomenAtlas 3.0):** 4,622 CT scans scanned (20 data chunks, about half of the dataset). Used **1,177 scans**: 727 with liver tumors + 450 healthy (about 13% of the full dataset; the full-dataset size of about 9,262 is our estimate, so say "about 13%").
**Split by patient:** 882 train (545 tumor + 337 healthy), 118 validation (73 + 45), **177 test (109 + 68)**. The test set was never used for training or tuning.
**Tumors:** 3,192 in all 1,177 scans (1,778 under 10 mm, 805 between 10 and 20 mm, 609 of 20 mm or more). In the test set: 468 tumors (254 / 134 / 80).
**Settings:** CT resampled to 1.0 x 1.0 x 1.5 mm, intensity clipped to -100..250 HU, liver cropped with a 20 mm margin. 3D U-Net (channels 24-48-96-192-320), patches 96 x 96 x 64, batch 2, AdamW lr 3e-4 with warm-up and cosine decay, mixed precision. 431 epochs per tumor model (250 batches each), one training run (one seed). The liver model works on a coarser 3 mm grid.
**M0 (baseline):** Dice + BCE loss, standard sampling (33% of patches on tumors).
**M3 (proposed):** small-tumor oversampling (half of patches on tumors, half of those on small tumors) + Focal Tversky + BCE loss (favors recall).
**Ensemble:** average of M0 and M3 probabilities. Each model's probability threshold is tuned on the validation set only.

## 4. Results (177 test scans)
| | M0 | M3 | Ensemble |
|---|---|---|---|
| Liver Dice | 0.937 | 0.937 | 0.937 |
| **Tumor Dice** | 0.549 | 0.550 | **0.568** |
| Tumors detected (sensitivity) | 64.5% | 63.7% | 63.9% |
| Precision | 33.9% | 54.5% | 55.4% |
| **False positives per scan** | 3.32 | **1.39** | **1.34** |
| Healthy scans wrongly flagged | 91% | 41% | 43% |
| Tumors under 10 mm detected | 46.9% | 45.7% | 44.5% |
| Tumors 10-20 mm detected | 85.8% | 84.3% | 87.3% |
| Tumors 20 mm or larger detected | 85.0% | 86.3% | 86.3% |
| Scan-level YES/NO accuracy* | 65.0% | 82.5% | 83.1% |

*Calculated by us from `per_case.csv` (a scan counts as "tumor" if anything is predicted in it). It is **not** reported by the training run, so say so in the report.

## 5. What we can and cannot say
**Can say**
- Liver extraction works very well (Dice 0.94).
- **M3 cuts false alarms by about 1.9 per scan versus M0, and this is statistically clear** (95% CI -2.31 to -1.54; see `results/bootstrap.csv`). This is our main finding.
- The ensemble has the highest tumor Dice (0.568), slightly. We did not test whether this gain is significant, so write "slightly higher".
- Large tumors (20 mm or more) are detected reasonably well (about 85%).

**Cannot say**
- That M3 improves tumor Dice or small-tumor detection (Dice difference +0.001, CI -0.019 to +0.021; the small-tumor CI also includes zero).
- That doubling the data beat our first pilot (600 scans, tumor Dice 0.565, 23% of healthy scans flagged). The test sets differ (177 vs 91 scans, different resolution), so the two are not directly comparable.
- That it is ready for clinical use (about 41% of healthy scans are still flagged).
- Do not write "state of the art" or "high accuracy".

**Limitations (put these in the report and on a slide)**
- Tumor Dice is only moderate (about 0.55-0.57). More than half of the tumors under 10 mm are missed.
- One training run (one seed), one dataset, about 13% of the data, no external validation.
- Half-precision training was unstable at times: a safeguard skipped 917 of 215,500 training batches (0.4%); no model weights were corrupted.

## 6. Suggested PPT outline (about 12 slides)
| # | Slide | Use |
|---|---|---|
| 1 | Title, team, one-line result | |
| 2 | Problem and motivation (liver tumors, CT, small tumors are hard) | Your Phase 1 slides / base paper |
| 3 | Dataset and split | `results_summary.xlsx` (Data sheet), `eda/fig1_class_balance.png`, `eda/fig2_spacing.png` |
| 4 | Method: two-stage pipeline (draw: CT -> liver model -> crop -> tumor U-Net -> tumor mask) | Section 3 above |
| 5 | M0 vs M3 vs ensemble: what differs | Section 3 above |
| 6 | Training setup and curves | `charts_for_slides/4_training_curves.png` |
| 7 | Result 1: tumor Dice | `charts_for_slides/1_tumor_dice.png` |
| 8 | **Result 2: false alarms (main finding)** | `charts_for_slides/2_false_alarms.png` |
| 9 | Result 3: detection by tumor size (weakness: tiny tumors) | `charts_for_slides/3_sensitivity_by_size.png` |
| 10 | Scan-level YES/NO and visual examples | `charts_for_slides/5_scan_level_accuracy.png`, `results/figures/overlays_m3_s0.png` |
| 11 | Limitations and honest takeaways | Section 5 above |
| 12 | Future work and conclusion | More seeds, nnU-Net comparison, another dataset, more data, better small-tumor handling |

## 7. Suggested report outline
Abstract, 1 Introduction, 2 Related work (base paper from Phase 1), 3 Data (counts, split, preprocessing), 4 Methods (pipeline, M0/M3, loss, ensemble, threshold tuning, metrics), 5 Experimental setup (hardware, epochs, seed), 6 Results (tables from `results_summary.xlsx`), 7 Discussion (what helped, what did not), 8 Limitations, 9 Conclusion and future work, References, Appendix (how to reproduce).

## 8. Plain-language glossary (for slides)
- **Dice / IoU:** overlap between the predicted and the true tumor outline (1 = perfect, 0 = none).
- **HD95:** how far, in mm, the predicted outline is from the true one at the worst 5% of points (lower is better).
- **Sensitivity (recall):** share of real tumors found. **Precision:** share of predicted tumors that are real.
- **False positive:** a predicted tumor where there is none. **Specificity:** share of healthy scans correctly cleared.
- **Validation vs test:** validation is used to tune settings (the threshold); the test set is touched once, for the final numbers.
- **Ensemble:** averaging two models' predictions.

## 9. Still to fill in before submitting
- Author names / team (Team Questions sheet in the spreadsheet).
- Dataset citation and license: check the AbdomenAtlas 3.0 page on Hugging Face (`AbdomenAtlas/AbdomenAtlas3.0Mini`) for the required citation and terms before sharing anything derived from it. Do not put CT scans in the repo.
- Base-paper reference from the Phase 1 slides.
- Decide the headline model (ensemble for best Dice, or M3 as our proposed method). Our suggestion: report all three, lead with M3 for the method and the ensemble for the best Dice.

## 10. How to reproduce
Import `notebook/liver_tumor_pipeline_final.ipynb` into Kaggle, choose GPU T4, turn Internet on, add your Hugging Face read token as the secret `HF_TOKEN`, then Save Version > Save & Run All. A fresh run takes about 8 to 9 hours. **Never put your token in the notebook or the repo.**
