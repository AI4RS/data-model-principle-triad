# Data–model–principles triad: a worked example on Sen1Floods11

Code for the worked example in Section 7 of "A Data–Model–Principles Framework for Responsible Planetary Intelligence". A U-Net (and, as a robustness check, a ViT) is trained to map flood water in Sentinel-1 images from Sen1Floods11 and compared with Otsu thresholding. The results are then assessed region by region under two principles: Equitable Representation (does the model work well enough in every region?) and Epistemic Humility (when the model is at least 90% confident, is it right that often in every region?).

The Sen1Floods11 images are not included; download them as in step 1 below.

## Repository layout

```
src/        shared code: data loading and pixel counts (common.py), U-Net and ViT models (models.py)
scripts/    training, evaluation, figures and tables
results/    per-image results of every training run, summaries, decisions, Table S2, calibration tests, timings
```

`results/policy_chips.csv` holds the out-of-range flag from the first one-seed run. Model weights are not stored in the repository (see `.gitignore`).

## Requirements

Python 3 with the packages in `requirements.txt`:

```
pip install -r requirements.txt
```

## Reproduce

1. Download the hand-labelled data:
   ```
   mkdir -p data
   gsutil -m cp -r gs://sen1floods11/v1.1/data/flood_events/HandLabeled/{S1Hand,LabelHand,S1OtsuLabelHand} gs://sen1floods11/v1.1/splits/flood_handlabeled data/
   ```
2. Download the ViT-S/16 weights pretrained on ImageNet-21k (Steiner et al. 2022), needed only for the ViT runs:
   ```
   mkdir -p vit_weights
   gsutil cp gs://vit_models/augreg/S_16-i21k-300ep-lr_0.001-aug_light1-wd_0.03-do_0.0-sd_0.0.npz vit_weights/
   ```
3. Train, 40 epochs per run (about 0.5 CPU-hours per U-Net run and 0.8 per ViT run):
   - U-Net, five runs: `python3 scripts/train_seg.py unet data out SEED 40` for SEED 0 to 4.
   - ViT, three runs: `VIT_WEIGHTS=vit_weights/S_16-i21k-300ep-lr_0.001-aug_light1-wd_0.03-do_0.0-sd_0.0.npz python3 scripts/train_seg.py vit data out SEED 40` for SEED 0 to 2.
   - Sri Lanka left out of training: `python3 scripts/train_seg.py unet data out 0 40 Sri-Lanka`.
   - Bolivia with ten labelled images added: `python3 scripts/train_seg.py unet data out SEED 40 - FOLD` for SEED 0 to 2 and FOLD 0 to 2.

   `bash scripts/run_all.sh NAME` runs the whole list in `scripts/jobs.txt`; it can be started twice to run two jobs in parallel.

   Each run writes per-image pixel counts (`{tag}_chips.csv`), run details (`{tag}_meta.json`), labelled and water pixels per probability bin (`{tag}_calib.csv`) and the weights (`{tag}_weights.pt`).
4. Summaries, decisions, Figure 2, Table S2, the 90% confidence test and the numbers quoted in the text:
   ```
   bash scripts/build_outputs.sh out
   ```
   Running it on the stored results (`bash scripts/build_outputs.sh results`) rebuilds the same files without training.
5. Computing time on one core: `OMP_NUM_THREADS=1 python3 scripts/timing.py data out`.

## Licence

Code: MIT (see `LICENSE`). Sen1Floods11 data: see the dataset's own licence (Bonafilia et al. 2020).
