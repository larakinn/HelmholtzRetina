# HelmholtzRetina

Diabetic-retinopathy fundus pipeline on the Kaggle EyePACS dataset, covering both
discriminative baselines (classification, PatchCore, PaDiM) and a from-scratch
generative stack (KL autoencoder + latent diffusion) for synthesising graded
fundus images. Preprocessing, splits, and methods are swappable without touching
the surrounding code.

The diffusion and VAE code is implemented directly (schedules, losses, samplers,
the U-Net and the autoencoder) rather than pulled from a high-level library.

## Folder layout

```
Data/                  # raw images + trainLabels.csv (read-only, not tracked)
data_processed/        # cached preprocessed images, content-addressed (not tracked)
splits/                # JSON split files (patient-aware)
runs/                  # experiment outputs (not tracked)
configs/               # YAML configs (preprocess / split / method / vae / diffusion / experiment)
src/                   # framework code
```

## Setup

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

For a CUDA build of PyTorch, install the wheel matching your toolkit from
https://pytorch.org/get-started/locally/ (see `requirements-cuda.txt`).

## Generative pipeline

```powershell
# 1. Preprocess to a fixed-size, field-of-view-normalised cache
python -m src.cli.preprocess --config configs/preprocess/retina_256.yaml

# 2. Patient-aware train/val/test split
python -m src.cli.make_splits --config configs/split/patient_80_10_10.yaml

# 3. Train the autoencoder, then check reconstruction on held-out images
python -m src.cli.train_vae --config configs/vae/vae_256.yaml
python -m src.cli.eval_vae  --ckpt runs/<vae_run>/checkpoints/vae.pt

# 4. Encode the dataset to latents (optionally oversampling rare grades)
python -m src.cli.encode_latents --ckpt runs/<vae_run>/checkpoints/vae.pt

# 5. Train conditional latent diffusion (DR grade + eye laterality)
python -m src.cli.train_latent_diffusion --config configs/diffusion/ldm_256.yaml
```

The diffusion trainer uses v-prediction with a zero-terminal-SNR schedule,
Min-SNR loss weighting, classifier-free guidance, and an EMA of the weights.

## Discriminative experiments

```powershell
python -m src.cli.run_experiment --config configs/experiment/baseline_classifier.yaml
python -m src.cli.run_experiment --config configs/experiment/patchcore_subset2k.yaml
```

Each `run_experiment` call writes a new folder under `runs/` named
`YYYY-MM-DD_HHMMSS__<method>__<preprocess>__<split>__<tag>/` with the resolved
config, metrics, predictions, plots, checkpoints, and a log.

## Adding a new method

1. Create `src/methods/<family>/my_method.py` that subclasses `Method` and
   registers itself with `@register("my_method")`.
2. Drop a YAML at `configs/method/my_method.yaml`.
3. Reference it from an experiment config.

The same registry pattern applies to `src/preprocessing/` and `src/splits/`.

## Data paths

All paths live in `configs/paths.yaml`. Adjust there if you move the dataset.

