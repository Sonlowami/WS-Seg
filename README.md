# WS-Seg: medical image segmentation in weight space

This project asks whether a network can segment a medical image by working on
the *weights* of an implicit neural representation (INR) of that image, rather
than on its voxels.

```
image ──fit──► intensity decoder weights ──hypernetwork──► SDF decoder weights ──run──► SDF ──threshold at 0──► mask
                        └────────── both decoders sit on one shared, frozen coordinate encoder ──────────┘
```

1. A shared SIREN **encoder** of 3D coordinates is trained across many images,
   following STRAINER (through the [Alpine](https://github.com/kushalvyas/alpine)
   library), then frozen.
2. A small **intensity decoder** is fitted on that encoder for each image (or
   each slice). Its weights are the image's representation.
3. A **hypernetwork** maps those weights to the weights of an **SDF decoder**,
   which outputs the signed distance to the structure's boundary.
4. Thresholding the SDF at zero gives the mask, which is scored with Dice and
   NSD.

The hypernetwork is trained through the SDF loss on the decoder's output, so it
needs segmentation masks but no target weights. Data comes from the
[Medical Segmentation Decathlon](http://medicaldecathlon.com/) (MSD).

## Experiments

| | Question | Entry point |
|---|---|---|
| 1 | Is an encoder pretrained on images (Encoder I) or on SDFs (Encoder II) a better prior for fitting an unseen case's SDF? | `experiments/run_translation_test.py` |
| 2 | Can a hypernetwork predict a case's SDF decoder from its 3D intensity decoder? | `experiments/hypernet/run_hypernet.py` |
| 3 | Does it do better with one decoder per 2D slice, and with context from neighbouring slices? | `experiments/slices/run_slices.py` |

Experiments 2 and 3 both build on an intensity encoder and do not use
Encoder II.

## Setup

```bash
pip install -r requirements.txt
pip install torchinfo python-dotenv nibabel pytest
```

The second line covers packages the code imports that `requirements.txt` may
not list. Use a CUDA GPU for real runs; the tests run on a CPU.

**Data.** Download and extract MSD tasks so that each is a folder with its own
`dataset.json`, e.g. `/data/Decathlon/Task04_Hippocampus/dataset.json`.

**Weights & Biases.** Runs log to wandb. Put `WANDB_API_KEY=...` in a `.env`
file (ignored by git), or set `WANDB_MODE=disabled` to run without an account.

## Configuration

Every entry point takes a YAML file with `--config`. The committed
`config/training_config.yaml` predates experiments 2 and 3 and lacks some
required keys, so start from this one, which covers all of them:

```yaml
experiment_name: "encoder_I_intensity"     # checkpoints go to checkpoints/<experiment_name>
target_signal: "intensity"                 # "sdf" for Encoder II

data:
  root: "/data/Decathlon"
  tasks: ["Task04_Hippocampus"]
  spacing_mm: [1.0, 1.0, 1.0]
  normalization: "z-norm"
  per_modality: true                       # one decoder per image modality
  splits_dir: "splits"
  split: {train: 0.8, val: 0.1, test: 0.1, seed: 42}

model:
  encoder_layers: 5
  decoder_layers: 2
  hidden_dim: 256
  decoder_hidden_dim: 64                   # small decoders keep the weight vectors short
  omega: 30.0

optimizer: {name: "adamw", initial_lr: 1.0e-4}
scheduler: {name: "cosine"}

training:
  steps: 20000
  cases_per_step: 8
  log_every_n_epochs: 100                  # in steps, despite the name
  points_per_step: 262144
  eval_chunk_size: 1048576
  device: "auto"

dec_training: {steps: 4000, split: "train"}

sdf:
  alpha: 5.0                               # SDF clipping distance, mm
  eikonal_lambda: 0.1
  label_groups: "auto"                     # one channel per non-background label
  per_label: true                          # one decoder per label
  decode_mode: "independent"
  band_fraction: 0.5                       # share of points sampled near the boundary

hypernet:                                  # experiment 2, and the learners of experiment 3
  test_fraction: 0.2
  split_seed: 42
  hidden_dim: 1024
  layers: 2
  norm: "batch"                            # batch | layer | null
  dropout: 0.0
  lr: 1.0e-4
  weight_decay: 0.001
  steps: 20000
  cases_per_step: 16
  points_per_step: 65536
  floor_steps: 4000
  ceiling_steps: 4000

slices:                                    # experiment 3
  base_stride: 1                           # 1 = use every slice; the transformer needs it
  points: [[1.0, 1]]                       # [fraction of training cases, slice stride]
  encoder_steps: 10000
  decoder_steps: 1000
  # transformer_dropout: 0.2               # transformers only; default: the hypernet block's
  # transformer_weight_decay: 0.1

wandb: {entity: "your-entity", project: "ws-seg", run_name: null}
```

- **Keep every block at the top level.** A block indented under another one is
  ignored without an error, and the code falls back to its defaults.
- **Leaving a key out is not neutral.** The defaults are in `DEFAULTS` at the
  top of `run_hypernet.py` and `run_slices.py`. `sdf.band_fraction` defaults to
  0, which turns boundary sampling off.

## Running

Run everything from the repository root. Add `--help` to any command for all
its options; each script's docstring describes its methods and outputs.

### 1. Encoders and the translation test

```bash
python -m experiments.run_encoder_I  --config config/my_config.yaml
python -m experiments.run_encoder_II --config config/my_sdf_config.yaml   # a copy with its own experiment_name

python -m experiments.run_translation_test \
    --encoder_I_ckpt checkpoints/encoder_I_intensity \
    --encoder_II_ckpt checkpoints/encoder_II_sdf \
    --split test --out results/translation_test
```

A randomly initialized encoder is included as the no-prior baseline. All arms
share the same fitting settings, seed and point batches, so they differ only in
the encoder. `experiments/run_encoder_sweep.py` compares encoder sizes, and
`experiments/visualize_sdf_fit.py` writes one fitted case as NIfTI files for a
viewer.

### 2. 3D hypernetwork

```bash
# One intensity decoder per training image, on the frozen Encoder I
python -m experiments.run_decoder_training --config config/my_config.yaml \
    --encoder_ckpt checkpoints/encoder_I_intensity

# Writes to <decoders_dir>_hypernet
python -m experiments.hypernet.run_hypernet --config config/my_config.yaml \
    --decoders_dir checkpoints/encoder_I_intensity_decoders_d64_L2
```

| Method | What it is |
|---|---|
| `floor` | One SDF decoder per label fitted to all training cases: the average shape |
| `ridge` | Ridge regression between PCA coordinates of the decoder weights |
| `hypernet` | MLP on the full weight vectors |
| `pca_hypernet` | The same MLP on PCA coordinates (only with `--methods pca_hypernet`) |
| `ceiling` | An SDF decoder fitted directly to each test case's own mask |

The ceiling is a reference fitted with a fixed number of steps, not a strict
upper bound.

### 3. Slice decoders and the transformer

```bash
python -m experiments.slices.run_slices --config config/my_config.yaml \
    --out_dir results/slices/base \
    --methods hypernet transformer transformer_nocontext ceiling
```

This trains its own slice encoder, fits one intensity decoder per slice, then
trains and scores each method. Predicted slices are stacked back into the
volume and scored in 3D, so the results are comparable with experiment 2 on the
same test cases.

| Method | What it is |
|---|---|
| `floor` | One SDF decoder per label fitted to all training slices |
| `hypernet` | MLP on one slice's decoder weights and its position in the volume |
| `position_only` | The same MLP without the image: a positional atlas |
| `transformer` | Predicts each slice's decoder from the whole stack of slices |
| `transformer_nocontext` | The same transformer, with each slice seeing only itself |
| `ceiling` | An SDF decoder fitted directly to each test slice's own mask |

Useful options:

- `--resume` continues an interrupted run, skips finished work and refuses to
  mix results from different settings.
- `--points cases1_stride1` runs only some of `slices.points`.
- `--encoder_ckpt <dir>` uses another encoder, such as Encoder I. Give it its
  own `--out_dir`.
- `--alpha_mm <mm>` overrides `sdf.alpha`, and `--shared_cache <run>` reuses
  another run's encoder and intensity decoders in place. Together they make an
  alpha sweep cheap:

```bash
for A in 3 5 10; do
  python -m experiments.slices.run_slices --config config/my_config.yaml \
      --out_dir results/slices/alpha$A --shared_cache results/slices/base --alpha_mm $A \
      --methods hypernet transformer transformer_nocontext ceiling --resume
done
```

### Comparing runs

```bash
# Runs that differ in one setting; warns if anything else differs
python -m experiments.slices.compare_runs --reference 5 --out results/alpha_sweep \
    --runs 3=results/slices/alpha3 5=results/slices/alpha5 10=results/slices/alpha10

# 2D slices (experiment 3) against 3D volumes (experiment 2)
python -m experiments.slices.compare_2d_3d --slices results/slices/base/results.csv \
    --volume checkpoints/encoder_I_intensity_decoders_d64_L2_hypernet/results.csv
```

Both pair the runs by test case and report mean differences, bootstrap
intervals and Holm-corrected Wilcoxon tests. These cover variation between
patients, not between training runs: repeat a small difference with other seeds
before relying on it.

## Outputs

| File | Contents |
|---|---|
| `results.csv` | One row per method, test input and label: the raw scores |
| `summary.csv`, `summary_per_label.csv` | Means and medians over test cases |
| `config.json`, `split.json` | The settings and the train/test cases of the run |
| `learner_settings.json` | Experiment 3: the settings each method was trained with |
| `slice_decoders/`, `ceiling_decoders/`, `encoder/` | Experiment 3: cached fits |

`dice` and `nsd` are computed on the 1 mm grid the model works on.
`native_dice` and `native_nsd` are computed on the original label file's grid
and are the numbers to report. Labels absent from a case's ground truth are
left out of the averages.

## Data and labels

- **`dataset.json` is the source of truth.** File lists, label names and
  modalities are read from each task's own file.
- **Splits are saved once.** MSD test images have no labels, so validation and
  test cases are taken from the training list and saved to
  `splits/<task>.json`. Loading stops if the config no longer matches that file.
- **Experiments 2 and 3 split again.** By default they use only the cases of
  the `train` split and divide those into training and test cases with
  `hypernet.test_fraction` and `hypernet.split_seed`.
- **`sdf.label_groups`** defines the output channels: `"auto"` (one per label),
  `[[1], [2]]`, nested regions such as `[[1, 2, 3], [2, 3], [3]]`, or
  `[["foreground"]]`. With overlapping regions, keep
  `decode_mode: "independent"`.
- **Mixing tasks** with different modalities or label sets works with
  `data.per_modality: true` and `sdf.per_label: true`.
- **SDFs are negative inside** the structure, in millimetres, and clipped to
  ±`sdf.alpha`. The Eikonal term applies only where the target is not clipped.

## Known limitations

- **Encoder I sees the test images of experiment 2.** It is trained on the whole
  `train` split, which experiment 2 then divides into training and test cases.
  It sees images only, never masks. The slice encoder of experiment 3 uses
  training cases only.
- **Keep `sdf.alpha` above the voxel size.** Voxel centres are never closer than
  one voxel to the boundary, so on the 1 mm grid an `alpha` of 1 mm or less
  leaves the clipping band empty and switches off both the Eikonal term and
  boundary sampling. This follows from how the SDF is computed; no experiment
  has been run at that setting.
- **Runs are seeded but not bit-for-bit reproducible on a GPU**, because
  deterministic GPU operations are not enforced.

## Repository layout

```
config/        Example configuration
data/          MSD reader, splits, preprocessing
sdf/           Coordinate grids; SDF targets from label maps
models/        Encoder/decoder interface and the STRAINER model (built on Alpine)
training/      Encoder training, single-image fitting, losses, SDF fitting and scoring
experiments/   Entry points for experiment 1, decoder training and visualization
  hypernet/    Experiment 2: 3D hypernetworks, ridge and PCA variants
  slices/      Experiment 3: slice decoders, transformer, run comparisons
utils/         Metrics, statistics, CSV and checkpoint I/O, wandb
tests/         Unit tests
```

## Tests

```bash
python -m pytest tests
```

The tests use small synthetic data and need neither MSD nor a GPU.
