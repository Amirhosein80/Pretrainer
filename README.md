# Relational Distillation: DINOv3 → CSPDarknet-small

Clean two-stage pipeline implementing patch-token Gram distillation and
**RKD** (Relational Knowledge Distillation, Park et al., CVPR 2019,
[arXiv:1904.05068](https://arxiv.org/abs/1904.05068)).

A frozen **ConvNeXt-Tiny DINOv3** teacher produces a pooled 768-d CLS embedding
and patch tokens from its stride-16 stage (14×14 at 224px, 16×16 at 256px). A
**CSPDarknet-small** student produces a pooled image embedding and patch tokens
on the same stride-16 grid. Stage 1 matches their *relations* without labels:

```
L = w_gram * (1 - cos(G_student, G_teacher))
  + w_rkd_d * Huber(psi_D_teacher, psi_D_student)
  + w_rkd_a * Huber(psi_A_teacher, psi_A_student)
```

- **Gram loss**: cosine between within-image patch-similarity (Gram) matrices
  `G = normalize(tokens) @ normalize(tokens)ᵀ` of shape `[B, N, N]`.
- **RKD-D**: Huber loss on pairwise CLS distances, each side normalized by its
  own mini-batch mean (as in the official RKD implementation).
- **RKD-A**: Huber loss on all CLS triplet angles (cosines).

All three objectives are dimension-agnostic, so no projector or feature MixUp
is needed. Stage 1 pretrains on the **full official train split** (no
subsampling). Stage 2 is supervised cross-entropy only, with no teacher KD.

An optional **PCA feature loss** adds a supervised-style regression on
SVD/PCA coordinates of the teacher CLS embedding, used as extra pretraining
signal on top of the relational terms. Its PCA transform is refit at the start
of every `trainer.fit()` on training teacher features, then frozen and saved
for the rest of the run.

## Method details

1. **Teacher** — `DINOv3FeatureExtractor` (`models/teacher.py`): frozen
   ConvNeXt-Tiny DINOv3. timm 1.0.31 does not register those weights, so they
   are loaded from timm's public `timm/convnext_tiny.dinov3_lvd1689m` Hub repo
   into `convnext_tiny`. With `@torch.inference_mode()` it returns
   `(cls [B, 768], patch_tokens [B, N, 384])`: the pooled final stage after
   `head.norm` is the CLS, and the **stride-16 stage** supplies patch tokens
   (196 at 224px, 256 at 256px).
2. **Student** — `Student` (`models/student.py`): timm CSPDarknet-small
   (`cs3darknet_s`, ~2.8M params, BatchNorm kept) with `features_only=True`;
   `feats[-1]` (512 ch) is pooled into the image embedding and `feats[-2]`
   (256 ch) provides the patch tokens (196 at 224px, 256 at 256px) — matching
   the teacher's stride-16 grid without any interpolation.
3. **Losses** — `models/losses.py`: Gram (cosine), RKD-D and RKD-A (Huber),
   weighted by `model.w_gram`, `model.w_rkd_d`, `model.w_rkd_a` (the official
   scripts use 1:2 for D:A). `model.gram_mode` selects `cosine` (default) or
   `smooth_l1` on L2-normalized Gram matrices (note: smooth_l1 produces much
   smaller values than cosine — raise `w_gram` accordingly when switching).
   `model.max_triplets` optionally
   caps RKD-A triplet sampling; `null` (default) uses all triplets.
4. **Stage 1** — `KDPretrainModule` (`models/models.py`): frozen teacher targets,
   no labels, AdamW + step-sized warmup/cosine schedule. The teacher is
   stripped from checkpoints.
5. **Stage 2** — `SupervisedModule` (`models/models.py`): supervised CE
   with label smoothing and the shared KD augmentation, dropout,
   layer-wise LR decay / LP-FT, and early stopping. `mode="probe"`
   freezes the backbone for a head-only linear probe.
6. **Evaluation** — `engine/evaluate.py`: linear probe + kNN-20 from the full
   labeled train bank to the official test split, for the student and the raw
   teacher, plus CLS-relation and patch-Gram cosine diagnostics.
7. **PCA feature loss** — `models/pca.py` fits
   `Z = (F - mean) @ V_k` on teacher CLS features (`torch.linalg.svd`, so
   `V_k = Vh[:k].T`) and saves `mean`, `V_k`, singular values and `k`.
   `KDPretrainModule.on_fit_start()` refits it from the datamodule on every
   `trainer.fit()` (saving to the current version's PCA artifact) and installs it as frozen
   buffers; `Z_T` is compared with the student pooled embedding via
   `smooth_l1`, `cosine` or `smooth_l1+cosine` (`alpha` weights the SmoothL1
   term). An optional frozen factor
   `Z_alpha = Z_T diag((lambda_i + eps)^(-alpha/2))` applies damped whitening:
   `whitening_alpha=0` is the plain projection, `1` is full whitening. `k` must
   equal the student pooled dimension, so no student head is added. In the
   shipped configs the ConvNeXt-T teacher (768-d) is projected to `k = 512`,
   exactly the student width. Set `model.pca.enabled: false` to disable the
   branch and keep the plain relational objective.

## Quickstart

```console
uv sync
uv run python pipeline/train.py --config configs/kd_cub.yaml
uv run python pipeline/evaluate.py --config configs/kd_cub.yaml --split test --version v001
uv run python pipeline/finetune.py --config configs/kd_cub.yaml --init distilled --version v001
uv run python pipeline/finetune.py --config configs/kd_cub.yaml --init random --version v001
uv run python pipeline/probe.py --config configs/kd_cub.yaml --version v001
uv run python pipeline/test.py --config configs/kd_cub.yaml --stage finetune --init distilled --version v001
uv run python pipeline/test.py --config configs/kd_cub.yaml --stage probe --version v001
```

Each fresh `train.py` run creates a new version (`v001`, `v002`, ...). Every
log, checkpoint, PCA artifact, config snapshot, and downstream result for that
distillation run lives under the same version folder:

```text
runs/<experiment>/<version>/
├── config.yaml
├── hparams.yaml
└── artifacts/
    ├── pca/pca.pt
    ├── logs/metrics.csv
    ├── checkpoints/{best,last}.ckpt
    ├── finetune/<init>/{checkpoints,logs,results.json,test_metrics.json}
    ├── probe/{checkpoints,logs,test_metrics.json}
    └── knn/eval_<split>.json
```

Downstream scripts ask for a version when `--version` is omitted (in a TTY),
use the latest version with a warning in non-interactive contexts, and fail
with the expected path if no version or checkpoint exists. Resume stage 1 with
`--resume --version vNNN`; it continues from that version's `last.ckpt` and
appends to its `metrics.csv`.

`pipeline/test.py` scores a saved stage-2 checkpoint on the official test
split (full split, deterministic eval transform), without retraining. The
stage-1 student has no supervised head, so its held-out transfer metrics
remain in `pipeline/evaluate.py --split test`.

Any dotted config key can be overridden without editing YAML:

```console
uv run python pipeline/train.py --config configs/kd_dtd.yaml \
    --set model.pca.loss=cosine --set model.pca.alpha=0.7
```

### PCA loss variants

All four shipped configs have PCA enabled. The transform is refit from the
configured `fit_split` at the start of every `trainer.fit()` and saved to
`runs/<experiment>/<version>/artifacts/pca/pca.pt`; no separate fitting step is required. Run the three loss
variants on the same config (only `model.pca.loss` changes):

```console
DATASET=dtd # cub | dtd | flowers102 | cifar100

uv run python pipeline/train.py --config configs/kd_${DATASET}.yaml --set model.pca.loss=smooth_l1
uv run python pipeline/train.py --config configs/kd_${DATASET}.yaml --set model.pca.loss=cosine
uv run python pipeline/train.py --config configs/kd_${DATASET}.yaml --set model.pca.loss=smooth_l1+cosine
```

Whitening is independent of the loss selection and can be swept with `--set`
(the artifact stores the value used at fit time):

```console
uv run python pipeline/train.py --config configs/kd_${DATASET}.yaml \
    --set model.pca.whitening_alpha=1.0
```

The transform is fitted automatically at the start of every `trainer.fit()`
and saved to `runs/<experiment>/<version>/artifacts/pca/pca.pt`; there is no
separate pre-fit step. `k` is `model.pca.k`, stored in the artifact with
`mean`, `V_k` and the singular values, and **must equal the student pooled
dimension (512)**; the KD module refuses to start otherwise, because there is
no student projection head.

## Configuration

- `data` — `dataset` selects `cub`, `dtd`, `flowers102` or `cifar100`; root,
  image size, loaders, SEED augmentation. Stage 1 pretrains on the **full
  official train split**; nothing is subsampled and nothing is removed from
  train for validation. `finetune_per_class` (stage 2 only) caps
  finetune/probe training to a reproducible stratified few-shot subset of the
  full official train split — exactly N images per class (all of them, with a
  warning, if a class has fewer), seeded by `subset_seed` (the draw uses
  `subset_seed + 1` internally). Set it to `null` (or omit it) to finetune on
  the **full official train split** instead.
  `--shots N` on `pipeline/finetune.py` and `pipeline/probe.py` overrides it.
  Stage 2 reuses the same SEED train transform as stage 1. Validation and
  test are never subsampled and never carved out of train: DTD and
  Flowers102 use the official `val` split for validation and the official
  `test` split for testing; CUB-200-2011 and CIFAR-100 have no official
  validation split, so validation is the full official test split
  (`val_is_test: true` in the datamodule and in every result JSON). The
  evaluation bank (kNN / linear probe / PCA fitting) is the full official
  train split with the deterministic eval transform and never contains
  validation or test images. The complete official test split is used for
  final evaluation. CIFAR-100 32×32 images are upscaled to `image_size`
  (224) so the teacher patch grid matches the student token grid.
- `model` — `w_gram`, `w_rkd_d`, `w_rkd_a`, `gram_mode`, `max_triplets`,
  optimizer and frozen teacher settings. The `model.pca` block enables PCA
  feature distillation: `enabled`, `k`, `feature: cls`,
  `fit_split` (`bank`/`train`), `loss`, `alpha`, `w_feature`,
  `whitening_alpha`, `whitening_epsilon`. Set `enabled: false` for the plain
  relational objective.
- `finetune` / `probe` — supervised stage-2 training and its regularization
  controls.
- `trainer` — training controls; the top-level `experiment` selects the run
  directory under `runs/`.
- `diagnostics` — optional train/validation gap warnings.
- `compile` — `enabled` and `backend` for `torch.compile` on the full
  LightningModule. Metric logging stays outside the compiled graph, and
  Inductor's max-autotune GEMM path is disabled on GPUs with fewer than 68 SMs.

## Logged metrics

`runs/<experiment>/<version>/artifacts/logs/metrics.csv` contains exactly one row per epoch:
`epoch`, `learning_rate`, and the relevant `train_*` / `val_*` losses and
accuracies. Stage 1 includes `gram`, `rkd_d`, `rkd_a`, and PCA feature
components; Stage 2 and the probe include `train_acc` / `val_acc`. Rows are
written to disk as soon as
an epoch completes (Lightning `CSVLogger` under the hood), so interrupted or
crashed runs keep the epochs they finished; `--resume` appends to the
existing file without duplicating epochs.

`pipeline/evaluate.py` writes `artifacts/knn/eval_<split>.json` containing:
`dataset`, `val_is_test`, `shots` (`null` — stage 1 uses no few-shot
subset), `probe_full_{student,teacher_raw}`, `knn_full_{student,teacher_raw}`,
`cls_cos`, `patch_gram_cos`, `num_images`.

`pipeline/test.py` writes `artifacts/<stage>/<init>/logs/test_metrics.json`
containing `dataset`, `val_is_test`, `shots`, `num_images`, `test_loss` and
`test_acc`. `pipeline/finetune.py` also writes `results.json` beside it with
the same protocol fields plus `best_val_top1` and `test_top1`. `pipeline/probe.py`
writes `artifacts/probe/test_metrics.json` with `dataset`, `val_is_test`,
`shots` and `probe_top1` (accuracy on the full validation split). Every stage
also records these protocol fields in the version's `config.yaml` snapshot
under a `protocol:` key.

## Package layout

```text
pretrainer/
├── data/       # datasets.py: CUB / DTD / Flowers102 / CIFAR-100 datamodules, SEED transforms
├── engine/     # training.py (trainers, epoch CSV logging) + evaluate.py
├── models/     # models.py (student, teacher, KD + supervised modules), losses.py, pca.py
└── utils/      # config.py + run.py (seeding, versioned run paths)
configs/        # kd_{cub,dtd,flowers102,cifar100}.yaml (PCA enabled by default)
pipeline/       # train.py, evaluate.py, finetune.py, probe.py, test.py
runs/           # versioned experiment outputs (gitignored)
tests/          # pytest suite
```

## Testing

```console
uv run pytest -q
```

## License

MIT — see [LICENSE](LICENSE).
