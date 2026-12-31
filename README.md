# Chest CT foundation model benchmark

Code, evaluation splits and results for *Pretraining 2D chest CT encoders with anatomy and abnormality masks*.

[Training code](https://github.com/Kentucky-Open-Science/DALE-CT) · [Model weights](https://huggingface.co/collections/evn13/dale-ct-label-guided-sampling-and-dense-targets-6b20109d6ebb49901c491fdd) · [Scan classification](#volume-level-classification) · [Paired comparisons](results/paired_tests.csv) · [Slice and patch results](results/dense_probes_jmi.csv)

We compare frozen chest CT encoders using the same patient splits and
probe selection procedure. The [`dale-ct` release](https://github.com/Kentucky-Open-Science/chest-ct-foundation-model-benchmark/tree/dale-ct)
contains the code and results for the scan, slice and patch benchmarks.

On December 15 we corrected the preprocessing for COLIPRI-CRM, CT-CLIP,
Merlin and CT-FM and refit their probes with five seeds.
The [previous results](https://github.com/Kentucky-Open-Science/chest-ct-foundation-model-benchmark/tree/dale-ct-jmi-v2)
used the same scan partitions. The 2D results and dense probes are unchanged.

Maintained by Evan W. Damron. Licensed under [Apache 2.0](LICENSE).

## Contents

- `splits/` — the evaluation partitions, as scan identifiers
- `results/` — all reported metrics, as CSV
- `ctbench/` — the evaluation harness
- `configs/` — protocol configurations (embedding extraction, volume-level probes, dense probes, paired tests)
- `tests/` — unit tests and a synthetic end-to-end gate for the harness

## DALE-CT models

We trained five ViT-L/16 encoders from scratch on the CT-RATE training split.
The first three models vary the sampling rules. The last two use the same
sampling rules as DALE-CT-G2 and add auxiliary losses.

| Model | Weights | Use of annotations |
|---|---|---|
| DALE-CT-U | [`evn13/DALE-CT-U`](https://huggingface.co/evn13/DALE-CT-U) | none (unguided crops) |
| DALE-CT-G1 | [`evn13/DALE-CT-G1`](https://huggingface.co/evn13/DALE-CT-G1) | local crops centered on TotalSegmentator anatomy |
| DALE-CT-G2 | [`evn13/DALE-CT-G2`](https://huggingface.co/evn13/DALE-CT-G2) | adds crops centered on ReXGroundingCT abnormalities and oversamples slabs with positive masks |
| DALE-CT-D1 | [`evn13/DALE-CT-D1`](https://huggingface.co/evn13/DALE-CT-D1) | adds dense anatomy supervision (118 TotalSegmentator classes) |
| DALE-CT-D2 | [`evn13/DALE-CT-D2`](https://huggingface.co/evn13/DALE-CT-D2) | adds dense abnormality supervision (ReXGroundingCT classes) |

The weights are encoder-only and load with `timm.create_model("hf-hub:evn13/DALE-CT-D2",
pretrained=True)`; in the harness their keys are `dale_ct_u`, `dale_ct_g1`,
`dale_ct_g2`, `dale_ct_d1` and `dale_ct_d2`.

The tables also list earlier checkpoints, marked "(earlier)": DALE-CT-0,
DALE-CT-1S-v2 and DALE-CT-2S, released with the arXiv version of the paper, and
DALE-CT-0-L, whose weights are not public. They are not among the five models of
the revised paper. Two facts about these runs are not in the arXiv version: the
training run of DALE-CT-1S-v2 read all-zero masks, so it was not effectively
TotalSegmentator-supervised, and none of the earlier runs with an auxiliary
head updated it.

## Splits

`splits/splits.csv` defines every partition used here. Each row assigns one
volume to one role within one experiment:

```csv
volume_id,dataset,experiment,role
train_10001_a_1,ct-rate,ctrate_mil,train
valid_3_a_1,ct-rate,ctrate_mil,test
tst00117,rad-chestct,rad_transfer,test
```

| Experiment | Task | Train | Val | Test |
|---|---|---|---|---|
| `ctrate_mil` | multi-abnormality classification (CT-RATE) | 3,942 | 1,000 | 992 |
| `dense_probe` | ReX / TotalSegmentator coverage | 281 | 47 | 86 |
| `rad_transfer` | external transfer (RAD-ChestCT) | 2,286 | 984 | 360 |

The volume-level results in `results/` and in the revised paper did not use the
`ctrate_mil` validation split. `splits/dale_ct_jmi.csv` (experiment
`ctrate_linear_probe`, same columns) holds the CT-RATE partition that
reproduces them: 4,705 training, 237 validation and 992 test scans. Its test
scans are those of `ctrate_mil`, and its training and validation scans together
are the 4,942 training and validation scans of `ctrate_mil`; only the
validation draw differs. The probe code drew 1,000 patients at random from all
20,000 patients in the CT-RATE training label file (NumPy legacy generator,
seed 42, `np.random.choice` without replacement over patient identifiers in
order of first appearance). The 237 scans of the 4,942 whose patients fall in
that draw form the validation split, and the rest form the training split.
The same partition was used for every model. `ctbench.run_benchmark` makes
this draw itself when the embedding directories hold the 4,942 scans and
`train_label_path` is the full CT-RATE training label file. RAD-ChestCT used
the `rad_transfer` split as given.

The CT-RATE partitions are patient-disjoint. Note that CT-RATE assigns patient
identifiers separately within its train and validation pools, so comparing
`volume_id.split("_")[1]` across the two produces spurious collisions; the
manifests here are derived from the prefixed identifiers and contain no patient
overlap between training and test.

Identifiers are given without file extensions. CT-RATE volumes appear as
`{volume_id}.nii.gz` in the official release; RAD-ChestCT uses `NoteAcc_DEID`.

Only identifiers are distributed here — no images and no labels. Obtain
[CT-RATE](https://huggingface.co/datasets/ibrahimhamamci/CT-RATE) (CC-BY-NC-SA)
and [RAD-ChestCT](https://zenodo.org/records/6406114) (CC-BY) from their
sources under their respective licenses, and set `CTBENCH_DATA_ROOT`
accordingly. The label CSVs the probes read are derived from those downloads
by `ctbench.prepare_labels` (see below).

## Preparing the data

RAD-ChestCT is used as distributed: its Zenodo release is already one `.npz`
per scan, which the loader reads directly.

CT-RATE requires one conversion step. Its NIfTI files do not store Hounsfield
units — each volume carries its own `RescaleSlope` and `RescaleIntercept` in the
metadata CSV, and the NIfTI headers leave the corresponding fields unset. The
intercept is not constant across the corpus, so the metadata is required rather
than optional.

```bash
python -m ctbench.prepare_ctrate \
    --raw-root $CTBENCH_DATA_ROOT/CT-RATE/dataset/train_valid \
    --metadata $CTBENCH_DATA_ROOT/CT-RATE/dataset/metadata/validation_metadata.csv \
    --out-dir  $CTBENCH_DATA_ROOT/CT-RATE_valid_hu \
    --manifest splits/splits.csv --experiment ctrate_mil
```

Repeat with `train_metadata.csv` and an output of `CT-RATE_train_hu`. The
conversion applies the per-volume rescale, transposes to `(Z, H, W)`, and stores
float16, with no clipping, resampling, or reorientation; model-specific
preprocessing happens later inside each backbone's extractor. Passing
`--manifest` restricts the conversion to the volumes the benchmark actually
evaluates. Writes are atomic and existing outputs are validated and skipped, so
an interrupted run resumes cheaply.

Both sources are read by file name, which keeps re-runs cheap: adding a model or
resuming an interrupted extraction touches only the volumes still outstanding. A
sharded-tar reader is retained for the CT-RATE training split under
`ctrate_train_webdataset`, but it is not the default — that pipeline decodes
before applying the manifest filter, so a resumed run re-reads every volume it
has already processed.

### Inputs for the four 3D volume classifiers

Keep the CT-RATE training and validation metadata CSVs in
`$CTBENCH_DATA_ROOT/CT-RATE/dataset/metadata/` after conversion.
The extractor reads `ZSpacing`, `XYSpacing` and `PatientPosition` for each
volume. The stored axes are SLP for head-first scans and ILP for feet-first
scans. The RAD-ChestCT `.npz` files use IPL axes and 0.8 mm isotropic spacing.
Each letter gives the anatomical direction of increasing indices along one
array axis. Spacings and sizes below follow the listed axis order.

| Model | Axes | Spacing (mm) | HU window and output range | Input grid |
|---|---|---|---|---|
| COLIPRI-CRM | RAS | 2 × 2 × 2 | [−1000, 1000] to [−1, 1] | 192 × 192 × 192 |
| CT-CLIP | SLP | 1.5 × 0.75 × 0.75 | [−1000, 1000] to [−1, 1] | 240 × 480 × 480 |
| Merlin | RAS | 1.5 × 1.5 × 3 | [−1000, 1000] to [0, 1] | 224 × 224 × 160 |
| CT-FM | SPL | 3 × 1 × 1 | [−1024, 2048] to [0, 1] | 24 × 128 × 128 per window |

The extractor resamples each scan and centers it by cropping or padding for
the first three models. For CT-CLIP we put all scans in head-first order,
including feet-first CT-RATE and all RAD-ChestCT scans. CT-FM crops to the
bounding box of voxels above 0 HU before scaling. It keeps every window at
62.5% overlap.

## Preparing the labels

The probes read three label CSVs under `CTBENCH_DATA_ROOT`, none distributed
here. `ctbench.prepare_labels` builds all three from the official downloads:

```bash
python -m ctbench.prepare_labels \
    --ctrate-labels-dir $CTBENCH_DATA_ROOT/CT-RATE/dataset/multi_abnormality_labels \
    --rad-labels-dir    $CTBENCH_DATA_ROOT/RAD-ChestCT
```

CT-RATE's `train_predicted_labels.csv` and `valid_predicted_labels.csv` are
copied unchanged from the official `multi_abnormality_labels` directory.
`RAD-ChestCT/rad_labels.csv` is derived from the Zenodo release's
`img{train,valid,test}_Abnormality_and_Location_Labels.csv`: each of the 16
classes shared with CT-RATE is the union of one or more RAD-ChestCT
abnormalities over all location columns (the mapping is in
`ctbench/prepare_labels.py` and reproduces the paper's label file exactly).

## Results

All metrics are computed on the splits above, with frozen encoders. Full tables
are in `results/`; the volume-level tables include 95% bootstrap confidence
intervals.

### Volume-level classification

Linear multiple-instance probes over per-volume token bags.

| Model | CT-RATE AUROC | CT-RATE AUPRC | RAD direct-transfer AUROC | RAD refit-probe AUROC |
|---|---|---|---|---|
| COLIPRI-CRM | 0.8725 | 0.6273 | 0.7817 | 0.8206 |
| DALE-CT-2S (earlier) | 0.8247 | 0.5312 | 0.6252 | 0.7389 |
| Curia-2 | 0.8184 | 0.5450 | 0.6545 | 0.7763 |
| DALE-CT-D1 | 0.8182 | 0.5262 | 0.6017 | 0.7507 |
| DALE-CT-0-L (earlier) | 0.8156 | 0.5206 | 0.6281 | 0.7572 |
| DALE-CT-D2 | 0.8152 | 0.5339 | 0.6000 | 0.7440 |
| DALE-CT-G1 | 0.8137 | 0.5148 | 0.6106 | 0.7392 |
| Tangerine | 0.8136 | 0.5189 | 0.6851 | 0.7825 |
| DALE-CT-1S-v2 (earlier) | 0.8098 | 0.5074 | 0.6284 | 0.7334 |
| Curia | 0.8094 | 0.5220 | 0.6296 | 0.7712 |
| TAP-CT-B (2.5D) | 0.8091 | 0.5140 | 0.6312 | 0.7531 |
| DALE-CT-0 (earlier) | 0.8057 | 0.5112 | 0.5946 | 0.7477 |
| DALE-CT-G2 | 0.8043 | 0.5028 | 0.5860 | 0.7472 |
| DALE-CT-U | 0.7970 | 0.4971 | 0.6088 | 0.7285 |
| Finetuned DINOv2 | 0.7953 | 0.4902 | 0.6252 | 0.7550 |
| TAP-CT-B (3D) | 0.7884 | 0.4893 | 0.6348 | 0.7320 |
| Merlin | 0.7855 | 0.4719 | 0.6910 | 0.7395 |
| CT-FM | 0.7850 | 0.4757 | 0.6809 | 0.7074 |
| TAP-CT-B (2D) | 0.7719 | 0.4623 | 0.6098 | 0.7450 |
| CT-CLIP | 0.6296 | 0.2739 | 0.5393 | 0.5858 |

The table reports macro averages on 992 CT-RATE and 360 RAD-ChestCT test
scans. We selected the pooling method and learning rate on validation data
and fit each selected configuration with five probe seeds. CT-RATE results
use seed 0. RAD-ChestCT results average the five seeds. Direct transfer
(`rad_frozen`) applies the CT-RATE probe unchanged. For `rad_retrained` we
selected and fit a new probe on RAD-ChestCT with the encoder frozen.

Per-class AUROC is in `results/*_per_class.csv`. For CT-RATE there are two
files: `ctrate_per_class.csv` holds probe seed 0, like `ctrate_indomain.csv`,
and `ctrate_per_class_seed_mean.csv` holds the mean over probe seeds, as in the
per-class appendix table of the revised paper. The RAD-ChestCT per-class files hold
seed means. `python -m ctbench.export_results` writes a model's rows and
columns into all of these tables from the outputs of `ctbench.run_benchmark`.

### Paired comparisons

`results/paired_tests.csv` holds the paired comparisons reported in the revised
paper, in each of the three settings (CT-RATE, RAD-ChestCT direct transfer,
RAD-ChestCT refit probe) and for macro AUROC and AUPRC. Both models of
a pair are scored on the same 2,000 bootstrap resamples of the test scans (the
resamples behind the CIs above), and the difference is computed within each
resample. The file gives the difference, its 95% percentile interval and a
two-sided p-value: twice the smaller of the fractions of resampled differences
at or below zero and above zero, with a resolution of 0.001 (a value of 0.000
means p < 0.001). Fifteen comparisons were planned per setting and are
Holm-corrected together within each setting and metric (`family` `planned`).
Two were added after the planned results were seen (DALE-CT-D1 minus
DALE-CT-G1, DALE-CT-D2 minus DALE-CT-G2) and count as significant only when
p < 0.05/17 (`family` `added`; `p_adjusted` is the Bonferroni value).

### Dense localization (earlier protocol)

The earlier dense results retain the original token grids and preprocessing.
The revised 3D inputs above apply only to volume classification.

Linear probes on spatially-resolved features, predicting ReXGroundingCT finding
masks (14 classes) and TotalSegmentator organ coverage (118 classes). Reported
as macro AUROC on the held-out scans; see `results/dense_probes.csv` for AUPRC
and probe selection details.

| Model | Features probed | ReX | TotalSegmentator |
|---|---|---|---|
| Curia-2 | 2D patch tokens | 0.9456 | 0.9861 |
| Curia | 2D patch tokens | 0.9435 | 0.9849 |
| TAP-CT-B (2.5D) | chunked volumetric tokens | 0.9257 | 0.9781 |
| TAP-CT-B (2D) | 2D patch tokens | 0.9283 | 0.9777 |
| TAP-CT-B (3D) | chunked volumetric tokens | 0.9018 | 0.9647 |
| Finetuned DINOv2 | 2D patch tokens | 0.9473 | 0.9644 |
| DALE-CT-2S (earlier) | 2D patch tokens | 0.9120 | 0.9632 |
| DALE-CT-0-L (earlier) | 2D patch tokens | 0.9247 | 0.9607 |
| DALE-CT-0 (earlier) | 2D patch tokens | 0.8926 | 0.9546 |
| Tangerine | volumetric tokens | 0.9164 | 0.9167 |
| CT-FM | sliding-window tokens | 0.7531 | 0.9121 |
| COLIPRI-CRM | volumetric tokens | 0.9536 | 0.8850 |
| DALE-CT-1S-v2 (earlier) | 2D patch tokens | 0.8733 | 0.8704 |
| CT-CLIP | volumetric tokens | 0.5230 | 0.5137 |

Labels are computed against each model's own token geometry rather than a
shared grid, so every row is spatially aligned by construction: organ coverage
is pooled onto the 24³ token grid for volumetric transformers, computed per
window for sliding-window encoders, and onto the 2D patch grid for slice
encoders. TAP-CT's 2.5D and 3D variants process fixed-depth chunks, so their
labels pool over each token's chunk footprint (per-slice 14×14 for 2.5D; four
slices by 28×28 for 3D), and Tangerine's cover its 16³ grid over the resampled
volume.

These results use the dense protocol described under Usage. The revised paper
probes the five DALE-CT models and Finetuned DINOv2 under a revised protocol,
reported separately below.

### Dense probes in the revised paper

`results/dense_probes_jmi.csv` holds the slice-level (`cls`) and patch-level
(`patch`) probes of the revised paper on the same 414 annotated scans (test split:
86 scans from 77 patients). The protocol differs from that of
`results/dense_probes.csv`, so the two files are not comparable:

- Slice-level probes are one-vs-rest L2-regularized logistic regressions on
  standardized `[CLS]` features, with the penalty chosen from 15 values (1e-6 to
  10) by five-fold patient-grouped cross-validation on the training and
  validation splits, refit with L-BFGS.
- Patch-level probes are linear layers on standardized patch tokens of every
  fourth slice, trained with AdamW for 12 epochs at batch size 4,096, with the
  learning rate (1e-5 to 3e-2) and epoch selected by validation macro AUPRC.
- Labels: 14 ReXGroundingCT classes (binary) and 117 TotalSegmentator classes
  (coverage fractions for training); every probe is scored on presence. A class
  is scored when the test split holds at least five patients with it and one
  negative, for every model: 8 ReX classes, 92 TotalSegmentator classes at the
  slice level and 91 at the patch level.
- CIs come from 2,000 bootstrap resamples of the 77 test patients (all rows of a
  drawn patient enter together; the same resamples for every model). Resamples
  in which a scored class has no positive or no negative row are left out
  (`n_resamples` gives the number kept).

| Model | ReX slice AUROC | ReX slice AUPRC | ReX patch AUROC | ReX patch AUPRC | TS slice AUROC | TS slice AUPRC | TS patch AUROC | TS patch AUPRC |
|---|---|---|---|---|---|---|---|---|
| Finetuned DINOv2 | 0.7423 | 0.0959 | 0.9292 | 0.0784 | 0.9633 | 0.8882 | 0.9959 | 0.7760 |
| DALE-CT-U | 0.7918 | 0.1148 | 0.9313 | 0.0445 | 0.9726 | 0.9237 | 0.9903 | 0.6305 |
| DALE-CT-G1 | 0.8158 | 0.1493 | 0.9389 | 0.0535 | 0.9750 | 0.9292 | 0.9892 | 0.6487 |
| DALE-CT-G2 | 0.8263 | 0.1383 | 0.9358 | 0.0498 | 0.9738 | 0.9235 | 0.9908 | 0.6208 |
| DALE-CT-D1 | 0.8316 | 0.1494 | 0.9535 | 0.0611 | 0.9757 | 0.9399 | 0.9957 | 0.7837 |
| DALE-CT-D2 | 0.8286 | 0.1578 | 0.9422 | 0.0838 | 0.9789 | 0.9416 | 0.9955 | 0.7947 |

`results/dense_probes_jmi_paired.csv` gives the paired differences between
consecutive DALE-CT models on the same patient resamples, with p-values
Holm-corrected over the four differences of each column and metric, and the
per-class differences between DALE-CT-D2 and DALE-CT-D1 for the ReX patch probe.
The per-class rows have empty p-value cells by design: the paper reports
intervals only for them.

These probes are not fitted by the code in this repository. They are fitted in
the [DALE-CT training repository](https://github.com/Kentucky-Open-Science/DALE-CT)
(`scripts/run_model_comparison_probes.py` with `configs/dense_probes.yaml`,
protocol `dense_v5`), and `scripts/export_dense_scores.py` there writes the
per-row test scores that the bootstrap here consumes (see Paired tests).

## Pretraining data and domain status

Whether an evaluation is in-domain depends on what each encoder was pretrained
on, so the benchmark records provenance per model rather than labeling the
splits globally. Several encoders were pretrained on the CT-RATE training
split itself; for those, `ctrate_mil` and `dense_probe` are in-domain
evaluations, and for Tangerine in particular the probe-training volumes were
seen during pretraining (the evaluation volumes come from the held-out
validation pool). No model in the benchmark saw RAD-ChestCT during
pretraining, which makes `rad_transfer` a clean external test across the
board.

| Model | Pretraining corpus | CT-RATE in pretraining |
|---|---|---|
| COLIPRI-CRM | CT-RATE train (volumes + reports) | yes |
| CT-CLIP | CT-RATE train (volumes + reports) | yes |
| DALE-CT family | CT-RATE train | yes |
| Finetuned DINOv2 | LVD-142M, then CT-RATE train | yes |
| Tangerine | 98,588 chest CTs across 28 sources; 47% is the CT-RATE train split, plus NLST and the SUMMIT screening cohort | yes (train split only) |
| TAP-CT-B (2D/2.5D/3D) | 104,405 CTs from 19,995 oncological patients, in-house (NKI) | no |
| Curia / Curia-2 | 150,000 exams (~72% CT, 28% MR, head-to-toe) from Centre d'Imagerie du Nord, Paris; the two versions share the corpus and differ in recipe | no |
| Merlin | 25,494 abdominal CTs with reports and EHR codes (Stanford) | no |
| CT-FM | 148,000 CTs, mixed anatomy | no |
| RAD-DINO | ~838k chest radiographs (2D) | no |
| DINOv3 | LVD natural images | no |

Sources: each model's paper or model card; McConnell et al. state the CT-RATE
train/validation handling for Tangerine explicitly, and the Curia-2 report
states its pretraining set is shared with Curia.

## Model coverage

Encoders expose different structure, and the benchmark records what each one
supports rather than leaving results blank.

| Features exposed | Volume-level probe | Dense probe |
|---|---|---|
| per-slice CLS and 2D patch tokens | yes | yes, slice and patch level |
| volumetric or sliding-window token grid | yes | yes, token level |
| single pooled volume embedding | yes | not applicable |

Merlin returns one pooled embedding per volume with no token grid, so dense
probing is not defined for it. Volumetric encoders have no per-slice summary
token, so the slice-level probe applies only to slice-based models.

## Installation

```bash
git clone https://github.com/Kentucky-Open-Science/chest-ct-foundation-model-benchmark
cd chest-ct-foundation-model-benchmark
python -m pip install -r requirements.txt torch==2.9.1 torchvision==0.24.1 monai==1.6.2
```

The CPU tests use these versions on Python 3.12. MONAI 1.6.2 uses
`torch.jit.interface`, which is unavailable in PyTorch 2.16.0. See
`requirements.txt` for the model-specific packages installed separately.

Set the paths with these environment variables.

| Variable | Default | Contents |
|---|---|---|
| `CTBENCH_DATA_ROOT` | `./data` | CT-RATE and RAD-ChestCT volumes and label files |
| `CTBENCH_MODEL_ROOT` | `./benchmark_models` | third-party backbone weights |
| `CTBENCH_CHECKPOINT_ROOT` | `./checkpoints` | local checkpoints |
| `CTBENCH_FEATURES_ROOT` | `./embeddings` | extracted embeddings |
| `CTBENCH_OUTPUT_ROOT` | `./outputs` | probe results |

## Usage

The example below runs all three volume evaluations for COLIPRI-CRM.
Use the same steps with `ct_clip`, `merlin`, `ct_fm` or another model key.
The four 3D models use `benchmark_3d_native/` under `CTBENCH_FEATURES_ROOT`
so extraction skips only embeddings made with the revised preprocessing.
Use a fresh `CTBENCH_OUTPUT_ROOT` for probe fits and predictions.

```bash
set -e
export CTBENCH_OUTPUT_ROOT=./outputs/dale-ct
model=colipri
for split in ctrate_train ctrate_valid rad; do
    python -m ctbench.embed --config configs/benchmark_embeddings.yaml \
        --model_key "$model" --split "$split" --manifest splits/splits.csv
done

config=configs/error_bars.yaml
for task in ctrate rad_retrained; do
    python -m ctbench.run_benchmark --config "$config" \
        --mode select --task "$task" --model "$model"
    for seed in 0 1 2 3 4; do
        python -m ctbench.run_benchmark --config "$config" \
            --mode variance --task "$task" --model "$model" --seed "$seed"
    done
done
for seed in 0 1 2 3 4; do
    python -m ctbench.run_benchmark --config "$config" \
        --mode frozen --model "$model" --seed "$seed"
done
python -m ctbench.run_benchmark --config "$config" --mode aggregate
python -m ctbench.export_results --aggregate "$CTBENCH_OUTPUT_ROOT/error_bars/aggregate" \
    --per-run "$CTBENCH_OUTPUT_ROOT/error_bars/per_run" --models colipri=COLIPRI-CRM --check
```

For other models replace `colipri=COLIPRI-CRM` with the corresponding
key and table name, such as `ct_clip=CT-CLIP`, `merlin=Merlin` or `ct_fm=CT-FM`.

Dense evaluation runs on the 414 ReXGroundingCT-annotated validation scans and
needs its ground truth generated once, then per-model embeddings, then probes:

```bash
# token-level ground truth + the annotated-volume list (writes
# $CTBENCH_OUTPUT_ROOT/dense_groundtruth; needs ReXGroundingCT +
# TotalSegmentator masks, see --help for the input paths)
python -m ctbench.dense.groundtruth_2d

# dense embeddings: 2D slice encoders / volumetric encoders
python -m ctbench.dense.extract_2d --config configs/dense_extract_2d.yaml \
    --model_key dale_ct_2s
python -m ctbench.dense.extract_3d --model_key colipri \
    --config configs/benchmark_embeddings.yaml \
    --manifest $CTBENCH_OUTPUT_ROOT/dense_groundtruth/volume_names.json \
    --hu_dir $CTBENCH_DATA_ROOT/CT-RATE_valid_hu \
    --out_root $CTBENCH_FEATURES_ROOT/dense_3d

# dense probes (one config per model group; see configs/)
python -m ctbench.dense.probe --config configs/dense_probe_2d_ts.yaml
python -m ctbench.dense.probe --config configs/dense_probe_colipri_ts.yaml
```

Volume-level protocol: a grid over six learning rates and three pooling schemes
(average, maximum, learned attention), a linear layer over the label set, probe
selection by validation AUPRC, per-class F1-maximizing thresholds fit on the
validation split, and 2,000-resample bootstrap confidence intervals. Resample
indices are fixed per task and shared across models, so paired comparisons
remain valid.

Dense protocol (`results/dense_probes.csv`): a linear layer on frozen tokens,
trained for 15,000 steps with SGD, learning rate selected from a four-point grid
by validation AUPRC. The revised protocol is described under Results.

## Paired tests

The scan-level paired bootstrap reads the per-run predictions that
`run_benchmark` writes (`<model>_<setting>_seed<s>.npz`) and runs the
comparisons listed in `configs/paired_tests.yaml`:

```bash
python -m ctbench.paired_tests --config configs/paired_tests.yaml \
    --out-json $CTBENCH_OUTPUT_ROOT/paired_tests.json --out-csv results/paired_tests.csv \
    --workers 16
```

The full run (2,000 resamples, all comparisons in three settings) takes about
80 minutes on one core; `--workers` spreads the resamples over processes.

The estimand is probe seed 0 on CT-RATE and the mean over probe seeds on
RAD-ChestCT, computed within each resample. The functions (`paired_bootstrap`,
`holm`, `p_two_sided`) can also be called directly on arrays of labels and
scores.

The patient-level bootstrap of the dense probes takes the per-row test scores
written by `scripts/export_dense_scores.py` in the DALE-CT training repository:
`<scores_dir>/<task>_<probe>/<model>.npz`, with `scores` (float32, rows by
classes), `labels` (bool), `patient` (one string per row) and `classes`; the
Finetuned DINOv2 file is `dinov2_finetuned.npz`. The settings are in
`configs/dense_bootstrap.yaml`:

```bash
# in the DALE-CT training repository, after run_model_comparison_probes.py
python scripts/export_dense_scores.py --config configs/dense_probes.yaml \
    --out-root <probe_out_root> --scores-dir <scores_dir>
# here, once per column (rex_cls, rex_patch, totalseg_cls, totalseg_patch)
python -m ctbench.dense.patient_bootstrap --config configs/dense_bootstrap.yaml \
    --column rex_patch --scores <scores_dir>/rex_patch --save-dist rex_patch_dist.npz \
    --out-json rex_patch.json
python -m ctbench.dense.patient_bootstrap --config configs/dense_bootstrap.yaml \
    --tables rex_cls.json rex_patch.json totalseg_cls.json totalseg_patch.json \
    --out-dir results
```

Per-class AP and ROC AUC of each resample are computed exactly, as
scikit-learn defines them with every row weighted by its patient's multiplicity,
so each class is sorted once per model. `--from-dist` summarizes saved per-class
distributions without rescoring.

## Testing

The unit tests run on CPU with synthetic data in a few seconds:

```bash
python -m pytest tests/
```

`tests/smoke_synthetic.py` runs the volume-level chain (select, variance,
frozen transfer, bootstrap aggregate) and both dense probes end-to-end on
synthetic embedding bags with a planted linear signal — no datasets or model
weights required, a few minutes on CPU or GPU:

```bash
python tests/smoke_synthetic.py
```

## Adding a model

`ctbench/backbones/loader.py` is the entry point. It absorbs each encoder's
input contract — Hounsfield windowing, resampling, cropping and padding,
foreground selection, and token flattening — behind one interface.

Register a loader that returns the model together with its specification, and
provide an extraction function that emits either a per-slice CLS bag or a token
grid. Everything downstream is model-agnostic. Dense evaluation additionally
requires labels at the new model's token geometry; `ctbench/dense/` contains
generators for slice, volumetric, and sliding-window layouts.

## Citation

The following citation refers to the earlier [arXiv preprint](https://arxiv.org/abs/2606.07775).

```bibtex
@article{damron2026dalect,
  title  = {DALE-CT: Depth-Aware 2D Slice Encoders Learn an Anatomical
            World Model of Chest CT},
  author = {Damron, Evan W. and Gokmen, Mahmut S. and Klusty, Mitchell A. and
            Leach, Caroline N. and Collier, Emily B. and Bumgardner, V. K. Cody},
  journal = {arXiv preprint arXiv:2606.07775},
  year   = {2026}
}
```

Repository metadata for citation is in `CITATION.cff`.
