# ASVspoof2019 LA: a LightCNN countermeasure

A voice anti-spoofing countermeasure (CM) for the Logical Access (LA) partition of
ASVspoof2019, built on the
[PyTorch Project Template](https://github.com/Blinorot/pytorch_project_template). The model
separates genuine speech (*bonafide*) from synthesized or voice-converted speech (*spoof*).

**Result: EER = 7.94% on the LA evaluation set.** The full write-up, including the training
curves and a discussion of what went wrong on the way, is in [REPORT.md](./REPORT.md). The
training logs are public as a
[WandB Report](https://wandb.ai/goodb5464-hse-university/asvspoof2019-lcnn/reports/ASVspoof2019-LA-LightCNN-countermeasure-training-logs--VmlldzoxNzYyMzU2OQ),
drawn from [this run](https://wandb.ai/goodb5464-hse-university/asvspoof2019-lcnn/runs/y2s1lnby),
and the original assignment statement is kept in [assignment.md](./assignment.md).

## Method

### Architecture

LightCNN with Max-Feature-Map (MFM) activations, implemented from scratch following Table 1
of Lavrentyeva et al., *STC Antispoofing Systems for the ASVspoof2019 Challenge*
(arXiv:1904.05576). MFM splits a convolution's output channels in half and takes the
elementwise maximum, so pairs of filters compete and the channel count halves. Dropout(0.75)
sits before the final BatchNorm, as the assignment requires. The model has 10 198 818
parameters, which matches the paper and is a useful check that the layer sequence was
reproduced correctly. See `src/model/lcnn_model.py`.

### Front-end

A single-channel log-power STFT spectrogram with `n_fft=1724` (863 frequency bins), a hop of
130 samples (0.0081 s at 16 kHz) and a Blackman window, truncated to its first 600 frames for
an input of shape `(1, 863, 600)`. The model computes the STFT itself so that it runs on the
GPU; the dataset yields raw waveforms cropped or zero-padded to 78 000 samples
(`src/datasets/asvspoof_dataset.py`).

### Loss

Class-weighted cross-entropy with weights `[1.0, 8.84]` for `[spoof, bonafide]`, where 8.84
is the 22 800 / 2 580 class ratio of the train protocol. Wang and Yamagishi
(arXiv:2103.11326) report that changing only the random seed can move a countermeasure's
performance significantly, so a single run cannot separate a margin-based criterion from
plain cross-entropy; the objective with no extra hyper-parameters was chosen on that basis.
See `src/loss/cross_entropy.py`.

### Metric

Equal Error Rate (EER). It cannot be averaged batch by batch, because the threshold has to be
found over a whole partition at once, so scores are accumulated across the evaluation epoch
and the EER is computed once, in `src/trainer/trainer.py`, using the course-provided
`compute_eer` (vendored into `src/metrics/eer_utils.py`).

## Results

Training recipe: Adam, lr = 3e-4, batch size 16, 6 epochs over the full train partition
(1586 iterations per epoch). StepLR was configured to halve the LR every 10 epochs and
therefore never fired in a 6-epoch run, which held the LR at 3e-4 throughout. Evaluated on
the full dev partition (24 844 utterances) after every epoch.

| Epoch | Train loss | Dev loss | Dev EER, % |
| ----- | ---------- | -------- | ---------- |
| 1 | 0.1092 | 0.1215 | 0.5506 |
| 2 | 0.0182 | 0.0063 | 0.0796 |
| 3 | 0.0237 | 0.0015 | 0.0796 |
| 4 | 0.0047 | 0.0029 | 0.1172 |
| 5 | 0.0049 | 0.0028 | **0.0067** |
| 6 | 0.0017 | 0.0005 | 0.0398 |

The train loss column is the mean over the last 50 iterations of each epoch, which is what
the template reports as its epoch summary. The checkpoint from epoch 5, the best dev EER, was
used for the submission.

| Partition | EER, % |
| --------- | ------ |
| dev | 0.0067 |
| eval | **7.94** |

The dev/eval gap is expected: dev contains the same spoofing attacks (A01 to A06) as train,
while eval contains unseen attacks (A07 to A19). The reference STC system shows the same
pattern, with 0.040% on dev against 4.53% on eval.

## Installation

```bash
git clone https://github.com/grisha253/asvspoof_project.git
cd asvspoof_project
python -m venv project_env
source project_env/bin/activate     # Windows: project_env\Scripts\activate
```

Install PyTorch first, from the CUDA wheel index. Skipping this step is the most expensive
mistake available here: a plain `pip install torch` can resolve to the CPU-only build, which
trains about 33 times slower (measured: 6.79 s/it on an i7-13700K against 0.205 s/it on an
RTX 4080) while looking perfectly healthy in the logs.

```bash
pip install --index-url https://download.pytorch.org/whl/cu130 torch==2.13.0+cu130
pip install -r requirements.txt
```

Verify that the GPU is visible before training anything:

```bash
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
# expected: 2.13.0+cu130 True
# a version ending in '+cpu' means the wrong wheel was installed
```

Pick the CUDA variant matching your driver. On Windows under Anaconda, set
`KMP_DUPLICATE_LIB_OK=TRUE` to avoid the `libiomp5md.dll already initialized` abort.

## Data

Download the [ASVspoof2019 dataset](https://datashare.ed.ac.uk/handle/10283/3336)
([Kaggle mirror](https://www.kaggle.com/datasets/awsaf49/asvpoof-2019-dataset)) and point
`data_root` at the LA root, which must contain:

```
<data_root>/
  ASVspoof2019_LA_cm_protocols/
    ASVspoof2019.LA.cm.train.trn.txt
    ASVspoof2019.LA.cm.dev.trl.txt
  ASVspoof2019_LA_train/flac/*.flac
  ASVspoof2019_LA_dev/flac/*.flac
  ASVspoof2019_LA_eval/flac/*.flac
```

The eval protocol (`ASVspoof2019.LA.cm.eval.trl.txt`) ships with this repository and is read
from the project root. Kaggle mirrors sometimes double-nest the `LA/` folder, so check the
nesting before setting `data_root`.

## Training

```bash
python -u train.py -cn=lcnn \
    data_root=/path/to/LA \
    writer.run_name=my-run \
    dataloader.num_workers=12
```

The defaults of `src/configs/lcnn.yaml` are the recipe that produced the reported result, so
the command above reproduces it: 6 epochs of 1586 iterations at batch size 16. Two settings
are coupled and have to be changed together. `trainer.epoch_len` is the number of iterations
per epoch, and 1586 is one full pass over the train partition at batch size 16, so it has to
be recomputed if the batch size changes. `lr_scheduler.step_size` counts iterations rather
than epochs, so keep it at `10 * epoch_len` for a decay every 10 epochs.

Checkpoints and the resolved config land in `saved/<run_name>/`, and `trainer.monitor`
(`min dev_EER`) selects which epoch is kept as `model_best.pth`. Training refuses to start if
that directory already exists, so give every run its own `writer.run_name`; the reported run
used `lcnn-gpu-3`.

On an RTX 4080 one epoch takes about 7 minutes (5.5 min train and 1.5 min full dev), so the
run above finishes in roughly 45 minutes.

### One-batch overfit test

Worth running before any full run, per the assignment's tip. The training set is limited to a
single batch of 16 utterances and the evaluation set is pointed at those same utterances, so
a correct pipeline drives the loss towards zero within a couple of hundred steps:

```bash
python -u train.py -cn=lcnn data_root=/path/to/LA \
    writer.mode=disabled writer.run_name=one-batch trainer.override=True \
    trainer.epoch_len=1 trainer.n_epochs=200 \
    trainer.monitor=off trainer.save_period=1000 \
    dataloader.batch_size=16 dataloader.num_workers=0 \
    +datasets.train.limit=16 +datasets.train.shuffle_index=true \
    'datasets.dev.protocol_path=${data_root}/ASVspoof2019_LA_cm_protocols/ASVspoof2019.LA.cm.train.trn.txt' \
    'datasets.dev.data_dir=${data_root}/ASVspoof2019_LA_train' \
    +datasets.dev.limit=16 +datasets.dev.shuffle_index=true
```

`trainer.save_period=1000` matters: with `monitor=off` the trainer would otherwise write a
122 MB checkpoint every five epochs, which is 40 of them over this run. `num_workers=0` avoids
respawning loader workers each epoch for 16 utterances. The whole test takes about seven
minutes on an RTX 4080; §3.4 of the report gives the numbers it produced, and the log of that
run is kept as `logs/one-batch.info.log`.

## Inference and submission

```bash
python -u inference.py -cn=inference_lcnn \
    data_root=/path/to/LA \
    dataloader.num_workers=12 \
    dataloader.batch_size=32
```

`inferencer.from_pretrained` defaults to `saved/lcnn-gpu-3/model_best.pth`, the checkpoint
behind the reported score; override it to score a different run. The submission is named
after the university login, as the assignment requires, so pass
`inferencer.submission_path=<your_login>.csv` if you are not the author.

This writes `data/saved/eval_predictions/eval/galitvinenko.csv`, a header-less `key,score`
CSV where `score` is the softmax probability of the *bonafide* class, so a higher score means
more genuine. Rows are flushed as batches complete. All 71 237 eval utterances take about 4
minutes.

Self-check with the course grading script before submitting:

```bash
mkdir students_solutions
cp data/saved/eval_predictions/eval/galitvinenko.csv students_solutions/
python grading.py     # writes grades.csv
```

## Report figures

The report draws its plots from the training logs rather than from WandB screenshots. The
first command downloads a run's history into `logs/*.csv`, the second renders the figures into
`figures/`:

```bash
python scripts/export_wandb_logs.py --run <entity>/<project>/<run_id>
python scripts/make_report_figures.py
```

The final evaluation of the last epoch is logged after the last training step and did not
reach the WandB backend for the reported run, so `export_wandb_logs.py` recovers that one row
from the plain-text log the template writes and marks it in the `source` column of
`dev_metrics.csv`. That log lives in `saved/<run_name>/`, which git ignores along with the
rest of the training artifacts, so the copy for the reported run is kept as
`logs/lcnn-gpu-3.info.log` and is where `--info-log` points by default. Pass
`--info-log saved/<run_name>/info.log` to export a run of your own.

The WandB Report linked at the top of this file is generated the same way, from the run
history rather than by hand:

```bash
pip install wandb-workspaces      # not a training dependency
python scripts/make_wandb_report.py --run-name lcnn-gpu-3
```

Each run of that script creates a new report and prints its URL; it does not overwrite the
previous one.

## Repository layout

```
src/
  model/lcnn_model.py           LCNN + MFM, STFT front-end on GPU
  datasets/asvspoof_dataset.py  protocol parsing, FLAC decoding, fixed-length crop
  loss/cross_entropy.py         class-weighted cross-entropy
  metrics/eer_utils.py          vendored compute_eer
  trainer/trainer.py            per-epoch EER over the whole partition
  trainer/inferencer.py         eval pass and streaming submission CSV
  configs/lcnn.yaml             training config
  configs/inference_lcnn.yaml   inference config
scripts/                        log export, figure rendering and the WandB Report
logs/                           training history as CSV, plus the two run logs the report cites
figures/                        report figures
train.py / inference.py         entry points
grading.py / calculate_eer.py   course-provided scripts
local_run.ipynb                 notebook driver for the reported run, with its output
colab_run.ipynb                 the same pipeline on a Colab GPU
REPORT.md                       the report
assignment.md                   the original assignment statement
```

## References

- Lavrentyeva et al., *STC Antispoofing Systems for the ASVspoof2019 Challenge*,
  arXiv:1904.05576
- Wu et al., *A Light CNN for Deep Face Representation with Noisy Labels*, arXiv:1511.02683
- Wang and Yamagishi, *A Comparative Study on Recent Neural Spoofing Countermeasures for
  Synthetic Speech Detection*, arXiv:2103.11326
