# Voice anti-spoofing on ASVspoof2019 LA: a LightCNN countermeasure

**Author:** Grigorij Litvinenko, galitvinenko@edu.hse.ru

## 1. Introduction

Automatic speaker verification (ASV) decides whether a recording belongs to a claimed
speaker, and it is used in practice as an authentication factor. Text-to-speech and voice
conversion systems have improved to the point where their output can pass such a check,
which turns the quality of generative speech models into a security problem. A
countermeasure, or CM, is the defence: a separate classifier placed in front of the ASV
system that decides whether a recording is genuine human speech (*bonafide*) or was
produced by a machine (*spoof*).

The mini-course covered deep learning for audio, and this final assignment applies it to
deepfake detection. The task is to train a CM on the logical access (LA) partition of the
ASVspoof2019 dataset [4] and to report the equal error rate on its evaluation part. The
logical access condition covers attacks injected directly into the verification pipeline,
with no loudspeaker or microphone in the path, so any artefact a detector can exploit comes
from the synthesis algorithm itself.

What makes the LA partition harder than a standard two-class problem is the way it is
split. Its training and development parts contain six attack algorithms, and its evaluation
part contains thirteen different ones. A model is therefore graded on generative systems it
has never encountered, and a detector that merely memorises the fingerprints of the six
training attacks will score well during training and fail at evaluation time. This report
describes a LightCNN countermeasure with an STFT front-end that reaches an EER of 7.94% on
the evaluation partition, and it documents where the setup falls short of the published
results.

## 2. Task and methodology

### 2.1 Data

The LA partition splits into three disjoint sets of utterances, each accompanied by a
protocol file that lists the utterance key, the attack identifier and the label.

| Partition | Utterances | Bonafide | Spoof | Attacks |
| --------- | ---------- | -------- | ----- | ------- |
| train | 25 380 | 2 580 | 22 800 | A01 to A06 |
| dev | 24 844 | 2 548 | 22 296 | A01 to A06 |
| eval | 71 237 | 7 355 | 63 882 | A07 to A19 |

Two properties of this table drive the decisions described below. Spoof utterances
outnumber bonafide ones by roughly nine to one, so an untreated objective can reach 90%
accuracy by answering "spoof" every time. And because train and dev share the same six
attacks while eval uses thirteen others, the development set measures how well the model has
learned the attacks it was trained on, which is a weak predictor of how it will generalise.

### 2.2 Metric

A countermeasure outputs a single score per utterance, higher for bonafide. Turning that
score into a decision requires a threshold, and the two error types trade off against each
other as the threshold moves: raising it rejects more genuine speakers (a higher false
rejection rate) while letting fewer attacks through (a lower false acceptance rate). The
equal error rate is the value where the two rates coincide, so it summarises the quality of
the score ranking without committing to an operating point.

The consequence for implementation is that EER cannot be computed batch by batch and then
averaged, since each batch would get its own threshold. The scores and labels of a whole
partition have to be collected first, and the threshold search runs once over the complete
set. The trainer in this project accumulates scores across an evaluation epoch and calls the
`compute_eer` function provided with the assignment, vendored into
`src/metrics/eer_utils.py`, at the end of the pass.

### 2.3 The LightCNN architecture

LightCNN was introduced by Wu et al. [2] for face recognition, and its distinguishing
element is the Max-Feature-Map (MFM) activation. Instead of applying a pointwise
nonlinearity, MFM splits a convolution's output channels into two halves and takes the
elementwise maximum. This halves the channel count and lets pairs of filters compete: for
every spatial position, only the filter that responded more strongly survives. The
activation carries no threshold parameter, produces a sparse gradient, and behaves as a
learned feature selector instead of a fixed squashing function.

Lavrentyeva et al. [1] adapted the architecture to anti-spoofing, where their FFT-based
LightCNN was the strongest of the single systems they submitted for the LA scenario. This
project follows the layer sequence of Table 1 of that paper.

| Stage | Layers | Output |
| ----- | ------ | ------ |
| input | log-power STFT | 1 x 863 x 600 |
| 1 | Conv 5x5 + MFM, MaxPool 2x2 | 32 x 431 x 300 |
| 2 | Conv 1x1 + MFM, BatchNorm, Conv 3x3 + MFM, MaxPool 2x2, BatchNorm | 48 x 215 x 150 |
| 3 | Conv 1x1 + MFM, BatchNorm, Conv 3x3 + MFM, MaxPool 2x2 | 64 x 107 x 75 |
| 4 | Conv 1x1 + MFM, BatchNorm, Conv 3x3 + MFM, BatchNorm | 32 x 107 x 75 |
| 5 | Conv 1x1 + MFM, BatchNorm, Conv 3x3 + MFM, MaxPool 2x2 | 32 x 53 x 37 |
| head | Linear 62752 to 160, MFM, Dropout 0.75, BatchNorm, Linear 80 to 2 | 2 |

Convolution weights use Kaiming normal initialisation. The dropout layer sits before the
final batch normalisation, as the assignment requires. The resulting model has 10 198 818
parameters, matching the count reported in the paper, which served as a cheap check that the
layer sequence had been reproduced and not merely approximated.

## 3. Experimental setup

### 3.1 Front-end

The input is a single-channel log-power spectrogram. Following the FFT front-end of
Lavrentyeva et al., the STFT uses 863 frequency bins, which fixes the window length at 1724
samples, a hop of 130 samples (0.0081 s at 16 kHz) and a Blackman window. The spectrogram is
truncated to its first 600 frames, giving a fixed input of 1 x 863 x 600.

Because the back end ends in a fully connected layer, the input size cannot vary, so the
dataset returns waveforms of exactly 78 000 samples (4.875 s). Longer recordings are cut and
shorter ones are zero-padded on the right. Repeat-padding, which the literature on
fixed-input CM systems tends to prefer, would avoid the silent tail that zero-padding leaves
on short utterances, and this is one of the clearest places where the present setup deviates
from the recipe it follows.

The model computes the STFT itself instead of receiving spectrograms from the dataset, so the
transform executes on the GPU and the data loader workers only decode FLAC and copy raw
waveforms. Twelve workers were enough to keep the GPU fed.

### 3.2 Objective

The loss is cross-entropy weighted by class, with weights 1.0 for spoof and 8.84 for
bonafide. The second weight is the ratio 22 800 / 2 580 of the training protocol, which makes
the two classes contribute equally to the expected loss and removes the incentive to answer
"spoof" unconditionally.

The assignment asks whether A-Softmax or plain cross-entropy is the better choice here.
Angular margin softmax was one of the elements STC investigated, but the comparative study of
Wang and Yamagishi [3] complicates any single-run comparison of training criteria: they
report that the same model can perform significantly differently when only the random seed
changes, and they recommend multiple training-evaluation rounds before drawing conclusions
about a criterion. With a budget of one run, that argument favours the objective with no
extra hyper-parameters to tune, so cross-entropy was used. It also keeps the score
definition simple, namely the softmax probability of the bonafide class. Worth noting for
future work: the best single model in their study combined average pooling over
varied-length input with a hyper-parameter-free loss and reached 1.92% EER, and neither
technique is used here.

### 3.3 Optimisation

| Setting | Value |
| ------- | ----- |
| optimiser | Adam, betas 0.9 and 0.999, eps 1e-8 |
| learning rate | 3e-4 |
| batch size | 16 |
| iterations per epoch | 1586 (one full pass over train) |
| epochs | 6 (9516 iterations) |
| scheduler | StepLR, gamma 0.5, step 15 860 iterations |
| seed | 1 |
| model selection | lowest dev EER |

The scheduler was configured to halve the learning rate every ten epochs, and since the run
lasted six, it never fired. The exported history confirms this: the logged learning rate
holds at 3e-4 across all 192 logging points. The run is effectively a constant learning rate
schedule, and the scheduler entry in the config is inert.

Training ran on one RTX 4080 at about 0.205 s per iteration. An epoch took roughly seven
minutes, five and a half for the training pass and one and a half for a full evaluation over
all 24 844 dev utterances, so the whole run finished in 45 minutes. Inference over the 71 237
eval utterances took a further four minutes and streamed its predictions to CSV as batches
completed.

### 3.4 Pipeline validation

Before the reported run, the recorded run history contains short runs on 64-utterance
subsets of train and dev with logging disabled, used to confirm that protocol parsing, FLAC
decoding, the forward pass and the EER computation worked end to end. A 30-iteration smoke
run produced a loss of 1.33 and a dev EER of 35.67%, which is near chance and confirms only
that the pipeline executes.

The stricter check the assignment recommends is the one-batch overfit test: hold the training
data to a single fixed batch, evaluate on those same utterances, and require the loss to
approach zero. This test was not used to gate the reported run. It was performed afterwards,
on the same code, and is reported here for completeness rather than presented as a check that
preceded training. The training set was limited to 16 utterances and the evaluation set was
pointed at the same 16, which the seeded shuffle of the template makes reproducible; the
resulting batch holds 15 spoof and 1 bonafide utterance, in line with the class ratio of the
partition. The run lasted 200 steps with the reported hyper-parameters.

| Step | Loss on the batch, eval mode | EER on the batch, % | Accuracy |
| ---- | ---------------------------- | ------------------- | -------- |
| 1 | 468.02 | 100.0 | 0.9375 |
| 10 | 3.27 | 0.0 | 0.9375 |
| 20 | 0.108 | 0.0 | 1.0 |
| 100 | 0.299 | 0.0 | 1.0 |
| 200 | 0.088 | 0.0 | 1.0 |

The model fits the batch: the loss falls by more than three orders of magnitude, the EER
reaches zero at step 10 and stays there for 191 of the 200 steps, and every utterance is
classified correctly from step 17 onwards. Two caveats keep this from being stronger evidence
than it is. With 15 spoof against 1 bonafide, accuracy on the batch is a weak signal, since
answering "spoof" unconditionally already scores 0.9375, which is exactly what the first
steps show; the informative quantities are the loss and the ranking behind the EER. And the
training loss over the same steps does not fall towards zero at all, oscillating between 0.16
and 1.35 with a mean of 0.29 over the last fifty steps, because it is measured with dropout
at 0.75 active while the numbers in the table are measured with dropout disabled. The full
log is kept in `logs/one-batch.info.log`.

## 4. Results

The complete history of the reported run is public as a WandB Report, at
<https://wandb.ai/goodb5464-hse-university/asvspoof2019-lcnn/reports/ASVspoof2019-LA-LightCNN-countermeasure-training-logs--VmlldzoxNzYyMzU2OQ>,
which draws on the run at
<https://wandb.ai/goodb5464-hse-university/asvspoof2019-lcnn/runs/y2s1lnby>. The figures below
are not screenshots of that interface: the history was exported to CSV with
`scripts/export_wandb_logs.py` and redrawn with matplotlib in
`scripts/make_report_figures.py`.

### 4.1 Training dynamics

![Training and development loss](figures/loss_curves.png)

The training curve is the mean loss over each 50-iteration logging window, with one caveat:
the metric tracker resets at the start of every epoch, so the first point of an epoch
averages a single batch. That is the origin of the two isolated spikes down to 1.8e-4 and
7.4e-5 at iterations 6344 and 7930. Both are single-batch values, and the objective itself
did not collapse. The development loss is a genuine average over all 24 844 dev utterances.

Both curves fall by three orders of magnitude, and the development loss stays at or below the
training loss for the whole run. That ordering is unusual enough to be worth explaining:
dropout at 0.75 is active during training and disabled at evaluation, so the training figure
is measured on a heavily perturbed network while the development figure is not.

![Equal error rate after every epoch](figures/eer_curve.png)

| Epoch | Train loss | Dev loss | Dev EER, % |
| ----- | ---------- | -------- | ---------- |
| 1 | 0.1092 | 0.1215 | 0.5506 |
| 2 | 0.0182 | 0.0063 | 0.0796 |
| 3 | 0.0237 | 0.0015 | 0.0796 |
| 4 | 0.0047 | 0.0029 | 0.1172 |
| 5 | 0.0049 | 0.0028 | **0.0067** |
| 6 | 0.0017 | 0.0005 | 0.0398 |

The train loss column is the mean over the last 50 iterations of each epoch, which is what
the template reports as its epoch summary, and not an average over the full epoch.

Development EER drops below 0.1% after the second epoch and then moves between 0.0067% and
0.1172% without a clear trend. At that level the metric has reached its resolution limit on
this partition: with 22 296 spoof trials in dev, one spoof utterance scored above the
bonafide scores shifts the EER by about 0.0045 percentage points, which is the size of the
differences being compared. The spread across epochs 2 to 6 is noise, not progress, and the
development set had stopped distinguishing checkpoints after epoch 2.

### 4.2 Final performance

The checkpoint from epoch 5, selected by lowest development EER, was applied to the
evaluation partition.

| Partition | EER, % |
| --------- | ------ |
| dev | 0.0067 |
| eval | **7.94** |

The course grading script reports 7.9399% and a performance score of 6.23 out of 10.

### 4.3 Comparison with the literature

The distance between 0.0067% on dev and 7.94% on eval is large, and it is the expected shape
of the result for this dataset. Table 3 of Lavrentyeva et al. reports 0.040% on dev and
4.53% on eval for their FFT-LightCNN single system, so the reference implementation loses two
orders of magnitude across the same boundary. Their fused system reaches 1.84% on eval, and
the LFCC baseline of the challenge organisers reaches 8.09%.

Placed in that table, 7.94% sits just behind their LFCC-CMVN-LightCNN system at 7.86% and
ahead of the LFCC baseline, while trailing the FFT-LightCNN result it reproduces by 3.4
percentage points. The reference systems were trained for far longer than 45 minutes, and
this run left several documented gaps, in particular no augmentation and no repeat-padding,
so the ordering is consistent with the literature. The architecture and the front-end were
reproduced closely enough for the parameter count to match; the training recipe was only
partially followed.

### 4.4 What did not work

The first attempts were bounded by throughput, not by modelling. Installing PyTorch with a
plain `pip install torch` resolved to the CPU-only wheel, and the run metadata recorded for
the first training attempt lists `torch==2.13.0` where the final run lists
`torch==2.13.0+cu130`. On that build an iteration took 6.79 s against 0.205 s on the CUDA
build, a factor of 33, and a single evaluation pass over dev needed close to 50 minutes. What
made this expensive is that nothing about the run looked broken: the loss fell as expected
and the logs were clean, so only the wall clock gave the problem away. I abandoned several
runs mid-evaluation before finding the cause.

Two smaller issues cost time as well. The early runs set the iterations per epoch to 400
instead of 1586, so an "epoch" covered 6400 of the 25 380 training utterances, and
comparisons between those runs and the later ones are not meaningful. On Windows under
Anaconda the process also aborted at start-up with a duplicate OpenMP runtime error, which
the `KMP_DUPLICATE_LIB_OK=TRUE` environment variable works around.

## 5. Conclusion

The countermeasure works. Development EER falls from a near-chance 35.67% in the smoke test
to 0.0067% within five epochs, and the selected checkpoint reaches 7.94% on the evaluation
partition against unseen attacks A07 to A19. That is better than the challenge LFCC baseline
of 8.09% and short of the 4.53% of the FFT-LightCNN system this work reproduces.

Two lessons stand out from the process. A plausible-looking training run can hide a
thirty-fold performance defect that no metric on the loss curve exposes, so verifying the
environment deserves as much attention as verifying the model; the parameter count matching
the paper was the most useful check performed on the architecture, and the analogous check on
throughput was missing at the start. Model selection, meanwhile, is only as informative as
the set it selects on. Development EER saturated after two epochs at a level where a single
misordered utterance moves the metric, so choosing epoch 5 over epoch 3 or 6 rests on noise,
and the evaluation EER was measured once, at the very end.

The clearest routes to a lower evaluation EER follow from those two observations. A longer
schedule, with the learning rate decay actually reaching its first step, would use the
compute that the CPU wheel wasted. Data augmentation and repeat-padding address
generalisation to unseen attacks directly, and that is where the 7.94% is lost, since fitting
the six training attacks is already solved. A selection criterion less saturated than
development EER, together with the multiple training-evaluation rounds Wang and Yamagishi
recommend, would make the choice of checkpoint mean something.

## References

1. G. Lavrentyeva, S. Novoselov, A. Tseren, M. Volkova, A. Gorlanov, A. Kozlov. STC
   Antispoofing Systems for the ASVspoof2019 Challenge. Interspeech 2019. arXiv:1904.05576.
2. X. Wu, R. He, Z. Sun, T. Tan. A Light CNN for Deep Face Representation with Noisy Labels.
   arXiv:1511.02683.
3. X. Wang, J. Yamagishi. A Comparative Study on Recent Neural Spoofing Countermeasures for
   Synthetic Speech Detection. Interspeech 2021. arXiv:2103.11326.
4. M. Todisco, X. Wang, V. Vestman, M. Sahidullah, H. Delgado, A. Nautsch, J. Yamagishi,
   N. Evans, T. Kinnunen, K. A. Lee. ASVspoof 2019: Future Horizons in Spoofed and Fake Audio
   Detection. Interspeech 2019.
