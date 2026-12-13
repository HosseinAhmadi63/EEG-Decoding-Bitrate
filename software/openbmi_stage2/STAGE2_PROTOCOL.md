# OpenBMI stage-2 development protocol

## Purpose

The feasibility pilot evaluated three equal-payload representations.
Stage 2 resolves two ambiguities: how much degradation comes from integer
quantization after holding electrode count and sampling fixed, and how much
the predictive-information score depends on probability calibration.

The same ten development participants are reused. This protocol records the
planned comparisons; the results remain exploratory rather than independent
confirmation of a universal EEG bitrate requirement.

## Population and signals

- OpenBMI subjects 1–10, sessions 1 and 2, MI/SSVEP/ERP.
- Original 62-channel, 1,000-Hz, nasion-referenced recordings in microvolts.
- Offline `EEG_{paradigm}_train` arrays only; online outputs are not labels.
- MATLAB sample indices are explicitly converted to zero-based indices.
- When source ERP event rows are not chronological, sample/label pairs are
  sorted together and the source-row permutation is audited.
- Original float64 samples are represented as float32 after loading. The
  native reference is exact relative to that declared float32 representation.
- Auxiliary EMG and task labels are not encoder inputs.

Expected observations per condition are 2,000 MI epochs, 2,000 SSVEP epochs,
and 39,600 ERP flash epochs, subject to explicitly reported boundary checks.

## Fixed representation grid

The full scientific menu is 19 conditions:

1. One native all-channel float32 reference.
2. Six float32 controls crossing channel counts 4/8/16 with 125/250 Hz.
3. Twelve integer conditions crossing the same channel/sampling choices with
   8/16-bit scalar quantization.

Canonical names are `reference`, `fp{channels:02d}_fs{frequency}`, and
`q{channels:02d}_fs{frequency}_b{bits:02d}`. Legacy names are compatibility
aliases and are not duplicate scientific observations.

Electrode masks are the original nested anatomical sets, unchanged from the
pilot. Their first 4, 8, and 16 entries define each condition:

| Task | Nested electrode order |
|---|---|
| MI | C3, Cz, C4, CPz, FC3, FC4, CP3, CP4, C1, C2, C5, C6, FC1, FC2, CP1, CP2 |
| SSVEP | O1, Oz, O2, POz, PO3, PO4, P3, P4, P7, P8, P1, P2, Pz, PO9, PO10, CPz |
| ERP | Cz, Pz, POz, Oz, Fz, CPz, P3, P4, FC1, FC2, C3, C4, CP3, CP4, O1, O2 |

No outcome-driven channel selection is performed. The original reference is
preserved before channel removal; retained channels are not average-referenced
using electrodes that the encoder would not possess.

## Coding and controls

Continuous runs are resampled using the existing zero-phase polyphase
anti-alias filter. Float controls serialize selected/resampled float32 samples
without scalar integer quantization. Integer partners use the same signals,
framing, and reconstruction operations.

Integer ranges are trained on outer-training runs only. The algorithm remains
the symmetric 99.9th absolute-amplitude percentile with deterministic bounded
sampling, a minimum range of 0.001 µV, and round-to-nearest midtread coding.
An 8-bit code uses values −127 through 127; a 16-bit code uses −32767 through
32767. Stored sizes are genuinely one and two bytes per sample. The step is
`range / (2^(bits−1)−1)` and is reported per transmitted electrode.

Ranges are fitted to the same raw continuous domain as in the first pilot.
This stage does not introduce a new source high-pass filter, dynamic range
adaptation, or subject-specific normalization. Wide ranges and clipping are
therefore explicit explanatory diagnostics.

Streams contain a fixed 8,192-byte file header and a 16-byte header per
one-second block. Final blocks are padded and padding is counted. CRC checks
and a serialize/readback round trip verify coding. Actual total bits divided
by original encoded duration is the rate endpoint. The integer sample-payload
grid spans 4–64 kbit/s; float-control payloads use 32 bits per sample.

At the receiver, temporal reconstruction and fixed MNE `standard_1005`
coordinate-based interpolation restore the native montage/time grid. Retained
electrode rows are preserved by the spatial operator. Interpolation uses four
nearest unit-sphere template locations with inverse squared chord-distance
weights. Common-montage reconstruction is part of the evaluated pipeline.

## Outer evaluation and probability calibration

Use leave-one-subject-out evaluation across the ten participants, holding both
days and all tasks of the test person out of all fitted models. Each condition
has nine training participants and one test participant.

The decision models are unchanged:

- MI: nine 4-Hz FBCSP bands spanning 4–40 Hz, followed by shrinkage LDA.
- SSVEP: template-only filter-bank CCA using the four released frequencies.
- ERP: target-average xDAWN-style spatial filtering and shrinkage LDA, without
  continuous-overlap correction.

Receiver filtering and analysis at 250 Hz remain unchanged. Windows are MI
0–4 s, SSVEP 0–4 s, and ERP −0.2–0.8 s, with local ERP baseline correction.
Continuous reconstruction occurs before epoching, so overlapping flashes do
not cause duplicate transmission accounting.

Three grouped inner folds produce out-of-fold decision scores from training
people. No classifier hyperparameter or rate search is performed. Quantizer
ranges use the outer-training set, including inner-validation people; the
inner scores cross-fit the decision model rather than the entire encoder.
The outer test person remains unseen throughout.

Fit one final decision model per condition and evaluate four fixed probability
arms from its scores:

| Arm | Role |
|---|---|
| `logistic_oof` | Primary original calibration: standardized grouped out-of-fold scores with protocol-weighted logistic calibration. |
| `temperature_oof` | Scalar temperature fitted to raw grouped out-of-fold scores under protocol-weighted cross-entropy, without another prior offset. |
| `prior_mix10` | Fixed 90% primary probabilities plus 10% protocol prior. |
| `uncalibrated_softmax` | Raw-score softmax diagnostic. |

The arms share decision-model fits. Held-out outcomes do not select a
calibration winner. Changes between arms describe score sensitivity, not four
independent experiments or additional participant observations.

## Endpoints and contrasts

Primary utility is predictive information gain

`J = H(protocol prior) − CE_bits`.

Class-stratified scoring uses MI priors 1/2, SSVEP priors 1/4, and ERP target
prior 1/6. Participant scores first average days equally; population summaries
then average participants equally. Report cross-entropy, information, task
accuracy, and ERP AUC alongside probability diagnostics. Negative information
and improvements above the native reference are retained.

The principal stage-2 contrast is the paired integer-versus-matched-float
cross-entropy difference under `logistic_oof`, matched by person and day before
averaging. It isolates the added consequence of integer quantization/clipping
within the same channel/sampling/reconstruction pipeline.

Secondary development contrasts are:

- Float control versus native reference: channel/sampling/reconstruction loss.
- 8 versus 16 bits at fixed channel count and sampling.
- 125 versus 250 Hz at fixed channel count and precision.
- Channel-count changes at fixed sampling and precision.
- Calibration sensitivity for the same held-out predictions and decision model.

These factorial contrasts need not have equal rates. The original three
16-kbit/s allocations are a designated equal-payload subset. Every rate plot
uses measured total rates rather than silently treating all grid points as
equal-budget observations.

Use participant-level paired uncertainty. Do not count sessions, trials,
folds, calibration arms, or seeds as additional independent participants.
Bootstrap intervals are conditional on the fitted evaluation pipelines. The
many exploratory grid comparisons do not establish a final 95%-retention
threshold or Shannon minimum.

## Diagnostics

Retain quantizer ranges/steps, continuous-stream clipping, full-montage
waveform error, spectral distortion, covariance error, task-band waveform
errors, quantization-step-to-task-RMS ratios, and representative
retained/omitted electrode traces. Spectra are evaluated
in separate contiguous windows distributed across the recording rather than
only its initial idle period. Covariance uses bounded samples spanning the
recording; exact diagnostic domains are recorded in ledgers.

Probability checks include proper scores and reliability/confidence/tail
diagnostics. P300 argmax accuracy is affected by its rare-target prior; it must
not replace AUC or log loss as the assessment of useful task evidence.

Inspect known clipping outliers, including SSVEP participant 5/day 1, while
keeping all ten participants in primary summaries. Any participant-exclusion
sensitivity must be explicit and must not replace the all-participant result.

## Execution and reproducibility

Default full run: 30 paradigm/held-out-person folds × 19 conditions = 570
condition evaluations, each scored under four calibration arms. A smaller
real check uses only subject 1 as the outer test person, training subjects
2–4, day 1, and four conditions: reference plus the 4-channel/250-Hz float,
8-bit, and 16-bit representations.

Original data, valid source caches, and compatible reference-epoch caches are
read from the first pilot without modification. New scratch/caches, audits,
models, predictions, and reports are written into the stage-2 results tree.
Classifiers are refitted because the original pilot did not save all the
training out-of-fold scores needed for the added calibration methods.

Per-condition completion records permit restart after interruption. Reuse
requires matching scientific configuration, source/method fingerprints, and
completion markers. The results archive contains current numerical results,
held-out predictions, audits, resolved settings, environment, logs, and source;
raw EEG and large working files are excluded.
