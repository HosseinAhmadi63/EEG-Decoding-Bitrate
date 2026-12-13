# OpenBMI untouched-participant confirmation protocol

Protocol prepared: 6 November 2026. This is a locally frozen analysis plan,
not a claim of external preregistration. A SHA-256 contract records the source,
scientific settings, and development data before model training. The test-data
catalogue and 24 frozen model artifacts bind the subsequent evaluation hash.

## Question and exposure history

The development study used OpenBMI participants 1–10, both released sessions,
and MI, SSVEP and ERP/P300. Its full 19-condition resource grid and four fixed
probability arms have been examined. It suggested opposite preferences when
an 8-kbit/s sample payload is allocated to electrode count versus scalar
precision for SSVEP and P300. The confirmation comparisons below are selected
from those development findings and fixed before evaluating new participants.

The confirmation population is **all 44 previously unused participants,
IDs 11–54**, both sessions, and all three paradigms. The user explicitly chose
this cohort. No labels, EEG outcomes, or decoder results from those participants
are used to select conditions, calibrators, thresholds, exclusions or stopping.
The software validates the disjoint participant lists and records this declared
exposure history; it cannot establish a person's prior access outside the task.

## Training and evaluation separation

Use participants 1–10 and their two sessions for every learned step. Train one
fixed model per paradigm and representation, then reuse that model for all
44 confirmation participants. This is a fixed-training-cohort confirmation,
**not leave-one-subject-out refitting across participants 11–54**. There are
24 fitted representation/decoder pipelines: three paradigms times eight
representations.

The following are development-training-only:

- Scalar quantizer ranges and deterministic amplitude samples.
- MI FBCSP, ERP target-average/xDAWN-style filters, and shrinkage LDA parameters.
- Three participant-grouped inner folds for out-of-fold decision scores.
- Standardization and logistic probability calibration, scalar temperature,
  and all fitted score-map parameters.

SSVEP uses the original template-only filter-bank CCA. Labels and templates
from confirmation participants never enter training. The training-participant
list in each fit audit must equal 1–10, and inner training/validation groups
must be disjoint subsets whose union is that development population.

The inherited quantizer policy fits ranges on the entire development cohort,
including inner-validation people. Inner scores therefore cross-fit the
decision model, not the complete encoder. This known design choice remains
frozen; confirmation participants remain absent from all fitting.

## Frozen eight-condition panel

| Canonical condition | Channels | Stored sampling | Precision | Sample payload |
|---|---:|---:|---|---:|
| `reference` | 62 | 1,000 Hz | float32 | 1,984 kbit/s |
| `fp04_fs125` | 4 | 125 Hz | float32 | 16 kbit/s |
| `fp08_fs125` | 8 | 125 Hz | float32 | 32 kbit/s |
| `fp08_fs250` | 8 | 250 Hz | float32 | 64 kbit/s |
| `q04_fs125_b16` | 4 | 125 Hz | 16 bit | 8 kbit/s |
| `q08_fs125_b08` | 8 | 125 Hz | 8 bit | 8 kbit/s |
| `q08_fs125_b16` | 8 | 125 Hz | 16 bit | 16 kbit/s |
| `q08_fs250_b08` | 8 | 250 Hz | 8 bit | 16 kbit/s |

The three float conditions match the acquisition reductions and reconstruction
of the four integer conditions. Float controls do not clip; integer-minus-float
contrasts add both clipping and rounding. Integer 8/16-bit partners at fixed
channels and sampling share ranges/clipping and differ in rounding precision.

Electrode masks, raw-domain 99.9th absolute-amplitude quantizer ranges, temporal
resampling, template-coordinate spatial interpolation, stream framing, and
receiver preprocessing are unchanged from stage 2. The reference is the
loader's float32 physical-microvolt representation, not an ADC precision claim.
Actual serialized bits divided by encoded continuous duration, including codec
headers and padding, is reported separately from nominal sample payload.

Native EEG is nasion-referenced; auxiliary EMG is excluded. The nested sets are:

| Task | First four electrodes | Additional four for the eight-channel mask |
|---|---|---|
| MI | C3, Cz, C4, CPz | FC3, FC4, CP3, CP4 |
| SSVEP | O1, Oz, O2, POz | PO3, PO4, P3, P4 |
| P300 | Cz, Pz, POz, Oz | Fz, CPz, P3, P4 |

Receiver analysis remains 250 Hz, continuous filtering before epoching,
offline/zero-phase filtering and reconstruction. Windows are MI 0–4 s,
SSVEP 0–4 s, and ERP −0.2–0.8 s (half-open), with local ERP prestimulus baseline
correction. MATLAB event indices are explicitly converted to zero-based samples;
nonchronological ERP sample/label rows are sorted together and audited. Boundary
losses, source SHA-256 values, and trial identities must be recorded.

## Frozen probability arms

`logistic_oof` is the sole primary arm, matching the development analysis.
The other three arms are fixed sensitivity analyses sharing its fitted decision
model: `temperature_oof` (positive scalar temperature on raw training-group OOF
scores), `prior_mix10` (0.9 primary probabilities plus 0.1 protocol prior), and
`uncalibrated_softmax` (raw-score diagnostic). All four are retained. A winner
must not be chosen using confirmation outcomes.

Training OOF calibration-fit diagnostics are not unbiased calibration-validation
estimates. No confirmation-participant recalibration, normalization learned across confirmation trials or people, template
adaptation or test-label threshold fitting is permitted. The fixed alternative
balanced-prior rule `argmax(p_k / pi_k)` is a labelled diagnostic, not an optimized
threshold.

## Primary endpoint and independent unit

The endpoint is predictive utility

`J = H(protocol prior) − CE_bits`.

Class-stratified protocol priors are MI 1/2, SSVEP 1/4, and P300 target 1/6.
Their entropies are 1, 2, and approximately 0.6500 bits per decision/flash.
Negative J and values above the native-decoder reference remain visible.
This is a decoder/prior-dependent achievable utility; it is not a direct EEG
mutual-information estimate, Shannon capacity, causal ITR, or a universal bound.

For each condition and participant, first average the two session scores with
equal day weight. Then average the 44 participant values with equal person
weight. Paired differences match person and session before this averaging.
Participants are the independent analysis units. Days, trials, calibrators,
paradigms, repeated conditions, and fitted folds are not extra participants.

## Two-hypothesis primary family

Use only primary logistic probabilities for these directional tests:

1. **H1, SSVEP at 8-kbit/s sample payload:**
   `mean[J(q04_fs125_b16) − J(q08_fs125_b08)] > 0`.
   This is the frozen higher-precision/fewer-channel direction.
2. **H2, P300 at the same sample payload:**
   `mean[J(q08_fs125_b08) − J(q04_fs125_b16)] > 0`.
   This is the frozen more-channel/lower-precision direction.

The statistic is the mean of 44 person-level paired differences. Compute a
one-sided paired sign-flip randomization p-value using the fixed inference
seed, **200,000 Monte Carlo sign assignments**, and the correction
`(exceedances + 1) / (draws + 1)`. The observed alternative is never reversed.
Exceedances include equal statistics, with a stated numerical tolerance.

This is **not** an exhaustive enumeration of all `2^44` assignments and is
**not** claimed to be a distribution-free test of an arbitrary weak mean null.
Its validity relies on participant paired differences being sign-exchangeable
(symmetric under the sign-flip null). The software uses exact enumeration only
for small generated-data/software fixtures, explicitly labelled as such. Codec
assignments in the real study were not randomized between people.

Apply Holm's step-down correction across exactly these **two** one-sided
p-values at familywise alpha **0.05**. This remains the same family even though
the same participants completed both tasks. The predeclared confirmation
criterion is that **both** frozen directions have positive estimated gain and
Holm-adjusted p-value at or below 0.05. If only one passes, report that outcome
and state that the joint two-direction criterion was not met. Do not add or
remove primary hypotheses after inspecting outcomes.

A positive relative difference does not itself establish positive absolute
task utility. Inspect J, AUC and balanced decisions for both representations;
the two-direction criterion is not a standalone usable-BCI performance claim.

Also report two-sided 95% paired participant percentile-bootstrap intervals
using **20,000 fixed-seed draws** after averaging days. These intervals are
conditional on the 24 fixed development-trained pipelines and do not propagate
full model-training uncertainty. They describe effect size; the primary family
decision uses the prespecified Holm-adjusted p-values.

## Secondary and diagnostic outputs

- At 16-kbit/s sample payload, compare `q08_fs125_b16` minus `q08_fs250_b08`
  within each task. This evaluates a fixed precision-versus-sampling allocation.
- Compare each integer stream with its matched float control and each fixed
  representation with the native reference. Report J/CE, accuracy, balanced
  accuracy, and binary AUC as appropriate.
- Retain all four probability arms, protocol Brier scores, reliability bins,
  confidence tails, confidently wrong predictions, and fixed balanced-prior
  decisions. Sensitivity arms create no additional primary p-values.
- Retain measured stream rate, clipping, quantizer step by retained electrode,
  waveform/spectral/covariance errors, and bounded task-band diagnostics.
- MI is exploratory in this confirmation panel; it is not promoted to a primary
  allocation hypothesis based on its new outcomes.

Secondary intervals are descriptive/sensitivity results and are not corrected
for the larger set of comparisons. The 83.33% P300 majority non-target accuracy
must be stated; use log loss, AUC and balanced decisions alongside accuracy.
This study evaluates flash-level ERP classification, not character decoding.

No 95%-retention noninferiority claim, minimum bitrate, universal optimum,
individual preservation guarantee, or neurophysiology-only attribution is a
primary objective. The three paradigms use distinct decoder families; resource
effects can depend on both signal mechanism and decoder.

## Missing data, exclusions, and stopping

The target cohort and both sessions are fixed. There is no outcome-driven
participant exclusion, early success stop, sample-size extension or replacement
of a participant. Transfer failures and negative-information cases remain in the
primary population. Recording corruption, missing arrays, boundary losses, and
software errors are reported rather than silently omitted.

Aggregate confirmation scores, participant plots and the primary tests remain
locked until **all 1,056 participant/condition evaluations** (44 people times
three paradigms times eight representations) have valid current-hash outputs,
all 24 development-trained model audits are verified, and all requested days
and probability arms are present. Progress counts and failure diagnostics may
be viewed beforehand; no aggregate interim scientific analysis is produced.
Local per-participant outputs necessarily exist for restart/debugging. This is
an analysis policy, not cryptographic blinding or a restriction on external
manual inspection. Any unplanned inspection or change must be disclosed.

If a data problem prevents completion, the report stays incomplete and withholds
the primary family decision. A documented protocol amendment, with its reason
and exposure history, is needed for a different cohort; it must not be hidden
behind a changed configuration or `--force` rerun.

## Data use and reproducibility

Reuse the existing Python environment, 60 development recordings and compatible
development caches without changing them. Download only missing confirmation
recordings (44 participants times two sessions times three paradigms = 264 MAT
files), reusing any already present valid additional files. Downloader resumes
and local checksums establish local provenance; they are not publisher-verified
content checksums unless separately documented.

Freeze models and their calibration maps before scoring confirmation labels.
Catalogue all confirmation source SHA-256 values before evaluation. Bind the
protocol, model artifacts and source catalogue into the evaluation fingerprint.
Per-condition completion records support restart. Changing the scientific
contract requires a separate, disclosed experiment rather than reuse of old
completion markers.

The complete expected output is **1,056 participant/condition records**, **132
participant/paradigm folds**, **2,112 session/condition ledgers**, and **8,448
session/calibration score rows**. The return ZIP contains current numerical
results, held-out probabilities/raw scores, source and fit audits, the frozen
contract, source fingerprints, settings, logs and methods. Raw EEG, caches,
serialized training streams, large models, and training OOF arrays are excluded.
