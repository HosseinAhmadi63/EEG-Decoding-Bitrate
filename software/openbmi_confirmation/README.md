# OpenBMI confirmation on untouched participants

This package continues the completed development experiments without new EEG
recording. It reuses the existing Windows Python environment and development
recordings, freezes a small representation panel, and evaluates it on all 44
previously unused OpenBMI participants, 11-54.

The scientific distinction is fixed training versus independent confirmation:
every fitted component uses participants 1-10 only. The confirmation people do
not enter quantizer fitting, decoder fitting, probability calibration, feature
selection, or condition selection. They are not folded back into training.

## Windows workflow

Fully extract `openbmi_confirmation` beside the two existing folders:

```text
Desktop/
  openbmi_pilot/
  openbmi_stage2/
  openbmi_confirmation/
```

Keep the old folders, data, caches, environments, and results. If the Desktop
drive lacks space, the new folder may be on another drive; select the existing
stage-2 folder during connection. Additional files default to the new package's
own data directory.

Run the numbered launchers in order and wait for each to complete:

| Launcher | Purpose |
|---|---|
| `01_CONNECT_EXISTING_SETUP.bat` | Locate the completed stage-2 setup, original training data, compatible caches, and existing interpreter. |
| `02_CHECK_SOFTWARE.bat` | Check the new source, run tests, and run a generated-signal confirmation exercise. |
| `03_PLAN_AND_FREEZE.bat` | Audit development data, probe download sizes and space, then lock the frozen study contract. |
| `04_FIT_FROZEN_MODELS.bat` | Fit the 24 final task/representation models on development people only. |
| `05_DOWNLOAD_ADDITIONAL_DATA.bat` | Fetch only missing additional confirmation files, with transfer restart support. |
| `06_RUN_CONFIRMATION.bat` | Evaluate frozen models on the 44 confirmation people, with checkpoints. |
| `07_PACKAGE_RESULTS.bat` | Refresh the report and create the results archive. |

The connection step automatically looks for `..\openbmi_stage2` and reads its
saved interpreter path. An explicit location can also be supplied:

```bat
01_CONNECT_EXISTING_SETUP.bat "%USERPROFILE%\Desktop\openbmi_stage2"
```

The new launchers load the new source through `PYTHONPATH`. They do not install
packages into the old environment. `doctor` records the active interpreter and
source folder, which should be this confirmation package.

If the old stage-2 connection is missing, repair its connection first using
its original connection launcher. If its interpreter has been moved or deleted,
restore that original environment before connecting this package.

## Frozen population and model fitting

| Role | Participants | Sessions | Tasks |
|---|---|---|---|
| Training/development | 1-10 | 1 and 2 | MI, SSVEP, ERP |
| Independent confirmation | 11-54, all 44 | 1 and 2 | MI, SSVEP, ERP |

The confirmation design is not leave-one-subject-out training across the 44
new people. It trains once on the ten development people and keeps those
models fixed for every new person. Three grouped development folds generate
out-of-fold scores for probability calibration; a final model is then fitted
on all ten development people for each representation/task.

This produces 24 final models (eight representations times three tasks), in
addition to the development-fold fits needed for calibration. Four fixed
probability outputs share each final decision model and do not require four
different EEG classifier fits. The primary output remains `logistic_oof`.
`temperature_oof`, fixed `prior_mix10`, and `uncalibrated_softmax` are retained
as sensitivity diagnostics; confirmation results do not select a winner.

The original decoder and receiver methods are retained: FBCSP/shrinkage LDA
for MI, template filter-bank CCA for SSVEP, and xDAWN-style filtering/shrinkage
LDA for ERP. Receiver windows, anatomical channel masks, offline reconstruction,
and range fitting follow the completed development package.

## Eight frozen representations

| Canonical name | Channels | Hz | Stored bits | Role |
|---|---:|---:|---:|---|
| `reference` | 62 | 1,000 | Float32 | Native decoder benchmark |
| `fp04_fs125` | 4 | 125 | Float32 | Matched float control |
| `fp08_fs125` | 8 | 125 | Float32 | Matched float control |
| `fp08_fs250` | 8 | 250 | Float32 | Matched float control |
| `q04_fs125_b16` | 4 | 125 | 16 | 8-kbit/s sample payload |
| `q08_fs125_b08` | 8 | 125 | 8 | 8-kbit/s sample payload |
| `q08_fs125_b16` | 8 | 125 | 16 | 16-kbit/s sample payload |
| `q08_fs250_b08` | 8 | 250 | 8 | 16-kbit/s sample payload |

Measured rates include the prototype stream headers and padding, so they are
slightly higher than the nominal sample payloads. Float controls have their
own measured rates and are not equal-budget streams. Integer-minus-float
contrasts add both rounding and clipping; the float controls are not clipped.

The primary confirmation family tests the development study's opposite
8-kbit/s allocation result: SSVEP favoring four 16-bit channels and P300
favoring eight 8-bit channels. The 16-kbit/s allocation, matched float effects,
MI results, and probability-arm sensitivity are predefined secondary checks.
The exact hypotheses, directions, uncertainty calculation, and multiplicity
handling are in `FROZEN_PROTOCOL.md`.

No settings are selected using the new people's scores. The freeze step records
the scientific configuration and code fingerprints before fitting or examining
confirmation EEG. A changed scientific protocol requires a separate study;
ordinary interruptions do not require changing the contract.

## Additional downloads and local reuse

The original training files and compatible source/reference-epoch caches are
read from the previous setup. The old directories are not written to.

The confirmation cohort requires at most 264 additional MAT files: 44 people
times two sessions times three tasks. The downloader does not request training
participants 1-10. Compatible existing files for 11-54 found through the
configured local search paths are reused read-only. Missing files are written
under the new confirmation data directory.

The 264 official headers total 182,162,776,295 bytes: **182.16 GB** in decimal
units, or **169.65 GiB**, before any valid local reuse. Step 03 probes the current
missing-byte total. If every file is needed, about **200 GiB free** covers the
169.65-GiB originals and 30 GiB of workspace for the default two-worker run.
Incompatible or absent old training caches may need further rebuilding space.
Use the current plan and place this package on a larger drive before freezing
if needed.

Interrupted transfers remain partial files and are resumed when their source
metadata is compatible. A server that ignores a range request is handled by
restarting that file safely. Existing complete files are checked before reuse;
local SHA-256 hashes document provenance rather than publisher-verified
checksums. Do not rename an interrupted partial file to `.mat` manually.

Download time depends on the server and network connection and can exceed compute
time. Rerunning step 05 keeps verified complete files and compatible partial
transfers. It does not repeat completed development downloads.

Original source: [GigaDB OpenBMI record](https://gigadb.org/dataset/100542),
[OpenBMI study](https://pmc.ncbi.nlm.nih.gov/articles/PMC6501944/).

## Memory, progress, and restart

Default execution uses two CPU workers and two numerical-library threads per
worker. At least 32 GB RAM is recommended. Temporary training matrices use
memory or memory mapping according to available memory. The GPU is not used.

Confirmation source/reference caches are bounded to active work rather than
retaining a full duplicate cache of the 44-person dataset. The original MAT
files remain available for restart. Fitted development models and completed
confirmation checkpoints persist.

For lower peak memory during evaluation, use
`RUN_CONFIRMATION_ONE_WORKER.bat` instead of step 06. It changes concurrency,
not scientific settings or the frozen model population.

There are 1,056 participant/condition evaluations, organized into 132
participant/task groups. Each contains both test days. Four calibration arms
produce 8,448 session/calibration score rows at full completion. People, not
trials, sessions, folds or probability arms, are the independent test units.

When a command is interrupted, rerun the same launcher. Valid fitted models,
downloads and completed evaluations are reused. An incomplete unit may be
rebuilt. Run one copy of a fitting/evaluation command at a time.

JSON output includes the Windows status-file reliability fix: each writer
uses a distinct closed temporary file and bounded retries for Windows
access/sharing errors. A persistent error is still reported. Keep the output
and generate a partial diagnostic archive if the error recurs.

## Reports and the results archive

The report is:

```text
results/confirmation/diagnostic_report.html
```

Before the complete frozen cohort finishes, aggregate confirmation results
remain withheld. Partial reports expose completion counts and failures so the
run can be repaired without changing the scientific comparison. Reports and
ZIP files can exist after a failed command; their existence is not evidence
of full completion.

After a command has stopped, use `08_REFRESH_REPORT.bat` to refresh status.
While evaluation is active, use its console/live progress: the process lock
blocks a second confirmation command. After all 1,056 evaluations and all 132
participant/task groups complete, step 07 creates:

```text
results/confirmation/bring_back_confirmation_results.zip
```

The results archive includes reports, frozen/resolved settings, code, participant
and session scores, paired comparisons, diagnostics, held-out predictions,
training/fitting audits, cohort and source provenance, and logs. Raw EEG,
large working caches, reconstructed streams, and large fitted models are
excluded.

Completion means the planned computations finished. The scientific hypotheses may be supported or unsupported; keep the complete result in either case.

The completion report must show the full frozen cohort. Do not fill a missing
test participant with a development result or silently exclude a failed case.

## Interpretation

The primary utility remains `J = H(protocol prior) - CE_bits`: a decoder- and
prior-dependent predictive gain, not a direct measure of all EEG information.
MI, SSVEP, and ERP use their original protocol priors. Days are averaged within
person before averaging participants or making paired comparisons.

The confirmation tests the frozen allocation hypotheses on unseen people;
it does not by itself establish a universal minimum bitrate, hardware energy
cost, character-level P300 performance, or 95%-retention threshold. Inference
conditions on the ten-person fitted training set. The native reference is the
loader's float32 physical-unit representation rather than an ADC precision
claim. The receiver remains offline/zero phase, and omitted electrodes are
interpolated rather than observed.

See `FROZEN_PROTOCOL.md` and the generated frozen-contract record for the
prespecified decisions and exact audit trail.

## Release verification

See `verification/TESTING.txt` for the completed checks and their scope. The example in `examples/SYNTHETIC_confirmation_report.html` is generated-data output, not EEG evidence.

## Windows doctor-test correction (6 November 2026)

The software test now decodes the doctor JSON before comparing the active source path. This fixes escaped-backslash comparisons on Windows and adds Windows, Unicode and POSIX path regression cases. The corrected suite has 328 tests. Experiment code, models, data, settings and scientific fingerprints are unchanged. See `verification/windows_doctor_test_fix.json`.
