# OpenBMI stage 2: resource grid, float controls, and calibration checks

This package continues the completed 10-participant OpenBMI pilot. It reuses
the pilot's recordings and Python environment, evaluates a factorial
resource grid, and generates a compact results bundle for review.

The supplied continuation ZIP contains the new source, tests, configurations,
and launchers. Recordings and dependency wheels are omitted because they are
already available through the original installed pilot.

The main comparison separates the effect of selecting/resampling electrodes
from the additional effect of integer quantization. Four fixed probability
calibration methods assess whether information-score changes depend on how
decoder confidence is represented.

## Run on the same Windows PC

Fully extract this package as `openbmi_stage2` next to the existing
`openbmi_pilot` folder. Keep the original folder, its `.venv`, data, and results.

```text
Desktop/
  openbmi_pilot/
    .venv/Scripts/python.exe
    data/openbmi/
    results/pilot/
  openbmi_stage2/
    01_CONNECT_EXISTING_PILOT.bat
    ...
```

Double-click the launchers in this order:

| Launcher | Action |
|---|---|
| `01_CONNECT_EXISTING_PILOT.bat` | Connect to the old environment and existing recording/cache paths. |
| `02_CHECK_SOFTWARE.bat` | Run tests and the generated-signal software exercise. |
| `03_CHECK_EXISTING_DATA.bat` | Check existing files, validate caches, and print source/reference-epoch reuse counts. |
| `04_RUN_REAL_CHECK.bat` | Run a smaller real-data check with four conditions. |
| `05_RUN_FULL_EXPERIMENT.bat` | Run the complete 19-condition experiment. |
| `06_PACKAGE_RESULTS.bat` | Refresh the report and produce the results archive. |

The connection step automatically looks for `..\openbmi_pilot`. If necessary,
paste the original folder's path when prompted. A command-line path also works:

```bat
01_CONNECT_EXISTING_PILOT.bat "D:\Research\openbmi_pilot"
```

Connection records local paths in `local_settings.json` and the selected Python
executable in `_python_path.txt`. The launchers explicitly load the new source
folder through `PYTHONPATH`; the old editable installation and environment are
not modified. No new `pip install -e` step is needed.

The original environment must still be functional. If its Python executable is
missing, run the original `01_SETUP_WINDOWS.bat` and reconnect. This continuation
package requires the original installed pilot. Dependencies remain the same
pinned versions.

## Checks and expected workload

The real-data check uses subjects 1–4, session 1, all three paradigms, and only
subject 1 as the outer test participant. Its four conditions are:

- `reference`
- `fp04_fs250`
- `q04_fs250_b08`
- `q04_fs250_b16`

This gives three outer paradigm folds and 12 condition evaluations. Its report
is `results/real_check/diagnostic_report.html`.

The full experiment uses subjects 1–10, both sessions, all three paradigms, and
19 conditions: 30 outer folds and 570 condition evaluations. There are four
calibration outputs per evaluation; these reuse the same decision-model fits
and do not multiply classifier training by four.

The default is two workers and two numerical-library threads per worker.
At least 32 GB RAM is recommended. Training arrays use RAM or temporary memory
maps according to available memory. An ERP training matrix can occupy about
2.2 GB per worker, with additional reconstruction/filtering buffers. This is a
CPU experiment; the GPU is not used.

Runtime varies with CPU, storage, and worker count. The console reports
progress between conditions and periodically during processing.

For lower concurrency, open a Command Prompt in this package folder and use:

```bat
set "PYTHONPATH=%CD%"
set /p "PILOT_PY="<"_python_path.txt"
"%PILOT_PY%" -m openbmi_pilot run --config configs/full.yaml --jobs 1
```

`RUN_FULL_4_WORKERS_64GB.bat` is an optional alternative for a PC with at least
64 GB RAM. Check the actual RAM installed before choosing that launcher.

## Data and cache reuse

There is no download command in this continuation package. The existing
OpenBMI originals are read from the resolved old data directory. The first
pilot's source and reference-epoch caches are reused read-only when their
source signatures and methods match. The original results are not overwritten.

New shared caches and temporary training files belong to the new results tree,
including `results/shared_cache`. If a prior cache is missing or incompatible,
the original MAT file is read and a new cache is built here. Reserve roughly
15–30 GB of extra free disk space for that fallback and working files; actual
use depends on which prior caches are available. The approximately 40 GB
recording download is not duplicated.

Launcher 03 performs both the file inventory and cache audit. Valid prior
caches make this quick; rebuilding an absent/incompatible cache takes longer.
Its counts are saved in `results/experiment2/cache_reuse_audit.json`.

If the only source-signature difference is the file modification timestamp,
the existing MAT file is hashed and the old cache is accepted only when the
content hash matches exactly. This handles timestamp rounding without trusting
a changed recording. The old cache marker is never rewritten.

Keep the old data/cache directories available for the whole run. If folders
are moved, reconnect so local paths are updated before restarting.

## The 19-condition design

| Family | Channels | Sampling rates | Stored precision | Count |
|---|---|---|---|---:|
| Native reference | All 62 | 1,000 Hz | Float32 | 1 |
| Matched float controls | 4, 8, 16 | 125, 250 Hz | Float32 | 6 |
| Integer grid | 4, 8, 16 | 125, 250 Hz | 8, 16 bits | 12 |

Condition names are explicit: `fp08_fs125` is the 8-channel/125-Hz float
control; `q08_fs125_b08` is the matched 8-bit condition. Float controls use the
same channel masks, resampling, temporal reconstruction, and spatial
interpolation as their integer partners, without fitted integer ranges or
rounding.

Integer sample-payload rates span 4–64 kbit/s. The original 16-kbit/s anchor
conditions remain in the grid as `q16_fs125_b08`, `q08_fs250_b08`, and
`q04_fs250_b16`. Measured rates include fixed file metadata, block headers,
and final-block padding; floating controls have their own actual float32 rates.

Quantizer fitting retains the first pilot's algorithm: the symmetric 99.9th
absolute-amplitude percentile from deterministic samples of outer-training
recordings. No new high-pass-before-quantization policy is introduced here.
The ledgers report minimum/median/maximum quantization step and the value for
each transmitted electrode, allowing wide raw-signal ranges to be inspected.

The primary quantization contrast is integer-condition minus matched-float
cross-entropy. A positive difference means worse predictions after adding
quantization/clipping. Comparing the float control with the native reference
instead describes channel/resampling/reconstruction effects.

## Four fixed calibration methods

| Output | Definition |
|---|---|
| `logistic_oof` | Primary method, matching the first pilot: standardized training-subject out-of-fold decision scores with logistic probability calibration. |
| `temperature_oof` | Scalar temperature fitted to raw, unstandardized training-subject out-of-fold decision scores using protocol-weighted cross-entropy. No extra class-prior offset is added. |
| `prior_mix10` | Fixed `0.9 × logistic_oof + 0.1 × protocol prior`. |
| `uncalibrated_softmax` | Diagnostic softmax of the raw decision scores. |

All calibration uses outer-training participants. The held-out participant is
not used to fit classifiers, quantizer ranges, or probability calibration.
The same decision model underlies the four arms. The report retains all arms;
it does not choose a winner using held-out outcomes.

Primary information is `H(protocol prior) − cross-entropy`, in bits per
decision. Scores use MI priors 1/2, SSVEP priors 1/4, and P300 target prior 1/6.
People and days receive equal weight. For P300, threshold-dependent accuracy
can be low despite useful ranking; inspect AUC, cross-entropy, and probability
diagnostics together.

## Reports and the results archive

Open `results/experiment2/diagnostic_report.html` in a browser. Main tables are:

| File | Contents |
|---|---|
| `summary.csv` | Utility and uncertainty for all conditions and calibration methods. |
| `paired_float_controls.csv` | Primary integer-versus-matched-float comparisons. |
| `factorial_contrasts.csv` | Exploratory paired channel, sampling, and precision contrasts. |
| `calibration_summary.csv` | Information, Brier score, calibration/tail, and threshold diagnostics. |
| `subject_scores.csv` | Equal-day scores for each participant. |
| `transmission_ledger.csv` | Actual serialized rates, quantizer steps, clipping, and distortion. |
| `completion_status.json` | Completed and expected work, plus failures if any. |

Detailed session scores, epoch/fit audits, calibration diagnostics, held-out
predictions, and representative reconstruction figures are also retained.

Run `06_PACKAGE_RESULTS.bat` to create the results archive:

```text
results/experiment2/bring_back_results.zip
```

The ZIP includes current reports, numerical tables, prediction arrays, audits,
configuration, environment, logs, and method source. Original EEG, caches,
serialized streams, and large model files are excluded.

For the smaller check, use its own generated
`results/real_check/bring_back_results.zip`. To refresh that report manually:

```bat
set "PYTHONPATH=%CD%"
set /p "PILOT_PY="<"_python_path.txt"
"%PILOT_PY%" -m openbmi_pilot report --config configs/real_check.yaml
"%PILOT_PY%" -m openbmi_pilot bundle --config configs/real_check.yaml
```

## Resume and troubleshooting

- **Interrupted or failed run:** rerun the same launcher. Valid completed
  conditions are resumed; incomplete work is rebuilt. Read `run.log` and the
  report's failure section if an error recurs.
- **View partial work:** after stopping, run `07_REFRESH_REPORT.bat` and
  `06_PACKAGE_RESULTS.bat`. Partial reports state that the run is incomplete.
- **Memory pressure:** use the one-worker command above. Changing worker count
  does not change the scientific conditions.
- **Recording missing:** check the resolved path shown by launcher 03. Point
  connection to the existing pilot folder rather than copying recordings into
  the new package. No automatic download is attempted.
- **Wrong source folder imported:** use the launchers, which set `PYTHONPATH`.
  The software doctor records the selected interpreter and imported source.
- **Settings or method changed:** follow the reported cache/checkpoint message.
  Use a new work directory for a changed scientific experiment instead of
  mixing outputs from different settings.

## Interpretation

This is a development experiment on the same ten participants used in the
first pilot. It can explain resource and calibration effects, but does not
provide independent confirmation or a final minimum-rate claim. No learned
codec or character-level P300 decoder is included.

The reference is the loader's float32 microvolt representation. Encoders retain
the original nasion reference; auxiliary EMG is excluded. Resampling and
receiver filtering are offline/zero-phase. Spatial interpolation reconstructs
omitted electrodes rather than observing them. These are digital coding
experiments, without hardware energy or ADC-performance measurements.

See `STAGE2_PROTOCOL.md` for the frozen design, contrasts, and interpretation
rules. Primary sources: [OpenBMI study](https://pmc.ncbi.nlm.nih.gov/articles/PMC6501944/),
[original release](https://gigadb.org/dataset/100542), and
[usable-information framework](https://arxiv.org/abs/2002.10689).

## Release verification

See `verification/TESTING.md` for test results and their scope. A self-contained generated-signal example is in `examples/SYNTHETIC_software_check_report.html`; it is not EEG evidence.

## Windows status-file fix (5 November 2026)

This distribution includes the IO reliability fix for a Windows access-denied
error during atomic status-file replacement. JSON writes use distinct closed
temporary files and bounded retries for Windows access/sharing errors.
Scientific processing and checkpoint fingerprints are unchanged.

For an existing interrupted installation, apply the separate recovery ZIP
rather than replacing the existing stage-2 folder or deleting results. Resume
with `05_RUN_FULL_EXPERIMENT.bat`, without `--force`. The results archive and report
are also generated after a failure; require 570/570 conditions and 30/30 folds
before treating the full experiment as complete.

The patched release passes 213 automated tests. See
`verification/WINDOWS_JSON_FIX.txt` for the recovery checks and their scope.
