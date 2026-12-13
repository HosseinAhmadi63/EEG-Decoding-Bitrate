# OpenBMI pilot: Windows package

This package runs the **public-data feasibility pilot**: original OpenBMI
offline loading, leave-one-subject-out classical baselines, the three equal
16,000-bit/s sample-payload representations, calibrated predictive information,
and an automatically generated diagnostic report.

**The real EEG files are not included.** Obtain them from the dataset provider or configure the
package to use an existing local copy. The synthetic demo is a
software check only and is conspicuously marked throughout its results.

## Start on Windows 10 or 11

1. Extract the entire ZIP into a writable local folder, for example
   `D:\EEG\openbmi_pilot`. Do not run inside the ZIP. A local SSD is preferable
   to a network share or a cloud-synced folder.
2. Install **Windows x86-64 Python 3.12** with the Python launcher enabled. Python 3.11
   is also supported. Download Python from [python.org](https://www.python.org/downloads/windows/)
   if the PC does not already have it. Python 3.13 and later are not supported by
   this pinned package.
3. Double-click **`01_SETUP_WINDOWS.bat`**. It creates a private `.venv` and
   installs the pinned requirements. Other Python environments and GPU drivers are outside this setup.
4. Double-click **`02_CHECK_SOFTWARE.bat`**. This prints environment information,
   runs the included tests, and executes the full synthetic pipeline. A success
   here checks the software; it is not an EEG finding.
5. Set the data location in both `configs/quick_real.yaml` and
   `configs/pilot.yaml`. Keep their `data_dir` values identical so downloads are
   shared. For example:

   ```yaml
   data_dir: "D:/EEG/OpenBMI"
   ```

   Leave `work_dir` unchanged unless you want another results location. Relative
   paths resolve against the extracted package folder.
6. Run **`03_DOWNLOAD_QUICK_REAL.bat`**, then **`04_RUN_QUICK_REAL.bat`**. This is
   the first real-data check: subjects 1–4, session 1, all three paradigms.
7. Inspect `results/quick_real/diagnostic_report.html`. If the data and execution
   checks are sound, run **`05_DOWNLOAD_PILOT.bat`**, then
   **`06_RUN_PILOT.bat`**. The complete pilot uses subjects 1–10, both sessions,
   and all three paradigms. Files obtained for the quick check are reused.
8. Run **`07_PACKAGE_RESULTS.bat`**. Results archive:

   ```text
   results/pilot/bring_back_results.zip
   ```

The numbered launchers keep their windows open at completion or on failure, so
the final message can be read. Keep the configuration and source files unchanged
while a run is in progress.

## Internet, storage, CPU, and GPU

- An internet connection is required to obtain original EEG files unless they
  are already available locally. Installation normally downloads Python packages
  too. If the package contains a `wheelhouse/` directory, setup can install its
  Windows/Python-3.12 wheels without contacting PyPI. Python 3.11 uses online
  installation rather than incompatible 3.12 wheels.
- The main selection comprises **60 original MAT files**: 10 subjects × 2 days ×
  3 paradigms. Each original file contains both offline and online arrays, even
  though the loader reads only the offline array. The downloads and prepared
  caches can consume substantial disk space. **Plan for at least 100 GB free on
  the SSD** for the default pilot and caches. As a size check, the three original
  subject-1/day-1 files total about 2.20 GB; other recordings vary. No fixed total
  download size is promised.
- The baseline methods use **CPU and RAM**. They do not use CUDA or the GPU.
  No PyTorch installation is required. This avoids adding a neural-model
  experiment to the agreed classical pilot.
- `n_jobs: 2` and `threads_per_worker: 2` are main-pilot defaults for a machine
  with **at least 32 GB RAM**. Use one worker on a smaller machine.
  Parallel folds increase memory demand. Use `--jobs 1` if memory is tight;
  increase workers only after checking actual memory use. More workers are not
  automatically faster because each fold loads and processes substantial data.
- Runtime depends on download speed, CPU, SSD, and subject selection. The quick
  run is provided to discover machine-specific problems before the full run.

## What is run

| Representation | Recorded EEG channels | Sampling | Precision | Sample payload |
|---|---:|---:|---:|---:|
| Reference | All 62 | Native | Loader float32 | Measured separately |
| Spatial allocation | 16 | 125 Hz | 8 bits | 16,000 bit/s |
| Temporal allocation | 8 | 250 Hz | 8 bits | 16,000 bit/s |
| Precision allocation | 4 | 250 Hz | 16 bits | 16,000 bit/s |

The compressed conditions use fixed, nested anatomical electrode sets for each
paradigm. They are not chosen from outcome scores. Quantizer ranges are fitted
from training participants only. The native nasion reference is retained;
full-montage average referencing is not applied before dropping channels.

Actual serialized rates include the fixed file header, one-second block headers,
checksums, and final-block padding. Therefore **total measured bitrate exceeds
16 kbit/s**, while the three sample payload budgets are equal. The report keeps
payload and framing costs separate. The reference is the loader's float32
representation; it is not a claim about the amplifier's ADC bit depth.

The workflow encodes each continuous offline run once before extracting epochs.
P300 overlapping windows do not retransmit shared samples in the bitrate count.
Reduced channels are reconstructed onto the common montage with a fixed
geometry-based interpolation rule. Filtering and final analysis resampling are
performed at the receiver. Resampling/filtering are offline and zero phase;
one-second storage blocks do **not** establish one-second causal system latency.

| Paradigm | Fixed conventional baseline | Evaluation window |
|---|---|---|
| MI | Filter-bank CSP + shrinkage LDA | 0 to 4 s |
| SSVEP | Template-only filter-bank CCA | 0 to 4 s |
| ERP/P300 | xDAWN-style spatial filtering + shrinkage LDA | −0.2 to 0.8 s |

The xDAWN-style implementation uses epoch-based target-response covariance;
it is not an overlap-corrected continuous ERP regression implementation.

Each held-out subject is excluded from spatial-filter fitting, quantizer fitting,
and probability calibration across both days. Inner subject-grouped predictions
provide calibration data. Quantizer ranges are fitted once to the outer training
people; the encoder is not refitted within the calibration folds. Consequently
this is outer-held-out evaluation with grouped score calibration, not a fully
nested encoder/model-selection study. Classifiers and compressed representations
are retrained in each outer training set. The pilot has fixed settings rather
than an architecture or hyperparameter search.

The default metric uses bits per decision:

```text
predictive information = label entropy − calibrated cross-entropy in bits
```

Protocol priors are 1/2–1/2 for MI, 1/4 per SSVEP target, and 1/6 target versus
5/6 non-target for P300. The report also gives conventional decoding metrics.
Participant summaries retain negative information estimates; ratios are not
interpreted when their reference is too small or uncertain.

## Data provenance and event-index convention

Source study: [Lee et al., GigaScience 2019](https://pmc.ncbi.nlm.nih.gov/articles/PMC6501944/).
Original release: [GigaDB 100542](https://gigadb.org/dataset/100542).
The downloader uses the original-release URL pattern documented by the
[official MOABB loader](https://github.com/NeuroTechX/moabb/blob/develop/moabb/datasets/Lee2019.py).

The study citation is: Lee, M.-H., Kwon, O.-Y., Kim, Y.-J., Kim, H.-K., Lee,
Y.-E., Williamson, J., Fazli, S., and Lee, S.-W. (2019). *EEG dataset and OpenBMI
toolbox for three BCI paradigms: an investigation into BCI illiteracy*.
GigaScience, 8(5), giz002. DOI: 10.1093/gigascience/giz002. Cite the supporting
data record separately as DOI: 10.5524/100542.

The original-data terms are those of the GigaDB record; current
[official MOABB metadata](https://moabb.neurotechx.com/docs/generated/moabb.datasets.Lee2019_MI.html)
identifies the dataset as CC0 1.0. The source paper is CC BY 4.0, while the
authors' MATLAB OpenBMI toolbox is GPL 3.0. Those are different artifacts.
This package contains its own direct MAT reader and does not require or bundle
the MATLAB toolbox or the MOABB software package. The included third-party
Python wheels retain their respective upstream licenses.

The expected layout under `data_dir` is:

```text
session1/
  s1/
    sess01_subj01_EEG_MI.mat
    sess01_subj01_EEG_SSVEP.mat
    sess01_subj01_EEG_ERP.mat
session2/
  s1/
    sess02_subj01_EEG_MI.mat
    ...
```

Original files already present in this layout are reused. Auxiliary EMG is not
used. The reader selects only `EEG_MI_train`, `EEG_SSVEP_train`, or
`EEG_ERP_train`. It strictly validates class-code mappings, bounds, physical-unit
orientation, and finite samples. It records source hashes and timing conventions.
Source-array dtype and the float32 reference conversion are explicitly recorded.
If original event rows are out of chronological order, the reader sorts sample
and label pairs together and records the source-row permutation; duplicate
sample indices fail rather than being silently merged. The original
subject-1/day-1 ERP file was found to contain such local row reversals.

`event_index_base: matlab` explicitly interprets original event samples as
one-based MATLAB indices and subtracts one. `zero` is an explicit option for
documented zero-based converted files. The original MOABB implementation places
the released sample indices directly into its event vector, so a one-sample
(1 ms at 1,000 Hz) convention difference is possible when comparing pipelines.
This package records the choice rather than guessing it. Do not change it to
improve outcome scores; inspect the source/converted-file convention first.

Current MOABB documentation warns that online MI and SSVEP runs do not expose
usable ground-truth labels. This is why the pilot uses labelled offline runs
for all paradigms. Online predictions are never substituted for true labels.

## Reports and results archive

The report is saved as `results/pilot/diagnostic_report.html`. Open it in a web
browser. The accompanying files retain predictions, participant/session metrics,
rate accounting, source audits, configuration/provenance, environment details,
and logs so results can be checked rather than inferred from screenshots.

The results-bundle command creates `bring_back_results.zip` inside the selected
results directory. It includes diagnostic outputs and available logs/errors but
excludes original EEG, prepared caches, and serialized streams. Run it even after
a failed real-data attempt so the error context can be examined.

For the quick run instead of the main pilot:

```bat
.venv\Scripts\python.exe -m openbmi_pilot bundle --config configs/quick_real.yaml
```

If Windows reports an error before a Python log is created, retain the
launcher output with the diagnostic archive.

## Commands and recovery

All commands below are run from the extracted package directory. Activation is
unnecessary because the private Python executable is called explicitly.

```bat
.venv\Scripts\python.exe -m openbmi_pilot doctor
.venv\Scripts\python.exe -m openbmi_pilot plan --config configs/pilot.yaml
.venv\Scripts\python.exe -m openbmi_pilot download --config configs/pilot.yaml
.venv\Scripts\python.exe -m openbmi_pilot audit --config configs/pilot.yaml
.venv\Scripts\python.exe -m openbmi_pilot run --config configs/pilot.yaml --jobs 1
.venv\Scripts\python.exe -m openbmi_pilot report --config configs/pilot.yaml
.venv\Scripts\python.exe -m openbmi_pilot bundle --config configs/pilot.yaml
```

- **Interrupted download:** rerun the same download command. Complete files are
  reused; `.part` transfers resume when the server supports ranges.
- **Interrupted computation:** rerun the same run command. Valid completed folds
  are reused. `--force` recomputes folds; it is not needed for ordinary resume.
- **Memory pressure:** close unrelated large jobs and rerun with `--jobs 1`.
- **Source server/proxy failure:** retain the error bundle. Obtain the original
  MAT files from the dataset provider and place them in the documented layout.
  The package never replaces failed downloads with generated data.
- **MATLAB v7.3/HDF5 error:** use the original release or an explicitly audited
  conversion preserving the offline structure. This loader supports original
  scipy-readable MAT files and fails clearly on unsupported conversions.
- **Package-install errors:** verify 64-bit Python 3.11/3.12, internet/proxy
  access, and that setup is run from a writable extracted folder.
- **Changed configuration:** use a separate `work_dir` for a substantively
  different experiment. This keeps the provenance and interpretation clear.

For Linux, `bash run_linux.sh setup` installs the environment, then
`bash run_linux.sh check` runs software checks. Other commands follow the same
CLI, for example `bash run_linux.sh run configs/pilot.yaml`.

## Scientific interpretation

This is a **diagnostic pilot**, not the full paper's confirmatory experiment.
Its ten default participants are a development sample. If their results inform
method choices, reserve them from a later independent confirmation or explicitly
account for that development use.

- One compressed rate cannot establish a rate–distortion frontier or an R95
  threshold. It tests the three resource allocations at the 16 kbit/s sample-payload anchor.
- The package does not include learned codecs, GPU neural models, frozen versus
  recalibrated decoder arms, or a character-level P300 decoder.
- Predictive information is decoder-dependent. It is not total brain-state
  information, and improved scores after compression do not establish increased
  true mutual information.
- Small or negative subject-independent MI baselines can make retention ratios
  uninformative. Use the absolute cross-entropy diagnostics in that case.
- Subject bootstrap intervals concern the observed pilot and fitted evaluation
  procedure; they do not constitute a powered population noninferiority study.
- Digital downsampling, electrode removal, and requantization do not validate
  hardware energy savings or low-resolution ADC performance.
- Geometry-based missing-channel reconstruction and fixed decoder choices are
  part of the evaluated pipeline and must be retained in its interpretation.

Software tests and synthetic execution should pass on the target PC first. The
first real-data run remains the necessary check of the actual released files,
network access, and the execution environment. No synthetic figures are EEG results.
