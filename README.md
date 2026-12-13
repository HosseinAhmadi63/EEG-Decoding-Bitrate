# More Electrodes or More Bits per Sample? EEG Decoding at a Fixed Bitrate

Analysis software, derived results, and reproducibility instructions for the study by Hossein Ahmadi, Daniel Alexandru Cazacu, Christian Dellisanti, Serena Celano, and Luca Mesin.

The study compares two equal-byte-count electroencephalography (EEG) streams at a nominal 8 kbit/s sample payload. It tests predictive utility on 44 participants held out from development and compares decoder performance with reconstruction error.

## Verify the manuscript results

Use Python 3.12. From the repository root, create a virtual environment and activate it.

On macOS or Linux:

```sh
python3.12 -m venv .venv
source .venv/bin/activate
```

On Windows Command Prompt:

```bat
py -3.12 -m venv .venv
.venv\Scripts\activate.bat
```

Install the pinned dependencies, verify the archived tests and summaries, and regenerate all figures. The verification and plotting steps use the included tables and run offline. The detailed calibration diagnostics are a gzip-compressed CSV. Decompress the file or read it directly with pandas.

```sh
python -m pip install -r figures_code/requirements.txt
python data/verify_results.py
python figures_code/rebuild_figures.py --output-dir regenerated_figures
```

Figure 1 regenerates the Holm-adjusted p-values for a post hoc family of three two-sided participant-level sign-flip tests at 8 kbit/s. The archived primary results retain the prespecified directional tests for SSVEP and P300.

| Path | Contents |
|---|---|
| `data/confirmation/` | Paired differences, tests, session and participant scores, and rate, distortion, and calibration tables (detailed diagnostics in `calibration_diagnostics.csv.gz`) |
| `data/topography/` | Session, participant, and group scalp features |
| `figures_code/` | Plotting code and pinned dependencies |
| `provenance/` | Frozen protocol, completed-run records, and scalp replay staging script |
| `software/` | Browseable source and Windows launchers for all four experimental stages |

`SHA256SUMS.txt` lists the SHA-256 digest of each supplied file. The public source omits workstation paths and the original freeze timestamp. The analysis configuration and random seeds required for numerical reproduction are retained. The 11 frozen confirmation source files, four scalp source files, and scientific data files retain their recorded content. `provenance/integrity.json` identifies the original software archive fingerprints and files edited for this release. The compiled LaTeX manuscript and Supplementary Figure S1 are distributed separately.

## Replay the scalp analysis from public EEG

The original scalp software checks the completed confirmation run, the saved codec settings and audit records, and the numerical runtime. Its `START_HERE.txt` describes the Windows launchers. Use CPython 3.12.10 with the pinned libraries in `software/requirements-lock-py312.txt`. The lab used 64-bit Windows and the versions in `provenance/confirmation/environment.portable.json`.

From the archive root, install the pinned replay dependencies into the chosen environment and run the staging command with its interpreter.

```text
python -m pip install -r software/requirements-lock-py312.txt
python provenance/prepare_replay.py --destination replay
```

This copies the confirmation and scalp software into `replay`, restores the 3,216 evidence files, and records the interpreter path used by the scalp launchers. Choose an empty destination. The model manifest records the 24 decoder fits. Scalp replay uses the saved quantizers, epoch audits, and receiver preprocessing.

Obtain the 264 original MAT files for participants 11–54 from OpenBMI. The catalogue in `provenance/confirmation/test_data_manifest.portable.json` lists each source URL, relative filename, byte count, and SHA-256. Place each recording at its `relative_path` under `replay/openbmi_confirmation/data/openbmi_confirmation`. Together the 264 originals occupy about 182 GB (170 GiB). [OpenBMI recordings and dataset record](https://doi.org/10.5524/100542)

In `replay/openbmi_topography`, run `01_CHECK_SETUP.bat`, `02_RUN_TOPOGRAPHY.bat`, and `03_PACKAGE_RESULTS.bat` in order. The replay checks 2,112 serialized streams against their recorded byte counts and hashes. It writes the regenerated scalp tables, figures, and replay audit under `results/topography`.

## Refit and evaluate the confirmation models from public EEG

The Windows source directories contain a numbered workflow for a fresh run. Copy the `openbmi_pilot`, `openbmi_stage2`, and `openbmi_confirmation` directories from `software/` into a separate writable workspace as siblings. Start with each release's `START_HERE.txt` and use the recorded versions in its dependency lockfile. The compact pilot setup uses the package index to install dependencies. The stage-2 release includes the status-file fix and the confirmation release includes the Windows path-test fix used in the lab run.

1. Run the pilot setup with CPython 3.12.10, then install `software/requirements-lock-py312.txt` into the resulting pilot environment. Continue the pilot workflow to obtain the development recordings for participants 1–10.
2. Run the stage-2 workflow to reproduce the 19-condition development study. Its completed results provide the connection input for the confirmation release.
3. Run confirmation launchers 01–07 in order. They freeze the configuration, fit 24 task-by-representation pipelines using participants 1–10, and evaluate participants 11–54 with the fixed models. The results archive contains the session scores, paired participant differences, codec and epoch audits, and confirmation predictions.

The archived scalp replay targets the original completed run and its recorded fingerprints. A fresh model fit can produce different serialized model hashes on another numerical runtime or hardware configuration. Use the staged replay inputs above to replay the published scalp analysis against the original confirmation records. The table verification and figure workflow is the fast route for checking the manuscript results.

## Cite the study

Use [CITATION.cff](CITATION.cff) for this software release. Cite the OpenBMI recordings separately using [doi:10.5524/100542](https://doi.org/10.5524/100542).
