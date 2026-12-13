# Release verification

Release: OpenBMI stage 2, version 2.0.0, 4 November 2026.

- 202 automated tests passed, zero failed. Rendering dependencies emitted
  580 Pyparsing deprecation warnings; these were not numerical failures.
- The complete 19-condition menu ran for MI, SSVEP, and ERP on generated signals:
  four participants, one session, one held-out person per paradigm, two workers.
  All 57 condition evaluations and four fixed calibration outputs completed.
- An ordinary restart preserved every completed condition and prediction file.
  Removing one completion record rebuilt that condition alone, preserved the
  other 56, and reproduced the prediction bytes.
- The original primary logistic probabilities were reproduced exactly for all
  three paradigms and the native reference plus three original 16-kbit/s cases:
  12 comparisons, maximum probability difference 0.0, on generated data.
- A genuine OpenBMI ERP recording (participant 1, session 1) reused the original
  source cache and reference epochs. No new cache was needed; all 15 old cache
  files retained their original sizes and modification timestamps.
- The results archive passed CRC checks and contains 57 test-prediction arrays,
  protocol/configurations/source, reports and audits, while excluding raw EEG,
  caches, large models, and training out-of-fold score arrays.
- Diagnostic figures were inspected, and the example report is self-contained.
  Generated-signal examples are explicitly labelled as software checks.

## Limits of this verification

Execution was on macOS with Python 3.12 and the pinned core dependencies, not
on a Windows machine. The eight Windows launchers were reviewed for CMD syntax,
CRLF endings, quoted paths, correct source selection, and error handling.
The supplied real-data check validates compatibility on the execution host.
The full 10-person, two-session experiment was outside this verification run.

The host's bundled Python runtime emitted an ignored multiprocessing cleanup
exception after the successful two-worker run had completed and returned exit
code zero. All numerical outputs, completeness checks, ZIP checks, and later
single-worker restart checks passed. This host-specific message has not been
verified on Windows during these checks.

Synthetic results validate software operation; they are not EEG findings.
The real-recording cache check validates reuse, not held-out decoder accuracy.

## Included evidence

- `unit_test_summary.json` and `test_environment.json`
- `final_integration_check.json`
- `real_cache_reuse_check.json`
- `original_logistic_equivalence.json`

Run `02_CHECK_SOFTWARE.bat` to repeat the tests and generated-data
exercise in its existing environment. Then run `03_CHECK_EXISTING_DATA.bat` and
`04_RUN_REAL_CHECK.bat` before the full experiment. SHA-256 file hashes are in
the package root's `PACKAGE_MANIFEST_SHA256.txt`.
