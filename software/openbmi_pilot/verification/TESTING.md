# Verification performed before delivery

Date: 3 November 2026. Local execution: macOS arm64, Python 3.12.14.

- **60 automated tests passed.** Coverage includes MAT loading and class mapping,
  chronological sample/label pairing, resumable downloads, synthetic-data
  provenance/resume, exact 8/16-bit streams, CRC/truncation rejection, rate/padding
  accounting, distributed PSD windows, epoch boundaries, rank-deficient decoding,
  grouped calibration, information metrics, stale-result filtering and bundles.
- **Complete generated-data pipeline passed:** four participants, one day,
  all three paradigms, all four representations, 12 outer LOSO folds / 48
  condition evaluations. Both serial and two-worker execution completed.
  The report, prediction files, waveform previews and results archive were generated.
- **Resume passed:** running the same generated-data experiment again reused
  completed folds and unchanged input files.
- **Original real-file checks passed for MI, SSVEP and ERP**, participant 1,
  day 1. Resulting epoch shapes were `(100, 62, 1000)`, `(100, 62, 1000)`, and
  `(1980, 62, 250)` respectively, with expected class counts and finite values.
  The real ERP source had 33 out-of-order adjacent event pairs; stable pairwise
  sorting retained all labels and is now explicitly audited.
- **Real ERP serialization/reconstruction passed** for the reference and all
  three compressed conditions. Labels and native event samples matched after
  reconstruction. Each compressed stream measured about 16.200 kbit/s including
  framing and padding for that recording (16 kbit/s sample payload).
- **Windows dependency resolution passed:** pip resolved every requirement from
  the supplied local Windows x86-64 / CPython 3.12 wheelhouse with no package
  index. Numbered Windows launchers were reviewed for paths, CRLF line endings,
  Python selection and failure handling. Linux launcher passed a syntax check.

## What has not been claimed

The full ten-person pilot was outside this verification run. Real-file checks are
format/serialization checks, not subject-held-out EEG performance results.
No GPU or neural decoder was tested or is required by this pilot.

This verification reviewed the Windows batch files statically. Run `02_CHECK_SOFTWARE.bat` and the quick real-data pilot first.

The local two-worker run exited successfully after writing all outputs, then
the bundled macOS Python runtime printed a resource-tracker cleanup warning at
interpreter shutdown. The serial run and resume completed successfully. This
host-specific warning is not a Windows validation result.

Matplotlib/Pyparsing emitted deprecation warnings during the test suite; all
tests passed. Generated reports and PNGs were visually checked. Example reports
are explicitly labelled as synthetic software checks, not neuroscience results.

See the adjacent JSON files for real source hashes, original shapes, dtype
conversion, event ordering and codec ledgers. Original EEG files are not included.
