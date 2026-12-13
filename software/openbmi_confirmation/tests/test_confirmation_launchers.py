"""Static Windows portability checks where a Windows runtime is unavailable.

These cover the source-selection and quoting boundary that keeps the old
environment usable, and the frozen phase order before confirmation EEG use.
"""
from pathlib import Path
import re

import yaml


PACKAGE = Path(__file__).resolve().parents[1]
NUMBERED = [
    "01_CONNECT_EXISTING_SETUP.bat", "02_CHECK_SOFTWARE.bat", "03_PLAN_AND_FREEZE.bat",
    "04_FIT_FROZEN_MODELS.bat", "05_DOWNLOAD_ADDITIONAL_DATA.bat",
    "06_RUN_CONFIRMATION.bat", "07_PACKAGE_RESULTS.bat", "08_REFRESH_REPORT.bat",
]


def _read(name):
    return (PACKAGE / name).read_bytes().decode("ascii")


def _commands(name):
    return re.findall(r"-m openbmi_pilot ([a-z-]+)", _read(name))


def test_launchers_have_genuine_crlf_without_escape_control_characters():
    files = [PACKAGE / name for name in NUMBERED] + [PACKAGE / "RUN_CONFIRMATION_ONE_WORKER.bat"]
    for path in files:
        data = path.read_bytes()
        data.decode("ascii")
        assert b"\r\n" in data, path.name
        assert b"\n" not in data.replace(b"\r\n", b""), path.name
        assert not any(byte < 32 and byte not in (9, 10, 13) for byte in data), path.name


def test_existing_interpreter_and_new_source_are_selected_without_reinstallation():
    for name in NUMBERED[1:] + ["RUN_CONFIRMATION_ONE_WORKER.bat"]:
        text = _read(name)
        assert 'set "PYTHONPATH=%CD%"' in text
        assert 'set /p "PILOT_PY="<"_python_path.txt"' in text
        assert 'if not exist "%PILOT_PY%" goto missing_connection' in text
        assert "setlocal DisableDelayedExpansion" in text
        assert "chcp 65001" in text
        for line in text.splitlines():
            if " -m " in line:
                assert line.startswith('"%PILOT_PY%" -m '), line
        assert "pip install" not in text
        assert "--force" not in text


def test_frozen_phase_order_precedes_confirmation_download_and_evaluation():
    assert _commands("03_PLAN_AND_FREEZE.bat") == ["audit-training", "plan", "freeze"]
    assert _commands("04_FIT_FROZEN_MODELS.bat") == ["fit"]
    assert _commands("05_DOWNLOAD_ADDITIONAL_DATA.bat") == ["download"]
    assert _commands("06_RUN_CONFIRMATION.bat") == ["evaluate"]
    assert _commands("07_PACKAGE_RESULTS.bat") == ["report", "bundle"]
    assert _commands("08_REFRESH_REPORT.bat") == ["report"]
    assert _commands("RUN_CONFIRMATION_ONE_WORKER.bat") == ["evaluate"]
    assert "--jobs 1" in _read("RUN_CONFIRMATION_ONE_WORKER.bat")
    # A software exercise must use generated-data config, not the new real cohort.
    assert "demo --config configs/demo.yaml" in _read("02_CHECK_SOFTWARE.bat")
    assert "configs/full.yaml" not in _read("02_CHECK_SOFTWARE.bat")


def test_connection_quotes_stage2_paths_and_uses_the_stage2_saved_interpreter():
    text = _read("01_CONNECT_EXISTING_SETUP.bat")
    assert 'set "CONFIRM_STAGE2_ROOT=%~dp0..\\openbmi_stage2"' in text
    assert 'set /p "PILOT_PY="<"%CONFIRM_STAGE2_ROOT%\\_python_path.txt"' in text
    assert '"%PILOT_PY%" confirmation_bootstrap.py "%CONFIRM_STAGE2_ROOT%\\."' in text
    assert 'set "CONFIRM_STAGE2_ROOT=%CONFIRM_STAGE2_ROOT:"=%"' in text
    assert "pip install" not in text


def test_documented_panel_and_population_match_the_frozen_full_configuration():
    config = yaml.safe_load((PACKAGE / "configs/full.yaml").read_text(encoding="utf-8"))
    documented = re.findall(r"^\| `([^`]+)` \|", (PACKAGE / "README.md").read_text(), re.MULTILINE)
    # Launcher table also contains backtick filenames. Only scientific rows are relevant.
    documented = [name for name in documented if not name.endswith(".bat")]
    assert set(documented) == set(config["configurations"])
    assert len(documented) == 8
    assert config["training_subjects"] == list(range(1, 11))
    assert config["test_subjects"] == list(range(11, 55))
    assert config["sessions"] == [1, 2]
    assert config["paradigms"] == ["MI", "SSVEP", "ERP"]
    assert set(config["training_subjects"]).isdisjoint(config["test_subjects"])
    assert len(config["configurations"]) * len(config["paradigms"]) == 24
    assert len(config["test_subjects"]) * len(config["configurations"]) * len(config["paradigms"]) == 1056
def test_documented_return_filename_matches_actual_report_bundle():
    import ast
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    tree = ast.parse((root / "openbmi_pilot/confirmation_report.py").read_text())
    function = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "make_bundle")
    names = {node.value for node in ast.walk(function) if isinstance(node, ast.Constant)
             and isinstance(node.value, str) and node.value.endswith(".zip")}
    assert names == {"bring_back_confirmation_results.zip"}
    for name in ["README.md", "START_HERE.txt", "07_PACKAGE_RESULTS.bat"]:
        assert next(iter(names)) in (root / name).read_text()

