"""The macOS backend must start when macOS returns a font record without ``_items``.

ltx-core pulls in matplotlib, which scans the system fonts at import and crashes on that
record (Lightricks/LTX-Desktop#218). ``ltx2_server.py`` turns the scan off.
"""

from __future__ import annotations

import ast
import os
import subprocess
import sys
from pathlib import Path

import pytest

BACKEND_DIR = Path(__file__).parent.parent

FONT_RECORD_WITHOUT_ITEMS = (
    '<?xml version="1.0" encoding="UTF-8"?><plist version="1.0"><array><dict>'
    "<key>_dataType</key><string>SPFontsDataType</string>"
    "</dict></array></plist>"
)


def _imported_packages(node: ast.stmt) -> list[str]:
    if isinstance(node, ast.Import):
        return [alias.name.split(".")[0] for alias in node.names]
    if isinstance(node, ast.ImportFrom):
        return [(node.module or "").split(".")[0]]
    return []


# CI has no macOS runner, so this source check is the only guard that runs there.
def test_font_settings_are_not_moved_below_an_import_that_can_load_matplotlib() -> None:
    source = (BACKEND_DIR / "ltx2_server.py").read_text(encoding="utf-8")
    # server_utils.win_dll_search must run first and imports only the standard library.
    safe = sys.stdlib_module_names | {"server_utils"}
    tree = ast.parse(source)
    first_unsafe_import = next(
        node.lineno for node in tree.body if any(name not in safe for name in _imported_packages(node))
    )

    for setting in ("MPL_IGNORE_SYSTEM_FONTS", "MPLCONFIGDIR"):
        lines = [node.lineno for node in ast.walk(tree) if isinstance(node, ast.Constant) and node.value == setting]
        assert lines, f"ltx2_server.py does not set {setting}"
        assert min(lines) < first_unsafe_import, f"{setting} is set too late"


@pytest.mark.skipif(sys.platform != "darwin", reason="matplotlib runs system_profiler only on macOS")
def test_server_does_not_crash_on_a_font_record_without_items(tmp_path: Path) -> None:
    calls = tmp_path / "calls"
    record = tmp_path / "record.plist"
    record.write_text(FONT_RECORD_WITHOUT_ITEMS, encoding="utf-8")
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    profiler = bin_dir / "system_profiler"
    profiler.write_text(f'#!/bin/sh\necho called >> "{calls}"\ncat "{record}"\n', encoding="utf-8")
    profiler.chmod(0o755)
    home = tmp_path / "home"
    home.mkdir()

    env = {k: v for k, v in os.environ.items() if k not in ("MPL_IGNORE_SYSTEM_FONTS", "MPLCONFIGDIR")}
    env["PATH"] = f"{bin_dir}{os.pathsep}{env.get('PATH', '')}"
    env["HOME"] = str(home)
    env["LTX_APP_DATA_DIR"] = str(tmp_path / "app-data")

    result = subprocess.run(
        [sys.executable, "-c", "import ltx2_server"],
        cwd=BACKEND_DIR,
        env=env,
        capture_output=True,
        text=True,
        timeout=180,
    )

    assert result.returncode == 0, result.stderr
    assert not calls.exists(), "matplotlib still scans the system fonts"
    assert not (home / ".matplotlib").exists(), "the short font list leaked into the shared cache"
