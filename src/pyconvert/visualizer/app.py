"""Visualiser application bootstrap/entry point (Qt platform setup).

Excluded from mypy checking (see ``pyproject.toml``).
"""

from __future__ import annotations

import os
import sys
from pathlib import Path


# On macOS, Qt's QDir scanner cannot enumerate .dylib files under TCC-protected
# user directories (Desktop, Documents, ~/Library) when the launching process lacks
# the entitlement. Copy the platform plugins to /tmp/pyconvert_qt_<version>/ and
# point QT_QPA_PLATFORM_PLUGIN_PATH there before QApplication is created.
def _ensure_qt_plugin_path() -> None:
    if "QT_QPA_PLATFORM_PLUGIN_PATH" in os.environ:
        return
    try:
        import shutil

        import PySide6 as _ps6

        src_dir = Path(_ps6.__file__).parent / "Qt" / "plugins" / "platforms"
        if not src_dir.is_dir():
            return
        # /tmp is readable by Qt's scanner even when TCC restricts user directories.
        tmp_dir = Path("/tmp") / f"pyconvert_qt_{_ps6.__version__}"
        tmp_dir.mkdir(parents=True, exist_ok=True)
        for dylib in src_dir.glob("*.dylib"):
            dst = tmp_dir / dylib.name
            if not dst.exists() or dst.stat().st_size != dylib.stat().st_size:
                # shutil.copy rather than copy2, so the copy gets a fresh mtime:
                # Qt's scanner on macOS blocks files with the pip-install mtime.
                shutil.copy(str(dylib), str(dst))
        os.environ["QT_QPA_PLATFORM_PLUGIN_PATH"] = str(tmp_dir)
    except Exception:
        pass


_ensure_qt_plugin_path()

# E402: these imports must follow _ensure_qt_plugin_path(), which sets
# QT_QPA_PLATFORM_PLUGIN_PATH before any Qt library is loaded.
from PySide6 import QtWidgets  # noqa: E402

from pyconvert.case import Case  # noqa: E402
from pyconvert.visualizer.data_adapters import VisualizerDataAdapter  # noqa: E402
from pyconvert.visualizer.main_window import VisualizerMainWindow  # noqa: E402
from pyconvert.visualizer.models import ViewerDataBundle  # noqa: E402


def launch_viewer(bundle: ViewerDataBundle) -> int:
    """Show the visualizer window for a pre-built ``ViewerDataBundle``.

    Args:
        bundle: All data to display (CT, masks, dose, plan).

    Returns:
        Qt application exit code (0 when the window is closed normally).
    """
    app = QtWidgets.QApplication.instance()
    owns_app = app is None
    if app is None:
        app = QtWidgets.QApplication(sys.argv)

    qss_path = Path(__file__).with_name("theme.qss")
    if qss_path.exists():
        app.setStyleSheet(qss_path.read_text(encoding="utf-8"))

    win = VisualizerMainWindow(bundle=bundle)
    win.show()

    if owns_app:
        return app.exec()
    return 0


def launch_from_processed_dir(case_dir: Path) -> int:
    """Launch the visualizer directly from a preprocessed NIfTI case directory.

    Args:
        case_dir: Path to the directory produced by the preprocessing pipeline.

    Returns:
        Qt application exit code.
    """
    bundle = VisualizerDataAdapter.from_processed_directory(Path(case_dir))
    return launch_viewer(bundle)


def launch_from_case(case: Case, uid: str | None = None, use_preprocessed: bool = True) -> int:
    """Launch the visualizer from a loaded ``Case`` object.

    Args:
        case: The RT case to visualize.
        uid: Optional SOP Instance UID to select a specific modality instance.
        use_preprocessed: If ``True`` (default), prefer preprocessed ``grid_data``
            arrays when available. Set to ``False`` to display raw DICOM arrays
            even if preprocessing has already been run.

    Returns:
        Qt application exit code.
    """
    bundle = VisualizerDataAdapter.from_case(case, uid=uid, use_preprocessed=use_preprocessed)
    return launch_viewer(bundle)
