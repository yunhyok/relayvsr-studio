"""Application entry point."""

from __future__ import annotations

import logging
import os
import sys
from logging.handlers import RotatingFileHandler

from .. import APP_NAME, __version__
from ..paths import app_home, logs_dir


def _setup_logging() -> None:
    folder = logs_dir()
    folder.mkdir(parents=True, exist_ok=True)
    handler = RotatingFileHandler(folder / "studio.log", maxBytes=2_000_000, backupCount=3, encoding="utf-8")
    logging.basicConfig(level=logging.INFO, handlers=[handler, logging.StreamHandler(sys.stderr)], format="%(asctime)s %(levelname)s %(name)s: %(message)s")


def _dark_palette(app) -> None:
    from PySide6.QtGui import QColor, QPalette

    palette = QPalette()
    base = QColor(30, 32, 36)
    panel = QColor(39, 42, 48)
    text = QColor(228, 230, 235)
    accent = QColor(86, 156, 255)
    palette.setColor(QPalette.ColorRole.Window, base)
    palette.setColor(QPalette.ColorRole.WindowText, text)
    palette.setColor(QPalette.ColorRole.Base, panel)
    palette.setColor(QPalette.ColorRole.AlternateBase, base)
    palette.setColor(QPalette.ColorRole.ToolTipBase, panel)
    palette.setColor(QPalette.ColorRole.ToolTipText, text)
    palette.setColor(QPalette.ColorRole.Text, text)
    palette.setColor(QPalette.ColorRole.Button, panel)
    palette.setColor(QPalette.ColorRole.ButtonText, text)
    palette.setColor(QPalette.ColorRole.BrightText, QColor(255, 90, 90))
    palette.setColor(QPalette.ColorRole.Highlight, accent)
    palette.setColor(QPalette.ColorRole.HighlightedText, QColor(255, 255, 255))
    palette.setColor(QPalette.ColorRole.PlaceholderText, QColor(140, 145, 155))
    palette.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.Text, QColor(120, 124, 130))
    palette.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.ButtonText, QColor(120, 124, 130))
    palette.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.WindowText, QColor(120, 124, 130))
    app.setPalette(palette)
    app.setStyleSheet(
        """
        QGroupBox { border: 1px solid #3a3f47; border-radius: 6px; margin-top: 10px; padding-top: 6px; }
        QGroupBox::title { subcontrol-origin: margin; left: 10px; padding: 0 4px; color: #9fb3d1; }
        QProgressBar { border: 1px solid #3a3f47; border-radius: 4px; text-align: center; height: 18px; }
        QProgressBar::chunk { background-color: #569cff; border-radius: 3px; }
        QPushButton { padding: 5px 12px; border-radius: 4px; border: 1px solid #3a3f47; background: #2f333a; }
        QPushButton:hover { background: #3a3f48; }
        QPushButton:disabled { color: #777; }
        QPushButton#primary { background: #2f6fd6; border-color: #2f6fd6; color: white; font-weight: 600; }
        QPushButton#primary:hover { background: #3b7ee6; }
        QPushButton#danger { background: #7a2e2e; border-color: #7a2e2e; color: white; }
        QListWidget, QPlainTextEdit, QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox { border: 1px solid #3a3f47; border-radius: 4px; padding: 2px; }
        QLabel#muted { color: #9aa3b2; }
        QLabel#title { font-size: 18px; font-weight: 600; }
        """
    )


def _create_application(argv: list[str]):
    from PySide6.QtCore import Qt
    from PySide6.QtGui import QIcon
    from PySide6.QtWidgets import QApplication

    from ..paths import bundle_dir

    QApplication.setHighDpiScaleFactorRoundingPolicy(Qt.HighDpiScaleFactorRoundingPolicy.PassThrough)
    app = QApplication(argv)
    app.setApplicationName(APP_NAME)
    app.setApplicationVersion(__version__)
    app.setOrganizationName("RelayVSR Studio")
    app.setStyle("Fusion")
    _dark_palette(app)
    for candidate in (bundle_dir() / "relayvsr_studio" / "app" / "resources" / "icon.ico", bundle_dir() / "resources" / "icon.ico"):
        if candidate.is_file():
            app.setWindowIcon(QIcon(str(candidate)))
            break
    return app


def _lock_single_instance():
    """Hold a lock for the lifetime of the process; None when another instance already holds it.

    Two instances would share one queue file and one GPU. A lock left by a crashed instance is
    recognised by its process id and taken over.
    """
    from PySide6.QtCore import QLockFile

    home = app_home()
    home.mkdir(parents=True, exist_ok=True)
    lock = QLockFile(str(home / "studio.lock"))
    lock.setStaleLockTime(0)  # the lock lives as long as the application, not for a fixed time
    return lock if lock.tryLock(100) else None


def self_test(report: str | None = None) -> int:
    """Build the whole GUI without a display and exercise it once.

    The installer build runs this on the frozen bundle (``"RelayVSR Studio.exe" --self-test result.txt``)
    to catch a bundle that cannot start: a missing module, resource or Qt plugin. Nothing of the
    user's is read or written; the application folder is a temporary one.
    """
    import tempfile
    import traceback

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    result, code = "", 1
    with tempfile.TemporaryDirectory(prefix="relayvsr-selftest-") as home:
        os.environ["RELAYVSR_HOME"] = home  # before anything computes a default path
        try:
            from pathlib import Path

            from ..bootstrap.envmgr import EnvironmentManager
            from ..paths import is_frozen
            from .i18n import set_language, tr
            from .main_window import MainWindow
            from .settings import Settings, load_queue

            app = _create_application([sys.argv[0]])
            for language in ("ko", "en"):
                set_language(language)
                assert tr("Queue")
            settings = Settings()
            envmgr = EnvironmentManager(settings.env_path(), settings.scratch_path())
            window = MainWindow(settings, envmgr, check_environment=False)
            window.show()
            clip = Path(home) / "clip.mp4"
            clip.write_bytes(b"")
            window.add_paths([str(clip)])
            assert window.queue.count() == 1 and load_queue() == [str(clip)], "queue"
            window._show_gpus([{"index": 0, "name": "GPU A", "uuid": "GPU-a", "total_gib": 16}, {"index": 1, "name": "GPU B", "uuid": "GPU-b", "total_gib": 16}])
            assert window.gpu_combo.count() == 3, "gpu list"
            assert envmgr.lock_file().is_file(), "engine requirements"
            dialog = window.open_setup()
            for _ in range(20):
                app.processEvents()
            dialog.close()
            window.close()
            window.shutdown()
            details = ""
            if is_frozen():  # what the first run needs must be inside the bundle
                wheel = envmgr.app_wheel()
                assert wheel is not None, "engine wheel missing from the bundle"
                details = f" wheel={wheel.name} uv={envmgr.uv_executable(download=False).name}"
            result, code = f"OK {APP_NAME} {__version__}{details}", 0
        except BaseException:  # noqa: BLE001 - everything goes into the report
            result = "FAILED\n" + traceback.format_exc()
    if report:
        with open(report, "w", encoding="utf-8") as handle:
            handle.write(result + "\n")
    elif sys.stderr is not None:  # a windowed build has no console
        sys.stderr.write(result + "\n")
    return code


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv if argv is None else argv)
    if "--self-test" in argv:
        position = argv.index("--self-test")
        return self_test(argv[position + 1] if len(argv) > position + 1 else None)
    _setup_logging()
    log = logging.getLogger("relayvsr_studio.app")
    log.info("%s %s starting", APP_NAME, __version__)
    from PySide6.QtWidgets import QMessageBox

    from ..bootstrap.envmgr import EnvironmentManager
    from .i18n import set_language, tr
    from .main_window import MainWindow
    from .settings import Settings

    app = _create_application(argv)
    settings = Settings.load()
    set_language(settings.language)
    lock = _lock_single_instance()
    if lock is None:
        question = tr("RelayVSR Studio is already running. A second window would share its queue and its GPU. Start it anyway?")
        if QMessageBox.question(None, APP_NAME, question, defaultButton=QMessageBox.StandardButton.No) != QMessageBox.StandardButton.Yes:
            return 0
    envmgr = EnvironmentManager(settings.env_path(), settings.scratch_path(), settings.gpu or None)
    window = MainWindow(settings, envmgr)
    window.show()
    code = app.exec()
    window.shutdown()
    if lock is not None:
        lock.unlock()
    return code


if __name__ == "__main__":
    sys.exit(main())
