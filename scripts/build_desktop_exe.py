"""Build standalone ROVENTRA_Control_Centre.exe and ROVENTRA_Setup.exe via PyInstaller."""

from __future__ import annotations

from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from roventra.desktop.assets import generate_app_icon

EXCLUDED_MODULES = [
    "PySide6.QtWebEngineCore",
    "PySide6.QtWebEngineWidgets",
    "PySide6.QtWebEngineQuick",
    "PySide6.QtPdf",
    "PySide6.QtPdfWidgets",
    "PySide6.Qt3DCore",
    "PySide6.Qt3DRender",
    "PySide6.QtQuick",
    "PySide6.QtQml",
    "PySide6.QtMultimedia",
    "PySide6.QtSql",
    "PySide6.QtTest",
    "pytest",
]


def run_cmd(cmd: list[str]) -> None:
    print("RUN:", " ".join(cmd))
    subprocess.run(cmd, cwd=str(ROOT), check=True)


def main() -> None:
    ico_path = ROOT / "roventra" / "desktop" / "roventra_icon.ico"
    png_path = ROOT / "docs" / "assets" / "roventra_icon.png"
    generate_app_icon(ico_path, png_path=png_path)
    print(f"Generated app icon: {ico_path}")

    py = sys.executable

    # 1. Build standalone ROVENTRA_Control_Centre.exe
    cmd_app = [
        py,
        "-m",
        "PyInstaller",
        "--noconfirm",
        "--clean",
        "--onefile",
        "--windowed",
        "--name",
        "ROVENTRA_Control_Centre",
        "--icon",
        str(ico_path),
        "--add-data",
        f"{ico_path};.",
        "--hidden-import",
        "matplotlib.backends.backend_qtagg",
    ]
    for mod in EXCLUDED_MODULES:
        cmd_app.extend(["--exclude-module", mod])
    cmd_app.append(str(ROOT / "roventra" / "desktop" / "app.py"))
    run_cmd(cmd_app)

    app_exe = ROOT / "dist" / "ROVENTRA_Control_Centre.exe"
    if not app_exe.exists():
        raise FileNotFoundError(f"Expected built exe at {app_exe}")
    print(f"Built App EXE: {app_exe} ({app_exe.stat().st_size / (1024 * 1024):.1f} MB)")

    # 2. Build ROVENTRA_Setup.exe (installs app to %LOCALAPPDATA%\ROVENTRA + Desktop icon)
    cmd_setup = [
        py,
        "-m",
        "PyInstaller",
        "--noconfirm",
        "--clean",
        "--onefile",
        "--windowed",
        "--name",
        "ROVENTRA_Setup",
        "--icon",
        str(ico_path),
        "--add-data",
        f"{ico_path};.",
        "--add-data",
        f"{app_exe};.",
        "--exclude-module",
        "PySide6",
        "--exclude-module",
        "matplotlib",
        "--exclude-module",
        "numpy",
        "--exclude-module",
        "pygame",
        str(ROOT / "roventra" / "desktop" / "installer_gui.py"),
    ]
    run_cmd(cmd_setup)

    setup_exe = ROOT / "dist" / "ROVENTRA_Setup.exe"
    print(f"Built Installer EXE: {setup_exe} ({setup_exe.stat().st_size / (1024 * 1024):.1f} MB)")


if __name__ == "__main__":
    main()
