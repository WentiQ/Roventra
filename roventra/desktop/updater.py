"""GitHub Releases auto-updater with Antigravity-style 'Restart to Update' flow."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import urllib.error
import urllib.request

from packaging.version import InvalidVersion, Version

from roventra import __version__

GITHUB_REPO = "WentiQ/Roventra"
GITHUB_LATEST_RELEASE_API = f"https://api.github.com/repos/{GITHUB_REPO}/releases/latest"
PREFERRED_ASSET_NAMES = (
    "ROVENTRA_Control_Centre.exe",
    "ROVENTRA_Setup.exe",
    "ROVENTRA_Installer.exe",
)


@dataclass(frozen=True)
class UpdateInfo:
    """Result of checking GitHub Releases for a newer ROVENTRA version."""

    current_version: str
    latest_version: str
    is_update_available: bool
    release_notes: str = ""
    download_url: str | None = None
    asset_name: str | None = None
    html_url: str = f"https://github.com/{GITHUB_REPO}/releases"
    error: str | None = None


def parse_version_safe(tag: str) -> Version:
    """Parse a release tag like 'v1.2.0' or '1.2.0' into a packaging.version.Version."""
    cleaned = tag.strip().lstrip("vV")
    try:
        return Version(cleaned)
    except InvalidVersion:
        return Version("0.0.0")


def _pick_exe_asset(assets: list[dict]) -> tuple[str | None, str | None]:
    """Select the best Windows .exe asset from a GitHub Release assets list."""
    by_name = {str(a.get("name", "")): a for a in assets}
    for pref in PREFERRED_ASSET_NAMES:
        if pref in by_name:
            return pref, str(by_name[pref].get("browser_download_url", "")) or None
    for a in assets:
        name = str(a.get("name", ""))
        if name.lower().endswith(".exe"):
            return name, str(a.get("browser_download_url", "")) or None
    return None, None


def check_for_updates(
    current_version: str = __version__,
    api_url: str = GITHUB_LATEST_RELEASE_API,
    timeout: float = 6.0,
) -> UpdateInfo:
    """Query GitHub Releases API to check whether a newer ROVENTRA release is available."""
    req = urllib.request.Request(
        api_url,
        headers={
            "Accept": "application/vnd.github+json",
            "User-Agent": f"ROVENTRA-Control-Centre/{current_version}",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            return UpdateInfo(
                current_version=current_version,
                latest_version=current_version,
                is_update_available=False,
                release_notes="No published GitHub Releases yet.",
            )
        return UpdateInfo(
            current_version=current_version,
            latest_version=current_version,
            is_update_available=False,
            error=f"Update check failed (HTTP {exc.code})",
        )
    except Exception as exc:
        return UpdateInfo(
            current_version=current_version,
            latest_version=current_version,
            is_update_available=False,
            error=f"Offline or unreachable: {exc}",
        )

    latest_tag = str(payload.get("tag_name", current_version))
    latest_clean = latest_tag.lstrip("vV")
    is_newer = parse_version_safe(latest_tag) > parse_version_safe(current_version)
    asset_name, download_url = _pick_exe_asset(payload.get("assets", []))
    return UpdateInfo(
        current_version=current_version,
        latest_version=latest_clean,
        is_update_available=is_newer,
        release_notes=str(payload.get("body", "")).strip(),
        download_url=download_url,
        asset_name=asset_name,
        html_url=str(payload.get("html_url", f"https://github.com/{GITHUB_REPO}/releases")),
    )


def download_update(
    update_info: UpdateInfo,
    dest_dir: Path | None = None,
    progress_cb: Callable[[int], None] | None = None,
    timeout: float = 30.0,
) -> Path:
    """Download the new release .exe to a staging directory with percentage progress."""
    if not update_info.download_url:
        raise ValueError("No downloadable .exe asset URL in release.")

    target_dir = dest_dir or (Path(tempfile.gettempdir()) / "roventra_updates")
    target_dir.mkdir(parents=True, exist_ok=True)
    filename = update_info.asset_name or "ROVENTRA_Control_Centre_new.exe"
    dest_path = target_dir / filename

    req = urllib.request.Request(
        update_info.download_url,
        headers={"User-Agent": f"ROVENTRA-Control-Centre/{update_info.current_version}"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        total = int(resp.headers.get("Content-Length", "0") or "0")
        downloaded = 0
        chunk_size = 64 * 1024
        with dest_path.open("wb") as fh:
            while True:
                chunk = resp.read(chunk_size)
                if not chunk:
                    break
                fh.write(chunk)
                downloaded += len(chunk)
                if progress_cb is not None and total > 0:
                    progress_cb(min(100, int(100 * downloaded / total)))

    if progress_cb is not None:
        progress_cb(100)
    return dest_path


def create_windows_restart_updater_script(
    current_exe: Path,
    new_exe: Path,
    pid: int,
    script_path: Path | None = None,
) -> Path:
    """Write a self-replacing Windows batch updater that swaps the .exe and relaunches it."""
    bat_path = script_path or (Path(tempfile.gettempdir()) / "roventra_apply_update.bat")
    bat_content = (
        "@echo off\r\n"
        "setlocal\r\n"
        f"set PID={pid}\r\n"
        ":waitloop\r\n"
        'tasklist /FI "PID eq %PID%" 2>NUL | find /I "%PID%" >NUL\r\n'
        "if not errorlevel 1 (\r\n"
        "  timeout /t 1 /nobreak >NUL\r\n"
        "  goto waitloop\r\n"
        ")\r\n"
        f'move /y "{new_exe}" "{current_exe}" >NUL\r\n'
        f'start "" "{current_exe}"\r\n'
        'del "%~f0"\r\n'
    )
    bat_path.write_text(bat_content, encoding="utf-8")
    return bat_path


def apply_update_and_restart(downloaded_exe: Path) -> bool:
    """Spawn the Windows restart-updater script and signal caller to exit cleanly."""
    if getattr(sys, "frozen", False):
        current_exe = Path(sys.executable).resolve()
        if downloaded_exe.name.lower().endswith(("setup.exe", "installer.exe")):
            subprocess.Popen([str(downloaded_exe)], close_fds=True)
            return True
        bat = create_windows_restart_updater_script(
            current_exe=current_exe,
            new_exe=downloaded_exe.resolve(),
            pid=os.getpid(),
        )
        creation_flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        subprocess.Popen(["cmd.exe", "/c", str(bat)], creationflags=creation_flags, close_fds=True)
        return True

    # Running from Python source (dev mode): launch downloaded exe directly
    subprocess.Popen([str(downloaded_exe)], close_fds=True)
    return True


def create_desktop_shortcut(
    target_exe: Path,
    icon_path: Path,
    shortcut_name: str = "ROVENTRA Control Centre",
    create_start_menu: bool = True,
) -> list[Path]:
    """Create Windows Desktop (and optional Start Menu) .lnk shortcuts using PowerShell COM."""
    created: list[Path] = []
    locations = [Path.home() / "Desktop" / f"{shortcut_name}.lnk"]
    if create_start_menu:
        start_dir = Path.home() / "AppData" / "Roaming" / "Microsoft" / "Windows" / "Start Menu" / "Programs"
        if start_dir.exists():
            locations.append(start_dir / f"{shortcut_name}.lnk")

    for lnk in locations:
        ps = (
            "$ws = New-Object -ComObject WScript.Shell; "
            f"$s = $ws.CreateShortcut('{str(lnk)}'); "
            f"$s.TargetPath = '{str(target_exe)}'; "
            f"$s.WorkingDirectory = '{str(target_exe.parent)}'; "
            f"$s.IconLocation = '{str(icon_path)},0'; "
            "$s.Description = 'ROVENTRA Autonomous Robotics Mission Control Centre'; "
            "$s.Save()"
        )
        creation_flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        subprocess.run(
            ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", ps],
            check=True,
            creationflags=creation_flags,
        )
        created.append(lnk)
    return created
