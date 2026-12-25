"""App icon generator and frozen-executable resource path helpers."""

from __future__ import annotations

import math
from pathlib import Path
import sys

from PIL import Image, ImageDraw


def get_app_data_dir() -> Path:
    """Return writable user data directory for persistent brain & logs."""
    if getattr(sys, "frozen", False):
        base = Path.home() / "AppData" / "Local" / "ROVENTRA"
        base.mkdir(parents=True, exist_ok=True)
        return base
    return Path.cwd()


def get_brain_path() -> Path:
    """Return persistent brain JSON path (works both in dev and installed .exe)."""
    path = get_app_data_dir() / "logs" / "qraezev_brain.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def get_icon_path() -> Path:
    """Locate bundled or local ROVENTRA .ico file, generating it if missing."""
    if getattr(sys, "frozen", False):
        meipass = Path(getattr(sys, "_MEIPASS", Path(sys.executable).parent))
        bundled = meipass / "roventra_icon.ico"
        if bundled.exists():
            return bundled
    local = Path(__file__).resolve().parent / "roventra_icon.ico"
    if not local.exists():
        generate_app_icon(local)
    return local


def generate_app_icon(ico_path: Path, png_path: Path | None = None) -> Path:
    """Generate a high-resolution multi-size ROVENTRA Mission Control .ico file."""
    size = 256
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    # Rounded dark aerospace badge
    margin = 10
    draw.rounded_rectangle(
        [margin, margin, size - margin, size - margin],
        radius=52,
        fill=(11, 17, 32, 255),
        outline=(56, 189, 248, 255),
        width=6,
    )

    cx, cy = size // 2, size // 2

    # Outer cyan LiDAR sweep rings
    for r, alpha in ((92, 95), (66, 140), (40, 180)):
        draw.ellipse(
            [cx - r, cy - r, cx + r, cy + r],
            outline=(56, 189, 248, alpha),
            width=3,
        )

    # LiDAR rays radiating from center
    for deg in range(0, 360, 30):
        rad = math.radians(deg)
        x2 = cx + int(88 * math.cos(rad))
        y2 = cy + int(88 * math.sin(rad))
        draw.line([(cx, cy), (x2, y2)], fill=(45, 212, 191, 95), width=2)

    # Neural DAG edges (translucent electric blue)
    nodes = [
        (cx - 58, cy - 42),
        (cx + 56, cy - 48),
        (cx + 64, cy + 36),
        (cx - 52, cy + 52),
        (cx, cy - 72),
    ]
    for i in range(len(nodes)):
        for j in range(i + 1, len(nodes)):
            draw.line([nodes[i], nodes[j]], fill=(59, 130, 246, 150), width=3)

    # Red Qraezev failure-solution neurons
    for nx, ny in nodes:
        draw.ellipse([nx - 10, ny - 10, nx + 10, ny + 10], fill=(220, 38, 38, 255), outline=(254, 202, 202, 255), width=2)

    # Central rover core + forward heading indicator
    draw.ellipse([cx - 24, cy - 24, cx + 24, cy + 24], fill=(14, 165, 233, 255), outline=(224, 242, 254, 255), width=4)
    draw.line([(cx, cy), (cx + 28, cy - 12)], fill=(250, 204, 21, 255), width=5)

    ico_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(
        ico_path,
        format="ICO",
        sizes=[(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)],
    )
    if png_path is not None:
        png_path.parent.mkdir(parents=True, exist_ok=True)
        img.save(png_path, format="PNG")
    return ico_path
