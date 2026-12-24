"""Build an optimized standalone Windows executable (SnakeAI.exe) via PyInstaller."""

from __future__ import annotations

from pathlib import Path
import shutil
import subprocess
import sys

_GAME_DIR = Path(__file__).resolve().parent.parent
_ASSETS_DIR = _GAME_DIR / "assets"
_GRAPHICS_DIR = _GAME_DIR / "Graphics"
_DIST_DIR = _GAME_DIR / "dist"
_WORK_DIR = _GAME_DIR / "build_pyinstaller"

_EXCLUDES: tuple[str, ...] = (
    "torch",
    "torchvision",
    "torchaudio",
    "stable_baselines3",
    "sb3_contrib",
    "gymnasium",
    "tensorboard",
    "scipy",
    "matplotlib",
    "pandas",
    "PIL",
    "tkinter",
    "_tkinter",
    "pytest",
    "unittest",
    "pydoc",
    "doctest",
    "IPython",
    "jupyter",
    "sympy",
    "numba",
    "llvmlite",
)


def _ensure_ico() -> Path | None:
    """Create a multi-resolution .ico from Graphics/apple.png for the .exe icon."""
    png_path = _GRAPHICS_DIR / "apple.png"
    ico_path = _ASSETS_DIR / "snake_icon.ico"
    if not png_path.exists():
        return None
    try:
        from PIL import Image

        img = Image.open(png_path).convert("RGBA")
        _ASSETS_DIR.mkdir(parents=True, exist_ok=True)
        img.save(
            ico_path,
            format="ICO",
            sizes=[(16, 16), (32, 32), (48, 48), (64, 64), (128, 128)],
        )
        return ico_path
    except Exception:
        return None


def build_executable() -> Path:
    """Run PyInstaller --onefile --windowed --optimize 2 and return the output .exe path."""
    ai_weights = _ASSETS_DIR / "ai_models.npz"
    if not ai_weights.exists():
        raise FileNotFoundError(
            f"Missing {ai_weights}. Run Game Source Code/tools/export_ai_models.py first."
        )

    _DIST_DIR.mkdir(parents=True, exist_ok=True)
    if _WORK_DIR.exists():
        shutil.rmtree(_WORK_DIR, ignore_errors=True)

    cmd: list[str] = [
        sys.executable,
        "-m",
        "PyInstaller",
        "--noconfirm",
        "--clean",
        "--onefile",
        "--windowed",
        "--optimize",
        "2",
        "--name",
        "SnakeAI",
        "--paths",
        str(_GAME_DIR),
        "--distpath",
        str(_DIST_DIR),
        "--workpath",
        str(_WORK_DIR),
        "--specpath",
        str(_GAME_DIR),
        "--add-data",
        f"{_GRAPHICS_DIR};Graphics",
        "--add-data",
        f"{ai_weights};assets",
    ]

    ico_path = _ensure_ico()
    if ico_path is not None:
        cmd.extend(["--icon", str(ico_path)])

    for mod in _EXCLUDES:
        cmd.extend(["--exclude-module", mod])

    cmd.append(str(_GAME_DIR / "main.py"))

    print("Running:", " ".join(cmd))
    subprocess.run(cmd, check=True)

    # Remove intermediate PyInstaller work directory to keep repository clean.
    if _WORK_DIR.exists():
        shutil.rmtree(_WORK_DIR, ignore_errors=True)

    exe_path = _DIST_DIR / "SnakeAI.exe"
    if not exe_path.exists():
        raise FileNotFoundError(f"Expected output executable not found at {exe_path}")

    size_mb = exe_path.stat().st_size / (1024.0 * 1024.0)
    print(f"Built optimized executable: {exe_path} ({size_mb:.2f} MB)")
    return exe_path


if __name__ == "__main__":
    build_executable()
