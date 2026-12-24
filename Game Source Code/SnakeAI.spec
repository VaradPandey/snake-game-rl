# -*- mode: python ; coding: utf-8 -*-


a = Analysis(
    ['C:/Users/novap/Downloads/BlazelMage/Code/Reinforcement Learning/Snake Game/Game Source Code/main.py'],
    pathex=['C:/Users/novap/Downloads/BlazelMage/Code/Reinforcement Learning/Snake Game/Game Source Code'],
    binaries=[],
    datas=[('C:/Users/novap/Downloads/BlazelMage/Code/Reinforcement Learning/Snake Game/Game Source Code/Graphics', 'Graphics'), ('C:/Users/novap/Downloads/BlazelMage/Code/Reinforcement Learning/Snake Game/Game Source Code/assets/ai_models.npz', 'assets')],
    hiddenimports=[],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=['torch', 'torchvision', 'torchaudio', 'stable_baselines3', 'sb3_contrib', 'gymnasium', 'tensorboard', 'scipy', 'matplotlib', 'pandas', 'PIL', 'tkinter', '_tkinter', 'pytest', 'unittest', 'pydoc', 'doctest', 'IPython', 'jupyter', 'sympy', 'numba', 'llvmlite'],
    noarchive=False,
    optimize=2,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.datas,
    [('O', None, 'OPTION'), ('O', None, 'OPTION')],
    name='SnakeAI',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    upx_exclude=[],
    runtime_tmpdir=None,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon=['C:/Users/novap/Downloads/BlazelMage/Code/Reinforcement Learning/Snake Game/Game Source Code/assets/snake_icon.ico'],
)
