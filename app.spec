# -*- mode: python ; coding: utf-8 -*-
from PyInstaller.utils.hooks import collect_all, copy_metadata


def _is_test_entry(name: str) -> bool:
    """True if `name` (a dotted module name or a file path) looks like it
    belongs to a package's own test suite — huge dead weight we never run."""
    lowered = name.lower().replace("\\", ".").replace("/", ".")
    parts = lowered.split(".")
    if "tests" in parts or "test" in parts:
        return True
    if any(p.startswith("test_") for p in parts):
        return True
    if "conftest" in parts:
        return True
    return False


datas = [
    ("app.py", "."),
    ("pages", "pages"),
    ("core", "core"),
    ("models", "models"),
    ("sample_data", "sample_data"),
    ("assets", "assets"),
    ("footer.html", "."),
    (".streamlit", ".streamlit"),
]
binaries = []
hiddenimports = []

# Packages with dynamic imports / native extensions / data files that
# PyInstaller's static analysis won't find on its own.
heavy_packages = [
    "streamlit", "torch", "prophet", "cmdstanpy", "lightgbm", "xgboost",
    "catboost", "shap", "umap", "sklearn", "scipy", "statsmodels",
    "linearmodels", "arch", "lifelines", "plotly", "mlxtend", "pandas",
    "numpy", "numba", "llvmlite", "narwhals",
]
for pkg in heavy_packages:
    try:
        d, b, h = collect_all(pkg)
        datas += [e for e in d if not _is_test_entry(e[0]) and not _is_test_entry(e[1])]
        binaries += [e for e in b if not _is_test_entry(e[0]) and not _is_test_entry(e[1])]
        hiddenimports += [m for m in h if not _is_test_entry(m)]
    except Exception:
        pass

# Distribution metadata some libs look up via importlib.metadata at runtime.
for dist in ["streamlit", "numpy", "pandas", "scikit-learn", "scipy"]:
    try:
        datas += copy_metadata(dist)
    except Exception:
        pass

excludes = [
    "torch.testing",
    "torch.onnx",
    "torch.utils.tensorboard",
    "torch.ao.pruning._experimental",
    "tensorflow",
    "tensorboard",
    "catboost.widget",
    "IPython",
    "jupyter",
    "notebook",
    "pytest",
    "_pytest",
]

a = Analysis(
    ["launcher.py"],
    pathex=[],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=excludes,
    noarchive=False,
)

# Safety net: strip any test-suite modules/data/binaries that hidden-import
# resolution or per-package hooks pulled back in despite the pre-filtering
# above (each package's hooks run independently of the loop that built
# `datas`/`binaries`/`hiddenimports`, so they can reintroduce test dirs).
a.pure = [e for e in a.pure if not _is_test_entry(e[0])]
a.datas = [e for e in a.datas if not _is_test_entry(e[0]) and not _is_test_entry(e[1])]
a.binaries = [e for e in a.binaries if not _is_test_entry(e[0]) and not _is_test_entry(e[1])]

pyz = PYZ(a.pure, a.zipped_data)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="UEH-DS",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=True,
    icon=None,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.zipfiles,
    a.datas,
    strip=False,
    upx=False,
    name="UEH-DS",
)
