from __future__ import annotations

import importlib
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent


REQUIRED = [
    ("fastapi", "fastapi>=0.115,<1.0"),
    ("uvicorn", "uvicorn[standard]>=0.30,<1.0"),
    ("numpy", "numpy>=1.26,<3"),
    ("scipy", "scipy>=1.13,<2"),
    ("tensorflow", "tensorflow>=2.20,<2.22"),
]


def check_missing():
    missing = []

    for module_name, pip_spec in REQUIRED:
        try:
            importlib.import_module(module_name)
            print(f"[OK] {module_name}")
        except Exception as exc:
            print(f"[MISSING] {module_name}: {exc}")
            missing.append(pip_spec)

    return missing


def install(packages):
    if not packages:
        return

    print("")
    print("Installing only missing packages...")
    print("This does NOT create a new conda environment.")

    command = [
        sys.executable,
        "-m",
        "pip",
        "install",
        "--disable-pip-version-check",
        *packages,
    ]

    result = subprocess.run(command, cwd=ROOT)

    if result.returncode != 0:
        print("")
        print("[ERROR] Package installation failed.")
        print("Copy the last error lines and send them to ChatGPT.")
        raise SystemExit(result.returncode)


def main():
    print("==============================================")
    print(" SoundAlert FAST STABLE")
    print("==============================================")
    print("Python:", sys.executable)
    print("Version:", sys.version.split()[0])
    print("No new conda environment will be created.")
    print("")

    missing = check_missing()

    if missing:
        install(missing)

        # Verify in a NEW Python process so newly installed packages
        # are guaranteed to be visible.
        command = [
            sys.executable,
            str(ROOT / "quick_start.py"),
            "--verified-restart",
        ]
        raise SystemExit(
            subprocess.call(command, cwd=ROOT)
        )

    print("")
    print("All required packages are ready.")
    print("Starting SoundAlert...")
    print("Open: http://127.0.0.1:8000")
    print("")

    import runpy
    runpy.run_path(
        str(ROOT / "run.py"),
        run_name="__main__",
    )


if __name__ == "__main__":
    main()
