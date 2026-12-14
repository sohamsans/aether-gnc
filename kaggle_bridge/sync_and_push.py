"""Local-to-Kaggle Cloud Execution Automation: packages repo, pushes to Kaggle T4 GPU, polls, and downloads artifacts."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
JOB_DIR = ROOT / "kaggle_jobs" / "aether_train"
ARTIFACTS_DIR = ROOT / "artifacts"


def package_kaggle_job(kaggle_username: str) -> None:
    if JOB_DIR.exists():
        shutil.rmtree(JOB_DIR)
    JOB_DIR.mkdir(parents=True, exist_ok=True)

    for folder in ["configs", "core", "actuators", "ai_gnc"]:
        shutil.copytree(ROOT / folder, JOB_DIR / folder)
    shutil.copy2(ROOT / "ai_gnc" / "train_kaggle.py", JOB_DIR / "train_kaggle.py")

    meta = json.loads((ROOT / "kaggle_bridge" / "kernel-metadata.template.json").read_text(encoding="utf-8"))
    meta["id"] = f"{kaggle_username}/aether-gnc-train"
    (JOB_DIR / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[KaggleBridge] Packaged job in {JOB_DIR}")


def push_and_wait(kaggle_username: str, poll_sec: int = 30) -> None:
    package_kaggle_job(kaggle_username)
    subprocess.run([sys.executable, "-m", "kaggle", "kernels", "push", "-p", str(JOB_DIR)], check=True)
    kernel_id = f"{kaggle_username}/aether-gnc-train"

    while True:
        res = subprocess.run([sys.executable, "-m", "kaggle", "kernels", "status", kernel_id], capture_output=True, text=True, check=True)
        print("[KaggleBridge]", res.stdout.strip())
        if "complete" in res.stdout.lower():
            break
        if "error" in res.stdout.lower() or "cancel" in res.stdout.lower():
            raise RuntimeError(f"Kaggle kernel failed: {res.stdout}")
        time.sleep(poll_sec)

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    subprocess.run([sys.executable, "-m", "kaggle", "kernels", "output", kernel_id, "-p", str(ARTIFACTS_DIR)], check=True)
    print(f"[KaggleBridge] Downloaded artifacts to {ARTIFACTS_DIR}")


if __name__ == "__main__":
    import sys
    user = sys.argv[1] if len(sys.argv) > 1 else "YOUR_KAGGLE_USERNAME"
    if user == "YOUR_KAGGLE_USERNAME":
        print("Usage: python kaggle_bridge/sync_and_push.py <your_kaggle_username>")
    else:
        push_and_wait(user)
