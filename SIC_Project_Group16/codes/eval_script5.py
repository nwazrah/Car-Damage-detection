#!/usr/bin/env python3
"""
eval_script5.py
Run YOLOv5 validation or test on a weights file and export artifacts.

"""

import os
import argparse
import subprocess
import shutil
from pathlib import Path


def ensure_repo(repo_dir: str):
    """
    Ensure YOLOv5 repo exists. If not, try to clone a stable tag.
    """
    repo = Path(repo_dir)
    if repo.exists() and (repo / "val.py").exists():
        print(f"[info] YOLOv5 repo found at: {repo_dir}")
        return

    print(f"[info] YOLOv5 repo not found at {repo_dir}. Attempting to clone...")
    # Minimal, safe clone of a known stable tag. You can change tag if needed.
    cmd = [
        "bash", "-lc",
        f"cd /content && rm -rf yolov5 && "
        f"git clone -b v7.0 https://github.com/ultralytics/yolov5 && "
        f"cd yolov5 && pip install -r requirements.txt"
    ]
    subprocess.run(cmd, check=True)
    print("[info] YOLOv5 cloned and requirements installed.")


def run_val(
    weights: str,
    data_yaml: str,
    split: str = "val",          # 'val' or 'test'
    imgsz: int = 640,
    batch_size: int = 16,
    device: str = "0",
    project: str = "runs_y5",
    name: str = "baseline_val",
    repo_dir: str = "/content/yolov5",
    export_dir: str | None = None,
):
   
    val_py = str(Path(repo_dir) / "val.py")
    if not Path(val_py).exists():
        raise FileNotFoundError(f"val.py not found at {val_py}. Check --repo-dir")

    cmd = [
        "/usr/bin/python3", val_py,
        "--weights", str(weights),
        "--data", str(data_yaml),
        "--task", str(split),       
        "--imgsz", str(imgsz),   
        "--batch-size", str(batch_size), 
        "--device", str(device),
        "--save-json",
        "--project", str(project),
        "--name", str(name),
        "--exist-ok",
    ]

    print("Running:", " ".join(cmd))
    subprocess.run(cmd, check=True)

    # Source results folder produced by val.py
    src_dir = Path(project) / name
    if not src_dir.exists():
        print(f"[warn] Expected results dir not found: {src_dir}")
    else:
        print(f"[info] Results saved under: {src_dir.resolve()}")

    # Optionally copy results to Drive for persistence
    if export_dir:
        export_dir = Path(export_dir)
        export_dir.mkdir(parents=True, exist_ok=True)
        print(f"[info] Copying results to: {export_dir}")
        shutil.copytree(src_dir, export_dir, dirs_exist_ok=True)
        # Convenience: bubble up top files if you want
        for fn in ["predictions.json", "results.txt"]:
            p = src_dir / fn
            if p.exists():
                shutil.copy2(p, export_dir / fn)
        print("[info] Export complete.")


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", type=str, required=True, help="Path to best.pt")
    ap.add_argument("--data", type=str, required=True, help="Path to data.yaml")
    ap.add_argument("--split", type=str, default="val", choices=["val", "test"], help="Which split to evaluate")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--device", type=str, default="0", help="GPU id or 'cpu'")
    ap.add_argument("--project", type=str, default="runs_y5")
    ap.add_argument("--name", type=str, default="baseline_val")
    ap.add_argument("--repo-dir", type=str, default="/content/yolov5", help="Folder that contains val.py")
    ap.add_argument("--export-dir", type=str, default=None, help="Optional folder to copy artifacts to")
    return ap.parse_args()


def main():
    args = parse_args()

    # Make sure YOLOv5 repo is present (and requirements installed)
    ensure_repo(args.repo_dir)

    run_val(
        weights=args.weights,
        data_yaml=args.data,
        split=args.split,
        imgsz=args.imgsz,
        batch_size=args.batch_size,
        device=args.device,
        project=args.project,
        name=args.name,
        repo_dir=args.repo_dir,
        export_dir=args.export_dir,
    )


if __name__ == "__main__":
    main()
