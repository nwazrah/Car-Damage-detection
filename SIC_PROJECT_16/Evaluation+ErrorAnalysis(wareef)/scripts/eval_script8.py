from ultralytics import YOLO
import argparse, json, os
from pathlib import Path

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True, help="Path to .pt weights")
    ap.add_argument("--data",    required=True, help="Path to data.yaml")
    ap.add_argument("--split",   default="val", choices=["val","test"])
    args = ap.parse_args()

    model = YOLO(args.weights)
    results = model.val(data=args.data, split=args.split, plots=True, save_json=True)

    # Collect metrics
    metrics = {
        "mAP50-95": float(results.box.map),
        "mAP50": float(results.box.map50),
        "precision": float(results.box.mp),
        "recall": float(results.box.mr)
    }

    print("\n=== Metrics ===")
    for k,v in metrics.items():
        print(f"{k}: {v:.4f}")

    # Save metrics JSON alongside weights
    out_path = Path(args.weights).parent / f"metrics_{args.split}.json"
    with open(out_path, "w") as f:
        json.dump(metrics, f, indent=2)
    print("Saved metrics to", out_path)

if __name__ == "__main__":
    main()
