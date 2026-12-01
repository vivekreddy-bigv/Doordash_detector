"""Train a YOLO26 detector on the dataset in data/.

Two modes:

1. Normal training (default). The recipe the nano model was first trained with ("training_1" in the old notes),
   starting from Ultralytics' COCO-pretrained weights, which are downloaded automatically the first time.
       python train.py                       # YOLO26n (nano)
       python train.py --model yolo26m.pt    # YOLO26m (medium)

2. Hard-example fine-tune (--hard). Continues from an existing checkpoint:
   a. Runs that model over every training image (same rules as evaluate.py: NMS-free head, conf 0.30 for the nano
      model, a prediction is correct at IoU >= 0.30 with a box of the same class).
   b. Ranks the images by error rate, (FP + FN) / (TP + FP + FN), and keeps the worst --hard-fraction (default 25%).
      Images without any error are never picked.
   c. Puts those images in a second folder, data/hard/ (hard links, so no extra disk space), and trains on both
      folders: data/train/ + data/hard/. The hard images are therefore seen twice per epoch, everything else once.
   d. Fine-tunes with the recipe of the earlier hard-example run ("training_5 A"): 60 epochs, lr0 0.0003, lrf 0.05,
      1 warm-up epoch, close_mosaic 20, no early stopping.
       python train.py --hard --model models/yolo26n_best.pt
       python train.py --hard --model models/yolo26n_best.pt --mine-only     # just build data/hard and the list

Results go to runs/<name>/ (weights/best.pt and weights/last.pt). Score a new model with:
    python evaluate.py --models models/production_yolo26m.pt runs/<name>/weights/last.pt
"""

import argparse
import csv
import os
import shutil
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"

RECIPE = dict(  # training_1: shared by both modes
    workers=8,
    cache="ram",  # the images are large; caching on disk would need about 87 GB
    amp=True,
    optimizer="AdamW",
    cos_lr=True,
    weight_decay=0.001,
    box=8.0, cls=1.0, dfl=1.5,
    # augmentation: no flips (text on tags and labels must stay readable), light colour and geometry changes
    mosaic=1.0, scale=0.5, translate=0.1, degrees=3.0, shear=2.0, perspective=0.0005,
    fliplr=0.0, flipud=0.0, hsv_h=0.0, hsv_s=0.3, hsv_v=0.3,
)
FROM_COCO = dict(epochs=300, lr0=0.001, lrf=0.01, warmup_epochs=5, close_mosaic=30, patience=100)
HARD_FT = dict(epochs=60, lr0=0.0003, lrf=0.05, warmup_epochs=1, warmup_bias_lr=0.0, close_mosaic=20, patience=0)


def mine(model_path, conf, head, fraction, out_dir):
    """Score every training image with the model and return the per-image error table, worst first."""
    import numpy as np
    import torch
    from ultralytics import YOLO
    from ultralytics.data.augment import LetterBox
    from ultralytics.utils.metrics import box_iou
    from ultralytics.utils.ops import scale_boxes
    from ultralytics.utils.patches import imread

    import evaluate as E

    items = E.load_val(DATA / "train" / "images")
    model = YOLO(model_path).model.to(E.DEVICE).eval()
    model = model.half() if E.HALF else model.float()
    e2e = E.set_head(model, head)
    lb = LetterBox(new_shape=(E.IMGSZ, E.IMGSZ), auto=True, stride=32)
    names = list(model.names.values()) if isinstance(model.names, dict) else list(model.names)

    rows, t0 = [], time.time()
    with torch.inference_mode():
        for i, it in enumerate(items):
            im = imread(it["file"])
            if im is None:
                print(f"  skipped (unreadable): {it['file']}")
                continue
            x = lb(image=im)[..., ::-1].transpose(2, 0, 1)
            x = torch.from_numpy(np.ascontiguousarray(x)).to(E.DEVICE)[None]
            x = (x.half() if E.HALF else x.float()) / 255
            y = model(x)
            det = E.run_nms(y[0] if isinstance(y, (list, tuple)) else y, conf, E.NMS_IOU, e2e)
            if len(det):
                det[:, :4] = scale_boxes(x.shape[2:], det[:, :4], it["shape"])
            det = det.cpu()
            pcls, gcls = det[:, 5].numpy().astype(int), it["cls"]
            iou = box_iou(torch.from_numpy(it["boxes"]), det[:, :4]).numpy() if len(gcls) and len(det) else np.zeros((len(gcls), len(det)))
            tp = E.match(iou * (gcls[:, None] == pcls[None]), [E.MATCH_IOU], len(det))[:, 0]
            row = {"image": Path(it["file"]).name, "gt": len(gcls), "tp": int(tp.sum()), "fp": int((~tp).sum()), "fn": int(len(gcls) - tp.sum())}
            for c, n in enumerate(names):
                row[f"fp_{n}"] = int((~tp & (pcls == c)).sum())
                row[f"fn_{n}"] = int((gcls == c).sum() - (tp & (pcls == c)).sum())
            denom = row["tp"] + row["fp"] + row["fn"]
            row["error_rate"] = (row["fp"] + row["fn"]) / denom if denom else 0.0
            rows.append(row)
            if (i + 1) % 250 == 0:
                print(f"  mined {i + 1}/{len(items)} images ({time.time() - t0:.0f} s)", flush=True)

    rows.sort(key=lambda r: -r["error_rate"])
    n_hard = min(int(round(fraction * len(rows))), sum(1 for r in rows if r["fp"] + r["fn"] > 0))
    for k, r in enumerate(rows):
        r["selected"] = int(k < n_hard)
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "mining.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    sel = rows[:n_hard]
    tot = lambda rs, k: sum(r[k] for r in rs)
    print(f"\nMined {len(rows)} train images with {Path(model_path).name} (conf {conf}, head {head}):")
    print(f"  all images:      TP {tot(rows, 'tp')}, FP {tot(rows, 'fp')}, FN {tot(rows, 'fn')}; "
          f"{sum(1 for r in rows if r['fp'] + r['fn'] > 0)} images have at least one error")
    print(f"  selected (worst {fraction:.0%}): {n_hard} images, error rate >= {sel[-1]['error_rate']:.3f}; "
          f"they hold {tot(sel, 'fp')} of the FPs ({tot(sel, 'fp') / max(1, tot(rows, 'fp')):.0%}) and "
          f"{tot(sel, 'fn')} of the FNs ({tot(sel, 'fn') / max(1, tot(rows, 'fn')):.0%})")
    for n in names:
        print(f"    {n:<14} FP {tot(sel, 'fp_' + n):>5} of {tot(rows, 'fp_' + n):>5}   FN {tot(sel, 'fn_' + n):>5} of {tot(rows, 'fn_' + n):>5}")
    return sel


def build_hard_folder(selected):
    """data/hard/images + labels as hard links to the training files."""
    hard = DATA / "hard"
    if hard.exists():
        shutil.rmtree(hard)
    (hard / "images").mkdir(parents=True)
    (hard / "labels").mkdir()
    for r in selected:
        img = DATA / "train" / "images" / r["image"]
        lab = DATA / "train" / "labels" / (img.stem + ".txt")
        os.link(img, hard / "images" / img.name)
        os.link(lab, hard / "labels" / lab.name)
    return hard


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="yolo26n.pt", help="starting weights: yolo26n.pt, yolo26m.pt or a checkpoint")
    ap.add_argument("--data", default=str(ROOT / "data.yaml"))
    ap.add_argument("--epochs", type=int, default=None, help="default: 300 (normal) or 60 (--hard)")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--name", default=None, help="run folder name")
    ap.add_argument("--hard", action="store_true", help="hard-example fine-tune from --model on data/train + data/hard")
    ap.add_argument("--hard-fraction", type=float, default=0.25, help="share of train images to treat as hard")
    ap.add_argument("--mine-conf", type=float, default=0.30, help="conf used when mining")
    ap.add_argument("--mine-head", choices=["e2e", "nms", "native"], default="e2e")
    ap.add_argument("--mine-only", action="store_true", help="build data/hard and the mining table, then stop")
    ap.add_argument("--remine", action="store_true", help="mine again even if this run already has a mining result")
    args = ap.parse_args()

    import yaml
    from ultralytics import YOLO

    stamp = time.strftime("%Y%m%d_%H%M")
    import torch
    device = 0 if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")

    def resolved(cfg, out_path):
        """Write a copy of the dataset file with an absolute path, so the repo can live anywhere."""
        root = Path(cfg["path"])
        cfg["path"] = str(root if root.is_absolute() else ROOT / root)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        yaml.safe_dump(cfg, open(out_path, "w"), sort_keys=False)
        return out_path

    if args.hard:
        name = args.name or f"{Path(args.model).stem}-hardft-{stamp}"
        run_dir = ROOT / "runs" / name
        data_yaml = run_dir / "data_hard.yaml"
        if data_yaml.exists() and (DATA / "hard" / "images").is_dir() and not args.remine:
            print(f"Reusing the mining in {run_dir} and {DATA / 'hard'} (pass --remine to mine again)")
        else:
            selected = mine(args.model, args.mine_conf, args.mine_head, args.hard_fraction, run_dir)
            hard = build_hard_folder(selected)
            cfg = yaml.safe_load(open(args.data))
            cfg["train"] = ["train/images", "hard/images"]  # two folders: every train image once, hard images again
            resolved(cfg, data_yaml)
            print(f"\nHard folder: {hard} ({len(selected)} images). Dataset file: {data_yaml}")
        if args.mine_only:
            return
        schedule = dict(HARD_FT)
    else:
        name = args.name or f"{Path(args.model).stem}-{args.imgsz}-{stamp}"
        data_yaml = resolved(yaml.safe_load(open(args.data)), ROOT / "runs" / name / "data.yaml")
        schedule = dict(FROM_COCO)
    if args.epochs:
        schedule["epochs"] = args.epochs

    YOLO(args.model).train(data=str(data_yaml), imgsz=args.imgsz, batch=args.batch, device=device, project=str(ROOT / "runs"),
                           name=name, exist_ok=True, **RECIPE, **schedule)


if __name__ == "__main__":
    main()
