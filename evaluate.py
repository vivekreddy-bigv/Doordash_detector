"""Evaluate YOLO models on the validation set: accuracy per class and inference time.

Accuracy (same rules as the project's earlier reports):
  - Precision / recall / F1 at one confidence threshold per model, NMS IoU 0.50. The nano model uses a fixed 0.30
    (MODEL_CONF below); other models get the threshold that gives them the highest pooled F1 (searched from 0.05 to
    0.70 in steps of 0.01), as in the earlier report. A prediction is correct when it
    overlaps a ground-truth box of the same class with IoU >= 0.30 (greedy one-to-one matching, as in Ultralytics).
    "pooled" adds up TP / FP / FN over all classes; "mean of classes" averages the per-class numbers.
  - mAP50 and mAP50-95 from all predictions down to conf 0.001.
  - FP16 on an NVIDIA GPU (FP32 on Apple MPS or CPU), image size 640, rectangular letterbox, up to 500 boxes per image.
  - Every model runs with the same head (--head): by default YOLO26's NMS-free one-to-one head ("e2e"). YOLO26
    checkpoints carry both heads; "nms" uses the one-to-many head + NMS, "native" keeps whatever the checkpoint
    was saved with.

Inference time (same method as the earlier report):
  - Batch 1 (FP16 on NVIDIA, FP32 on Mac / CPU), through Ultralytics' predict(), so it includes preprocessing, the network and post-processing.
  - Images are decoded and resized to 640x640 in RAM first, so disk speed does not count.
  - Warm-up, then every image is timed 3 times and its median kept. The table shows the median over all images.
  - Charts comparing the production YOLO26m with the nano model are saved as PNGs next to each set's tables
    (compare_overall.png, compare_per_class.png, compare_speed_size.png).
  - Also batch-16 throughput (network + post-processing per image, images already on the GPU). At batch 1 the GPU
    mostly waits on kernel launches, so a nano and a medium model take about the same time; batch 16 shows the real
    difference in compute.

Usage:
    python evaluate.py                                     # every model in models/ on every data/val*/ set
    python evaluate.py --models models/yolo26n_best.pt     # one model
    python evaluate.py --conf 0.25                         # fixed conf for the models without a MODEL_CONF entry
    python evaluate.py --model-conf yolo26n_best.pt=0.35   # change one model's conf
    python evaluate.py --val-dir data/val_m/images         # just one val set (labels in data/val_m/labels)
    python evaluate.py --head nms                          # one-to-many head + NMS for every model
"""

import argparse
import json
import statistics
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from PIL import Image
from ultralytics import YOLO
from ultralytics.data.augment import LetterBox
from ultralytics.data.utils import IMG_FORMATS, exif_size
from ultralytics.utils import nms
from ultralytics.utils.metrics import ap_per_class, box_iou
from ultralytics.utils.ops import scale_boxes
from ultralytics.utils.patches import imread
from ultralytics.utils.torch_utils import get_flops

ROOT = Path(__file__).resolve().parent
if torch.cuda.is_available():
    DEVICE = torch.device("cuda")
elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
    DEVICE = torch.device("mps")  # Apple silicon GPU
else:
    DEVICE = torch.device("cpu")
HALF = DEVICE.type == "cuda"  # FP16 on NVIDIA GPUs; FP32 on Apple MPS and CPU
PRECISION = "FP16" if HALF else "FP32"


def device_name():
    if DEVICE.type == "cuda":
        return torch.cuda.get_device_name(0)
    if DEVICE.type == "mps":
        import platform
        return f"Apple MPS ({platform.machine()}, macOS {platform.mac_ver()[0]})"
    import platform
    return f"CPU ({platform.processor() or platform.machine()})"


def sync():
    if DEVICE.type == "cuda":
        torch.cuda.synchronize()
    elif DEVICE.type == "mps":
        torch.mps.synchronize()


def dataset_root(cfg):
    """data.yaml's path, resolved against the repo folder when it is relative."""
    p = Path(cfg["path"])
    return p if p.is_absolute() else ROOT / p
IOU_50_95 = np.linspace(0.5, 0.95, 10)
NMS_IOU = 0.50
MAP_CONF, MAP_NMS_IOU = 0.001, 0.70
MATCH_IOU = 0.30
IMGSZ = 640
MAX_DET = 500
MODEL_CONF = {"yolo26n_best.pt": 0.30}  # fixed confidence thresholds per model; models not listed use --conf


def load_val(val_dir):
    """Image paths, original sizes and ground-truth boxes (xyxy in original pixels). Labels are in ../labels."""
    items = []
    for f in sorted(Path(val_dir).iterdir()):
        if f.suffix.lower().lstrip(".") not in IMG_FORMATS:
            continue
        w, h = exif_size(Image.open(f))
        lf = f.parent.parent / "labels" / (f.stem + ".txt")
        rows = np.loadtxt(lf, ndmin=2, dtype=np.float32) if lf.exists() and lf.stat().st_size else np.zeros((0, 5), np.float32)
        xc, yc, bw, bh = rows[:, 1] * w, rows[:, 2] * h, rows[:, 3] * w, rows[:, 4] * h
        boxes = np.stack([xc - bw / 2, yc - bh / 2, xc + bw / 2, yc + bh / 2], 1) if len(rows) else np.zeros((0, 4), np.float32)
        items.append({"file": str(f), "shape": (h, w), "cls": rows[:, 0].astype(int), "boxes": boxes.astype(np.float32)})
    return items


def match(iou, thresholds, n_pred):
    """Greedy one-to-one matching, as in Ultralytics. iou is (n_gt, n_pred) with wrong-class pairs set to 0."""
    correct = np.zeros((n_pred, len(thresholds)), dtype=bool)
    for i, t in enumerate(thresholds):
        m = np.array(np.nonzero(iou >= t)).T
        if m.shape[0]:
            if m.shape[0] > 1:
                m = m[iou[m[:, 0], m[:, 1]].argsort()[::-1]]
                m = m[np.unique(m[:, 1], return_index=True)[1]]
                m = m[np.unique(m[:, 0], return_index=True)[1]]
            correct[m[:, 1].astype(int), i] = True
    return correct


def run_nms(y, conf, iou, end2end):
    # clone: Ultralytics' NMS rewrites the boxes of its input tensor in place, which would spoil a second call
    return nms.non_max_suppression(y.clone(), conf_thres=conf, iou_thres=iou, multi_label=True, max_det=MAX_DET,
                                   end2end=end2end)[0].float()


@torch.inference_mode()
def set_head(model, head):
    """Switch a YOLO26 detection head between the NMS-free one-to-one branch and the one-to-many branch + NMS."""
    h = model.model[-1]
    if head != "native" and hasattr(h, "end2end"):
        h.end2end = head == "e2e"
    if getattr(h, "end2end", False):
        h.max_det = MAX_DET
    return bool(getattr(h, "end2end", False))


def accuracy(path, names, items, images, conf, head):
    model = YOLO(path).model.to(DEVICE).eval()
    model = model.half() if HALF else model.float()
    if len(model.names) != len(names):
        raise SystemExit(f"{path}: model has {len(model.names)} classes, the val set has {len(names)}")
    e2e = set_head(model, head)
    lb = LetterBox(new_shape=(IMGSZ, IMGSZ), auto=True, stride=32)
    thresholds = np.concatenate([[MATCH_IOU], IOU_50_95])
    mp = {"tp": [], "conf": [], "cls": []}
    op_dets = []  # per image: (det at NMS IoU 0.50 down to conf 0.01, original-pixel boxes) for the P / R / F1 sweep

    for it, im in zip(items, images):
        x = lb(image=im)[..., ::-1].transpose(2, 0, 1)
        x = torch.from_numpy(np.ascontiguousarray(x)).to(DEVICE)[None]
        x = (x.half() if HALF else x.float()) / 255
        y = model(x)
        y = y[0] if isinstance(y, (list, tuple)) else y
        for key, c, iou_t in (("op", 0.01, NMS_IOU), ("map", MAP_CONF, MAP_NMS_IOU)):
            det = run_nms(y, c, iou_t, e2e)
            if len(det):
                det[:, :4] = scale_boxes(x.shape[2:], det[:, :4], it["shape"])
            det = det.cpu()
            if key == "op":
                op_dets.append(det)
                continue
            pb, pconf, pcls = det[:, :4], det[:, 4].numpy(), det[:, 5].numpy().astype(int)
            gb, gcls = torch.from_numpy(it["boxes"]), it["cls"]
            iou = box_iou(gb, pb).numpy() if len(gb) and len(pb) else np.zeros((len(gb), len(pb)))
            mp["tp"].append(match(iou * (gcls[:, None] == pcls[None]), thresholds, len(pb)))
            mp["conf"].append(pconf)
            mp["cls"].append(pcls)

    nc = len(names)
    gt_cls = np.concatenate([it["cls"] for it in items])
    n_gt = np.bincount(gt_cls, minlength=nc)

    def counts_at(c):
        """TP and prediction counts per class when only boxes with conf >= c are kept (matching redone at that conf)."""
        n_tp, n_pred = np.zeros(nc, int), np.zeros(nc, int)
        for it, det in zip(items, op_dets):
            det = det[det[:, 4] >= c]
            pcls = det[:, 5].numpy().astype(int)
            gcls = it["cls"]
            iou = box_iou(torch.from_numpy(it["boxes"]), det[:, :4]).numpy() if len(gcls) and len(det) else np.zeros((len(gcls), len(det)))
            tp = match(iou * (gcls[:, None] == pcls[None]), [MATCH_IOU], len(det))[:, 0]
            n_tp += np.bincount(pcls[tp], minlength=nc)
            n_pred += np.bincount(pcls, minlength=nc)
        return n_tp, n_pred

    if conf == "best":  # the conf with the highest pooled F1, as in the earlier report
        f1_of = lambda t, p: 2 * t.sum() / (p.sum() + n_gt.sum()) if p.sum() + n_gt.sum() else 0.0
        conf = max((round(c, 2) for c in np.arange(0.05, 0.71, 0.01)), key=lambda c: f1_of(*counts_at(c)))
    n_tp, n_pred = counts_at(conf)
    mp = {k: np.concatenate(v) for k, v in mp.items()}
    ap = np.zeros((nc, len(thresholds)))
    res = ap_per_class(mp["tp"], mp["conf"], mp["cls"], gt_cls)
    ap[res[6]] = res[5]

    classes = []
    for c in range(nc):
        P = n_tp[c] / n_pred[c] if n_pred[c] else 0.0
        R = n_tp[c] / n_gt[c] if n_gt[c] else 0.0
        classes.append({"name": names[c], "instances": int(n_gt[c]), "tp": int(n_tp[c]), "fp": int(n_pred[c] - n_tp[c]),
                        "fn": int(n_gt[c] - n_tp[c]), "precision": P, "recall": R, "f1": 2 * P * R / (P + R) if P + R else 0.0,
                        "map50": float(ap[c, 1]), "map50_95": float(ap[c, 1:].mean())})
    TP, NP, NG = int(n_tp.sum()), int(n_pred.sum()), int(n_gt.sum())
    P, R = TP / NP if NP else 0.0, TP / NG if NG else 0.0
    keys = ["precision", "recall", "f1", "map50", "map50_95"]
    return {
        "conf": conf,
        "head": "NMS-free (one-to-one)" if e2e else "one-to-many + NMS",
        "classes": classes,
        "mean": {k: float(np.mean([r[k] for r in classes])) for k in keys},
        "pooled": {"precision": P, "recall": R, "f1": 2 * P * R / (P + R) if P + R else 0.0, "tp": TP, "fp": NP - TP, "fn": NG - TP},
    }


def latency(path, items, head, repeats=3, warmup=30):
    """Per-image time through YOLO.predict() at batch 1, as in the earlier report, plus batch-16 throughput."""
    yolo = YOLO(path)
    e2e = set_head(yolo.model, head)
    kw = dict(imgsz=IMGSZ, half=HALF, device=0 if DEVICE.type == "cuda" else DEVICE.type, conf=0.25, iou=NMS_IOU, verbose=False)
    arrs = []
    for it in items:
        with Image.open(it["file"]) as pil:
            arrs.append(np.asarray(pil.convert("RGB").resize((IMGSZ, IMGSZ), Image.BILINEAR))[..., ::-1].copy())
    for _ in range(warmup):
        yolo.predict(arrs[0], **kw)

    runs = []
    for _ in range(repeats):
        tot, pre, inf, post = [], [], [], []
        for a in arrs:
            sync(); t0 = time.perf_counter()
            r = yolo.predict(a, **kw)
            sync(); t1 = time.perf_counter()
            tot.append((t1 - t0) * 1000)
            pre.append(r[0].speed["preprocess"]); inf.append(r[0].speed["inference"]); post.append(r[0].speed["postprocess"])
        runs.append((tot, pre, inf, post))
    per_image = [[statistics.median(v) for v in zip(*[run[k] for run in runs])] for k in range(4)]
    tot, pre, inf, post = per_image
    # batch-16 throughput: network + post-processing per image, letterboxed 640x640 images already on the GPU
    net = YOLO(path).model.to(DEVICE).eval()
    set_head(net, head)
    if e2e:
        net = net.fuse(verbose=False)  # fusing drops the one-to-many branch, so only when it is not needed
    net = net.half() if HALF else net.float()
    batch = torch.from_numpy(np.stack([a[..., ::-1].transpose(2, 0, 1) for a in arrs[:16]]).copy()).to(DEVICE)
    batch = (batch.half() if HALF else batch.float()) / 255
    with torch.inference_mode():
        def step():
            y = net(batch)
            y = y[0] if isinstance(y, (list, tuple)) else y
            nms.non_max_suppression(y, conf_thres=0.25, iou_thres=NMS_IOU, max_det=MAX_DET, end2end=e2e)
        for _ in range(20):
            step()
        sync(); t0 = time.perf_counter()
        for _ in range(50):
            step()
        sync()
    b16 = (time.perf_counter() - t0) * 1000 / (50 * len(batch))

    net = YOLO(path).model.fuse(verbose=False)  # fresh fused copy: the FLOPs counter fails on the predict() model
    return {
        "batch16_ms_per_image": b16,
        "params_M": sum(p.numel() for p in net.parameters()) / 1e6,
        "gflops": get_flops(net, IMGSZ),
        "size_MB": Path(path).stat().st_size / 1e6,
        "total_ms": {"median": statistics.median(tot), "mean": statistics.fmean(tot), "p90": float(np.percentile(tot, 90))},
        "split_median_ms": {"preprocess": statistics.median(pre), "inference": statistics.median(inf), "postprocess": statistics.median(post)},
        "fps_at_median": 1000 / statistics.median(tot),
    }


# ----------------------------------------------------------------------------- comparison charts

PROD, NANO = "production_yolo26m.pt", "yolo26n_best.pt"
STYLE = {"prod": "#257de0", "nano": "#f47230", "text": "#191919", "muted": "#666666", "grid": "#e6e6e6", "surface": "#ffffff"}


def _bars(ax, groups, series, ylabel, fmt, ylim=None):
    """Grouped vertical bars, one colour per model, value written above each bar."""
    n = len(series)
    width = 0.8 / n
    x = np.arange(len(groups))
    for i, (label, color, values) in enumerate(series):
        pos = x + (i - (n - 1) / 2) * width
        ax.bar(pos, values, width * 0.92, color=color, label=label, zorder=3)  # 8% gap between neighbouring bars
        for px, v in zip(pos, values):
            ax.text(px, v, fmt(v), ha="center", va="bottom", fontsize=8.5, color=STYLE["text"])
    ax.set_xticks(x, groups)
    ax.set_ylabel(ylabel, color=STYLE["muted"])
    if ylim:
        ax.set_ylim(*ylim)
    ax.grid(axis="y", color=STYLE["grid"], linewidth=0.8, zorder=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(STYLE["muted"])
    ax.tick_params(colors=STYLE["muted"], length=0)
    for t in ax.get_xticklabels():
        t.set_color(STYLE["text"])


def plot_comparison(results, timing, set_name, n_images, n_boxes, out_dir):
    """Save PNG charts comparing the production YOLO26m and the YOLO26 nano model. Returns the files written."""
    by = {r["model"]: r for r in results}
    if PROD not in by or NANO not in by:
        return []
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 10, "axes.titlesize": 12, "axes.titleweight": "bold", "figure.facecolor": STYLE["surface"],
                         "axes.facecolor": STYLE["surface"], "axes.titlecolor": STYLE["text"], "savefig.dpi": 150})
    p, n = by[PROD], by[NANO]
    lab_p = f"Production YOLO26m (conf {p['conf']})"
    lab_n = f"YOLO26 nano (conf {n['conf']})"
    pct = lambda v: f"{v:.1f}"
    sub = f"Validation set {set_name}: {n_images} images, {n_boxes} boxes. Head: {p['head']}. {PRECISION}, imgsz {IMGSZ}, match IoU {MATCH_IOU}."
    files = []

    # 1. overall accuracy
    keys = [("Precision", "pooled", "precision"), ("Recall", "pooled", "recall"), ("F1", "pooled", "f1"),
            ("mAP50", "mean", "map50"), ("mAP50-95", "mean", "map50_95")]
    vals = lambda r: [100 * r[a][b] for _, a, b in keys]
    fig, ax = plt.subplots(figsize=(10, 5.2))
    _bars(ax, [k[0] for k in keys], [(lab_p, STYLE["prod"], vals(p)), (lab_n, STYLE["nano"], vals(n))], "%", pct, ylim=(0, 100))
    fig.suptitle("Overall accuracy: production YOLO26m vs YOLO26 nano", x=0.01, ha="left", fontsize=12, fontweight="bold", color=STYLE["text"])
    fig.text(0.01, 0.01, sub + " P / R / F1 pooled over all boxes; mAP averaged over classes.", fontsize=8, color=STYLE["muted"])
    fig.legend(frameon=False, loc="upper left", bbox_to_anchor=(0.01, 0.93), ncols=2, labelcolor=STYLE["text"])
    fig.tight_layout(rect=(0, 0.04, 1, 0.9))
    files.append(out_dir / "compare_overall.png"); fig.savefig(files[-1]); plt.close(fig)

    # 2. F1 per class
    cls = [c["name"] for c in p["classes"]]
    f1 = lambda r: [100 * c["f1"] for c in r["classes"]]
    fig, ax = plt.subplots(figsize=(10, 5.2))
    _bars(ax, [f"{c}\n({k['instances']} boxes)" for c, k in zip(cls, p["classes"])],
          [(lab_p, STYLE["prod"], f1(p)), (lab_n, STYLE["nano"], f1(n))], "F1 %", pct, ylim=(0, 100))
    fig.suptitle("F1 per class: production YOLO26m vs YOLO26 nano", x=0.01, ha="left", fontsize=12, fontweight="bold", color=STYLE["text"])
    fig.text(0.01, 0.01, sub, fontsize=8, color=STYLE["muted"])
    fig.legend(frameon=False, loc="upper left", bbox_to_anchor=(0.01, 0.93), ncols=2, labelcolor=STYLE["text"])
    fig.tight_layout(rect=(0, 0.04, 1, 0.9))
    files.append(out_dir / "compare_per_class.png"); fig.savefig(files[-1]); plt.close(fig)

    # 3. speed and size (separate panels, each with its own axis)
    if PROD in timing and NANO in timing:
        tp, tn = timing[PROD], timing[NANO]
        ms = lambda v: f"{v:.2f} ms"
        fig, axes = plt.subplots(1, 3, figsize=(13, 4.8))
        panels = [
            ("Batch 1, end to end\n(ms per image, lower is better)", [tp["total_ms"]["median"]], [tn["total_ms"]["median"]], ms),
            ("Batch 16, network + post-processing\n(ms per image, lower is better)", [tp["batch16_ms_per_image"]], [tn["batch16_ms_per_image"]], lambda v: f"{v:.3f} ms"),
            ("Model size\n(lower is better)", None, None, None),
        ]
        for ax, (title, vp, vn, f) in zip(axes[:2], panels[:2]):
            _bars(ax, [""], [("Production YOLO26m", STYLE["prod"], vp), ("YOLO26 nano", STYLE["nano"], vn)], "ms", f,
                  ylim=(0, max(vp + vn) * 1.2))
            ax.set_xticks([])
            ax.set_title(title, loc="left", fontsize=10.5)
        ax = axes[2]
        _bars(ax, ["Params (M)", "GFLOPs"], [("Production YOLO26m", STYLE["prod"], [tp["params_M"], tp["gflops"]]),
                                             ("YOLO26 nano", STYLE["nano"], [tn["params_M"], tn["gflops"]])], "", lambda v: f"{v:.1f}",
              ylim=(0, max(tp["params_M"], tp["gflops"]) * 1.2))
        ax.set_title(panels[2][0], loc="left", fontsize=10.5)
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, frameon=False, loc="upper left", bbox_to_anchor=(0.01, 0.92), ncols=2, labelcolor=STYLE["text"])
        gpu = device_name()
        fig.suptitle(f"Speed and size: production YOLO26m vs YOLO26 nano ({gpu}, {PRECISION}, {IMGSZ}px)", x=0.01, ha="left",
                     fontsize=12, fontweight="bold", color=STYLE["text"])
        fig.text(0.01, 0.01, "Batch 1 runs through Ultralytics predict() and is limited by GPU kernel-launch overhead, "
                 "so both models take about the same time. Batch 16 shows the real difference in compute.",
                 fontsize=8, color=STYLE["muted"])
        fig.tight_layout(rect=(0, 0.04, 1, 0.86))
        files.append(out_dir / "compare_speed_size.png"); fig.savefig(files[-1]); plt.close(fig)
    return files


def conf_note(results):
    return "P / R / F1 at each model's conf (" + ", ".join(f"{r['model']} {r['conf']}{' (best F1)' if r.get('conf_best') else ''}" for r in results) + ")"


def fmt_report(results, set_name, n_images, n_boxes, gpu, conf):
    pct = lambda v: f"{100 * v:.1f}"
    out = [f"Validation set {set_name}: {n_images} images, {n_boxes} boxes",
           f"Device: {gpu}, {PRECISION}, imgsz {IMGSZ}",
           f"{conf_note(results)}, match IoU {MATCH_IOU} "
           f"(NMS IoU {NMS_IOU} when the NMS head is used). mAP from conf {MAP_CONF}.", ""]
    for r in results:
        out.append(f"== {r['model']}  (head: {r['head']}, conf {r['conf']})")
        hdr = f"{'class':<16}{'boxes':>7}{'TP':>7}{'FP':>6}{'FN':>6}{'P':>7}{'R':>7}{'F1':>7}{'mAP50':>8}{'mAP50-95':>10}"
        out += [hdr, "-" * len(hdr)]
        for c in r["classes"]:
            out.append(f"{c['name']:<16}{c['instances']:>7}{c['tp']:>7}{c['fp']:>6}{c['fn']:>6}{pct(c['precision']):>7}"
                       f"{pct(c['recall']):>7}{pct(c['f1']):>7}{pct(c['map50']):>8}{pct(c['map50_95']):>10}")
        m, p = r["mean"], r["pooled"]
        out.append(f"{'mean of classes':<16}{'':>26}{pct(m['precision']):>7}{pct(m['recall']):>7}{pct(m['f1']):>7}"
                   f"{pct(m['map50']):>8}{pct(m['map50_95']):>10}")
        out.append(f"{'pooled':<16}{'':>7}{p['tp']:>7}{p['fp']:>6}{p['fn']:>6}{pct(p['precision']):>7}{pct(p['recall']):>7}{pct(p['f1']):>7}")
        out.append("")
    return "\n".join(out)


def fmt_summary(all_results, timing, gpu, conf, head):
    pct = lambda v: f"{100 * v:.1f}"
    models = list(timing) or sorted({r["model"] for rs in all_results.values() for r in rs})
    out = [f"Summary: pooled precision / recall / F1. {conf_note(next(iter(all_results.values()))[2])}, "
           f"match IoU {MATCH_IOU}, head {head}, {PRECISION}, imgsz {IMGSZ}", ""]
    w = max(len(m) for m in models) + 2
    out.append(f"{'val set':<16}{'images':>7}{'boxes':>7}  " + "".join(f"{m:>{w}}" for m in models))
    for name, (n_img, n_box, rs) in all_results.items():
        by = {r["model"]: r for r in rs}
        cells = [f"{pct(by[m]['pooled']['precision'])}/{pct(by[m]['pooled']['recall'])}/{pct(by[m]['pooled']['f1'])}" if m in by else "-" for m in models]
        out.append(f"{name:<16}{n_img:>7}{n_box:>7}  " + "".join(f"{c:>{w}}" for c in cells))
    if timing:
        out += ["", f"Speed on {gpu} ({PRECISION}, {IMGSZ}). Batch 1 = end-to-end through predict(), median of all images. "
                    "Batch 16 = network + post-processing per image.", ""]
        out.append(f"{'model':<{w}}{'params':>9}{'GFLOPs':>8}{'MB':>6}{'batch 1 ms':>12}{'(pre/net/post)':>20}{'img/s':>7}{'batch 16 ms':>13}{'img/s':>7}")
        for m, L in timing.items():
            s = L["split_median_ms"]
            split = f"{s['preprocess']:.2f}/{s['inference']:.2f}/{s['postprocess']:.2f}"
            out.append(f"{m:<{w}}{L['params_M']:>8.2f}M{L['gflops']:>8.1f}{L['size_MB']:>6.1f}{L['total_ms']['median']:>12.2f}"
                       f"{split:>20}{L['fps_at_median']:>7.0f}{L['batch16_ms_per_image']:>13.3f}{1000 / L['batch16_ms_per_image']:>7.0f}")
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=str(ROOT / "data.yaml"), help="for the class names")
    ap.add_argument("--val-dir", nargs="+", default=sorted(str(p / "images") for p in (ROOT / "data").glob("val*") if (p / "images").is_dir()),
                    help="one or more val image folders (labels in ../labels). Default: every data/val*/ set")
    ap.add_argument("--models", nargs="+", default=sorted(str(p) for p in (ROOT / "models").glob("*.pt")))
    ap.add_argument("--conf", default="best", help="confidence threshold for P / R / F1, or 'best' (highest F1 per model)")
    ap.add_argument("--model-conf", nargs="*", default=[], metavar="MODEL=CONF",
                    help="fixed conf for one model, e.g. yolo26n_best.pt=0.30 (default: the MODEL_CONF table at the top)")
    ap.add_argument("--head", choices=["e2e", "nms", "native"], default="e2e",
                    help="e2e = NMS-free one-to-one head for every model (default), nms = one-to-many head + NMS, native = as saved")
    ap.add_argument("--no-latency", action="store_true", help="skip the timing")
    ap.add_argument("--out", default=str(ROOT / "results"))
    args = ap.parse_args()
    args.conf = args.conf if args.conf == "best" else float(args.conf)
    model_conf = dict(MODEL_CONF)
    model_conf.update({k: float(v) for k, v in (x.split("=") for x in args.model_conf)})

    cfg = yaml.safe_load(open(args.data))
    names = cfg["names"] if isinstance(cfg["names"], list) else [cfg["names"][k] for k in sorted(cfg["names"])]
    gpu = device_name()
    out = Path(args.out)

    all_results, timing = {}, {}
    for vd in args.val_dir:
        vd = Path(vd)
        set_name = vd.parent.name
        items = load_val(vd)
        print(f"\n### {set_name}: reading {len(items)} images ...", flush=True)
        images = [imread(it["file"]) for it in items]
        results = []
        for m in args.models:
            print(f"Accuracy: {Path(m).name} on {set_name} ...", flush=True)
            c = model_conf.get(Path(m).name, args.conf)
            results.append({"model": Path(m).name, "conf_best": c == "best", **accuracy(m, names, items, images, c, args.head)})
            if not args.no_latency and Path(m).name not in timing:  # speed does not depend on the val set
                print(f"Timing:   {Path(m).name} ...", flush=True)
                timing[Path(m).name] = latency(m, items, args.head)
        n_boxes = sum(len(it["cls"]) for it in items)
        all_results[set_name] = (len(items), n_boxes, results)
        report = fmt_report(results, set_name, len(items), n_boxes, gpu, args.conf)
        print("\n" + report)
        (out / set_name).mkdir(parents=True, exist_ok=True)
        (out / set_name / "evaluation.txt").write_text(report + "\n")
        (out / set_name / "evaluation.json").write_text(json.dumps(results, indent=2))
        for f in plot_comparison(results, timing, set_name, len(items), n_boxes, out / set_name):
            print(f"Chart: {f}")
        del images

    summary = fmt_summary(all_results, timing, gpu, args.conf, args.head)
    print("\n" + summary)
    (out / "summary.txt").write_text(summary + "\n")
    if timing:
        (out / "speed.json").write_text(json.dumps(timing, indent=2))
    print(f"Saved per-set results in {out}/<set>/ and the overview in {out / 'summary.txt'}")


if __name__ == "__main__":
    main()
