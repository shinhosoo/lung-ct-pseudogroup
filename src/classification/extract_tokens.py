r"""DINOv2 token extraction with label-free cohort harmonization.

Every image is converted to 8-bit grayscale, harmonized, resized to 224 x 224 and encoded by a frozen
DINOv2 encoder. The class token and the 256 patch tokens of the final layer are stored (float16).

  --harmonize none  no harmonization
  --harmonize bg    background completion: pixels darker than --bg-thr are set to --bg-fill
  --harmonize hm    background completion followed by histogram matching to a reference gray-level CDF
                    (--ref-cdf). --make-ref writes the pooled CDF of every fifth image of the given cohort
                    after background completion.
  --aug-views K     K additional token sets with a random gamma and display-window perturbation,
                    written as <output stem>_aug{k}.npz (training only)

    python src/classification/extract_tokens.py --manifest grouping_and_splits/manifests/iq_image_manifest.csv \
        --image-root "data/The IQ-OTHNCCD lung cancer dataset" --torch-home data/weights/torch --arch vits14 \
        --harmonize bg --make-ref outputs/tokens/iq_ref_cdf.npy --output outputs/tokens/vits14/iq.npz
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
import torch
from PIL import Image

MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


def load_gray(path: Path, thr: int, fill: int) -> np.ndarray:
    a = np.asarray(Image.open(path).convert("L")).copy()
    a[a < thr] = fill
    return a


def hmatch(a: np.ndarray, ref: np.ndarray) -> np.ndarray:
    h = np.bincount(a.ravel(), minlength=256).astype(np.float64)
    lut = np.searchsorted(ref, np.cumsum(h) / h.sum()).clip(0, 255).astype(np.uint8)
    return lut[a]


def intensity_aug(a: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    x = a.astype(np.float32) / 255.0
    x = x ** np.exp(rng.uniform(-0.4, 0.4))                     # gamma in [0.67, 1.49]
    lo, hi = rng.uniform(-0.1, 0.1), rng.uniform(0.9, 1.1)       # window level / width perturbation
    x = (x - lo) / (hi - lo)
    return (np.clip(x, 0, 1) * 255).astype(np.uint8)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", required=True, type=Path)
    ap.add_argument("--image-root", required=True, type=Path)
    ap.add_argument("--torch-home", required=True, type=Path)
    ap.add_argument("--output", required=True, type=Path)
    ap.add_argument("--arch", default="vits14", choices=["vits14", "vitb14", "vitl14"])
    ap.add_argument("--image-size", type=int, default=224)
    ap.add_argument("--harmonize", default="bg", choices=["none", "bg", "hm"])
    ap.add_argument("--bg-thr", type=int, default=20)
    ap.add_argument("--bg-fill", type=int, default=40)
    ap.add_argument("--ref-cdf", type=Path, default=None, help="reference CDF for --harmonize hm")
    ap.add_argument("--make-ref", type=Path, default=None, help="write the pooled gray-level CDF of this cohort (after bg fill)")
    ap.add_argument("--aug-views", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    rows = list(csv.DictReader(args.manifest.open(encoding="utf-8")))
    thr, fill = (args.bg_thr, args.bg_fill) if args.harmonize != "none" else (0, 0)
    if args.make_ref:
        h = np.zeros(256)
        for r in rows[::5]:
            h += np.bincount(load_gray(args.image_root / r["image_path"], thr, fill).ravel(), minlength=256)
        args.make_ref.parent.mkdir(parents=True, exist_ok=True)
        np.save(args.make_ref, np.cumsum(h) / h.sum())
        print(f"wrote reference CDF {args.make_ref}")
    ref = np.load(args.ref_cdf) if args.harmonize == "hm" else None

    hub = args.torch_home / "hub"
    torch.hub.set_dir(str(hub))
    model = torch.hub.load(str(hub / "facebookresearch_dinov2_main"), f"dinov2_{args.arch}", source="local", pretrained=False)
    ckpt = hub / "checkpoints" / f"dinov2_{args.arch}_pretrain.pth"
    if not ckpt.exists():
        ckpt.parent.mkdir(parents=True, exist_ok=True)
        torch.hub.download_url_to_file(f"https://dl.fbaipublicfiles.com/dinov2/dinov2_{args.arch}/dinov2_{args.arch}_pretrain.pth", str(ckpt))
    model.load_state_dict(torch.load(ckpt, map_location="cpu"))
    model.eval().to(args.device)
    mean, std = torch.tensor(MEAN).view(1, 3, 1, 1), torch.tensor(STD).view(1, 3, 1, 1)

    def encode(view: int, out: Path) -> None:
        rng = np.random.default_rng(args.seed * 1000 + view)
        cls_all, pat_all = [], []
        with torch.no_grad():
            for i in range(0, len(rows), args.batch_size):
                batch = []
                for r in rows[i:i + args.batch_size]:
                    a = load_gray(args.image_root / r["image_path"], thr, fill)
                    if ref is not None:
                        a = hmatch(a, ref)
                    if view > 0:
                        a = intensity_aug(a, rng)
                    im = Image.fromarray(a).convert("RGB").resize((args.image_size, args.image_size), Image.BICUBIC)
                    batch.append(np.asarray(im, np.float32) / 255.0)
                x = (torch.from_numpy(np.stack(batch)).permute(0, 3, 1, 2) - mean) / std
                o = model.forward_features(x.to(args.device))
                cls_all.append(o["x_norm_clstoken"].cpu().numpy().astype(np.float16))
                pat_all.append(o["x_norm_patchtokens"].cpu().numpy().astype(np.float16))
        out.parent.mkdir(parents=True, exist_ok=True)
        np.savez(out, cls=np.concatenate(cls_all), patch=np.concatenate(pat_all),
                 image_id=np.array([r["image_id"] for r in rows]), path=np.array([r["image_path"] for r in rows]),
                 label=np.array([r.get("label", "") for r in rows]))
        print(f"wrote {out}", flush=True)

    encode(0, args.output)
    for k in range(1, args.aug_views + 1):
        encode(k, args.output.with_name(f"{args.output.stem}_aug{k}.npz"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
