r"""Depth-11 DINOv2 tokens with histogram matching estimated for the whole cohort.

extract_tokens_mid.py --harmonize hm matches the histogram of each image to the reference CDF separately. With
--harmonize hmc, the pooled histogram of all images of the cohort (after background completion) is matched to the
reference CDF once, and the resulting look-up table is applied to every image, so that intensity differences
between slices are kept. --harmonize bg applies background completion only. Output format and image order are
those of extract_tokens_mid.py.

    python src/classification/extract_tokens_mid_hmc.py --manifest grouping_and_splits/manifests/lidc_rebuilt_image_manifest.csv \
        --image-root data/LIDC-IDRI-rebuilt --torch-home data/weights/torch --harmonize hmc \
        --ref-cdf outputs/tokens/iq_ref_cdf.npy --depth 11 --output outputs/tokens/vits14/lidc_d11_hmc.npz
"""
from __future__ import annotations
import argparse, csv, importlib.util
from pathlib import Path
import numpy as np, torch
from PIL import Image

spec = importlib.util.spec_from_file_location("harm", str(Path(__file__).with_name("extract_tokens.py")))
harm = importlib.util.module_from_spec(spec)
spec.loader.exec_module(harm)

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--manifest", required=True, type=Path)
ap.add_argument("--image-root", required=True, type=Path)
ap.add_argument("--torch-home", required=True, type=Path)
ap.add_argument("--output", required=True, type=Path)
ap.add_argument("--arch", default="vits14")
ap.add_argument("--depth", type=int, default=11)
ap.add_argument("--harmonize", default="hmc", choices=["hmc", "bg"])
ap.add_argument("--ref-cdf", type=Path)
ap.add_argument("--batch-size", type=int, default=16)
ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
args = ap.parse_args()
rows = list(csv.DictReader(args.manifest.open(encoding="utf-8")))
lut = None
if args.harmonize == "hmc":
    ref = np.load(args.ref_cdf)
    h = np.zeros(256)
    for r in rows:
        h += np.bincount(harm.load_gray(args.image_root / r["image_path"], 20, 40).ravel(), minlength=256)
    lut = np.searchsorted(ref, np.cumsum(h) / h.sum()).clip(0, 255).astype(np.uint8)
    np.save(args.output.with_suffix(".lut.npy"), lut) if args.output.parent.exists() else None
hub = args.torch_home / "hub"
torch.hub.set_dir(str(hub))
model = torch.hub.load(str(hub / "facebookresearch_dinov2_main"), f"dinov2_{args.arch}", source="local", pretrained=False)
model.load_state_dict(torch.load(hub / "checkpoints" / f"dinov2_{args.arch}_pretrain.pth", map_location="cpu"))
model.eval().to(args.device)
mean, std = torch.tensor(harm.MEAN).view(1, 3, 1, 1), torch.tensor(harm.STD).view(1, 3, 1, 1)
out = []
with torch.no_grad():
    for i in range(0, len(rows), args.batch_size):
        batch = []
        for r in rows[i:i + args.batch_size]:
            a = harm.load_gray(args.image_root / r["image_path"], 20, 40)
            if lut is not None:
                a = lut[a]
            batch.append(np.asarray(Image.fromarray(a).convert("RGB").resize((224, 224), Image.BICUBIC), np.float32) / 255.0)
        x = (torch.from_numpy(np.stack(batch)).permute(0, 3, 1, 2) - mean) / std
        x = model.prepare_tokens_with_masks(x.to(args.device))
        for blk in model.blocks[:args.depth]:
            x = blk(x)
        out.append(x.cpu().numpy().astype(np.float16))
args.output.parent.mkdir(parents=True, exist_ok=True)
np.savez(args.output, tokens=np.concatenate(out), image_id=np.array([r["image_id"] for r in rows]),
         path=np.array([r["image_path"] for r in rows]), label=np.array([r.get("label", "") for r in rows]))
print("wrote", args.output, flush=True)
