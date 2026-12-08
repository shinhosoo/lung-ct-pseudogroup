r"""Command-line entry point for DINOv2 patch-feature extraction.

Thin wrapper around ``extraction.extract_features``. Every option maps one-to-one
to an argument of that function, and the defaults are the function's own defaults.

Example (run from the repository root):

    python src/grouping/run_extraction.py \
        --manifest grouping_and_splits/manifests/iq_image_manifest.csv \
        --image-root "/path/to/The IQ-OTHNCCD lung cancer dataset" \
        --output-dir features/iq

Outputs in --output-dir: patch_layer_8.npz, image_index.csv, manifest.json.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from extraction import extract_features  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--manifest", required=True, type=Path,
                        help="Image manifest CSV with image_id and image_path columns.")
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--image-root", type=Path, default=None,
                        help="Folder that image_path is relative to "
                             "(default: the manifest's folder).")
    parser.add_argument("--model-name", default="dinov2_vits14")
    parser.add_argument("--repo", default="facebookresearch/dinov2")
    parser.add_argument("--layer", type=int, default=8, help="0-based block index (8 = ninth block)")
    parser.add_argument("--image-size", type=int, default=518)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda or mps.")
    parser.add_argument("--torch-home", type=Path, default=None,
                        help="Cache folder for torch.hub code and weights.")
    args = parser.parse_args(argv)

    metadata = extract_features(
        image_csv=args.manifest,
        output_dir=args.output_dir,
        image_root=args.image_root,
        model_name=args.model_name,
        repo=args.repo,
        layer=args.layer,
        image_size=args.image_size,
        batch_size=args.batch_size,
        device=args.device,
        torch_home=args.torch_home,
    )
    print(json.dumps(metadata, indent=2))
    print(f"Wrote {args.output_dir / f'patch_layer_{args.layer}.npz'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
