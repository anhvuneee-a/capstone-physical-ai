"""
generate_variants.py
────────────────────
Generate synthetic scene variants from reference images using
NVIDIA Cosmos Transfer (cosmos-transfer1).

Pipeline:
  1. Load reference images from --input_dir.
  2. For each image, run Cosmos Transfer N times (--num_variants) with
     incrementing seeds so each output looks different.
  3. Write results to --output_dir as <stem>_v<NNN><ext>.

Cosmos Transfer performs image-conditioned generation: it preserves the
spatial structure of the input while randomising appearance (lighting,
texture, background) guided by a text prompt.  This creates diverse
synthetic training data without manual labelling.

Requirements:
    pip install torch diffusers transformers accelerate pillow tqdm
    # TODO: install the official Cosmos Transfer SDK:
    #   https://github.com/NVIDIA/cosmos-transfer1

Usage:
    python generate_variants.py \\
        --input_dir  data/reference \\
        --output_dir data/variants \\
        --prompt     "a warehouse shelf with bright overhead lighting" \\
        --num_variants 10
"""

import argparse
import logging
import sys
import time
from pathlib import Path

import torch
from PIL import Image
from tqdm import tqdm

# ── Cosmos Transfer import ─────────────────────────────────────────────────
# TODO: Replace with the real import once the Cosmos Transfer SDK is installed.
#       Expected API (subject to SDK version):
#           from cosmos_transfer1.pipeline import CosmosTransferPipeline
_COSMOS_AVAILABLE = False
try:
    from cosmos_transfer1.pipeline import CosmosTransferPipeline  # type: ignore
    _COSMOS_AVAILABLE = True
except ImportError:
    pass  # Dry-run mode – see load_pipeline() below.

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
    handlers=[logging.StreamHandler(sys.stdout)],
)
log = logging.getLogger(__name__)

_IMG_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}


# ── CLI ────────────────────────────────────────────────────────────────────

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Generate synthetic scene variants via NVIDIA Cosmos Transfer.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--input_dir", required=True,
                   help="Directory containing reference images.")
    p.add_argument("--output_dir", required=True,
                   help="Directory to write generated variants.")
    # TODO: Craft a prompt describing your target deployment environment.
    p.add_argument("--prompt", required=True,
                   help="Text prompt describing the target scene appearance.")
    p.add_argument("--negative_prompt",
                   default="blurry, low quality, distorted, artefacts, watermark",
                   help="Negative prompt to suppress unwanted visual artefacts.")
    # TODO: Point --model_path to your local NGC checkpoint or HuggingFace model ID.
    p.add_argument("--model_path", default="nvidia/cosmos-transfer1",
                   help="Local path or HuggingFace hub ID of the Cosmos checkpoint.")
    p.add_argument("--num_variants", type=int, default=5,
                   help="Number of variants to generate per input image.")
    p.add_argument("--guidance_scale", type=float, default=7.5,
                   help="Classifier-free guidance scale (higher = closer to prompt).")
    p.add_argument("--strength", type=float, default=0.75,
                   help="Denoising strength: 0.0 = no change, 1.0 = full generation.")
    p.add_argument("--steps", type=int, default=50,
                   help="Number of diffusion denoising steps.")
    p.add_argument("--seed", type=int, default=42,
                   help="Base random seed (incremented per variant).")
    p.add_argument("--img_width",  type=int, default=1024, help="Output width  (px).")
    p.add_argument("--img_height", type=int, default=576,  help="Output height (px).")
    p.add_argument("--dtype", default="float16",
                   choices=["float32", "float16", "bfloat16"],
                   help="Model weight dtype. float16 halves VRAM on Ampere+ GPUs.")
    p.add_argument("--skip_existing", action="store_true",
                   help="Skip generation if the output file already exists.")
    return p


# ── Pipeline ───────────────────────────────────────────────────────────────

def load_pipeline(model_path: str, device: str, dtype_str: str):
    """Return the Cosmos Transfer pipeline, or None in dry-run mode."""
    if not _COSMOS_AVAILABLE:
        log.warning(
            "cosmos_transfer1 not installed – running in DRY-RUN mode. "
            "Install the Cosmos Transfer SDK and update the import at the top of this file."
        )
        return None

    dtype = {"float32": torch.float32,
             "float16": torch.float16,
             "bfloat16": torch.bfloat16}[dtype_str]

    log.info(f"Loading Cosmos Transfer from '{model_path}' on {device} …")
    # TODO: Adjust constructor arguments to match your Cosmos SDK version.
    pipeline = CosmosTransferPipeline.from_pretrained(model_path, torch_dtype=dtype)
    pipeline = pipeline.to(device)
    log.info("Pipeline ready.")
    return pipeline


def infer(pipeline, image: Image.Image, args: argparse.Namespace, seed: int) -> Image.Image:
    """Run one Cosmos Transfer inference and return the output image."""
    if pipeline is None:
        # Dry-run: simulate a variant with a random brightness shift.
        from PIL import ImageEnhance
        import random
        factor = 0.65 + random.Random(seed).random() * 0.70
        return ImageEnhance.Brightness(image).enhance(factor)

    gen = torch.Generator(device=args.device).manual_seed(seed)
    resized = image.resize((args.img_width, args.img_height))

    # TODO: Match the call signature to your Cosmos SDK's pipeline API.
    result = pipeline(
        prompt=args.prompt,
        negative_prompt=args.negative_prompt,
        image=resized,
        strength=args.strength,
        guidance_scale=args.guidance_scale,
        num_inference_steps=args.steps,
        generator=gen,
    )
    return result.images[0]


# ── Main ───────────────────────────────────────────────────────────────────

def main() -> None:
    args = build_parser().parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        log.warning("CUDA not available – falling back to CPU (generation will be slow).")
    args.device = device
    log.info(f"Compute device: {device}")

    input_path  = Path(args.input_dir)
    output_path = Path(args.output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    images = sorted(f for f in input_path.iterdir() if f.suffix.lower() in _IMG_EXTS)
    if not images:
        log.error(f"No supported images found in {input_path}")
        sys.exit(1)
    log.info(
        f"{len(images)} reference images × {args.num_variants} variants "
        f"= {len(images) * args.num_variants} total outputs."
    )

    pipeline = load_pipeline(args.model_path, device, args.dtype)

    n_generated = n_skipped = n_failed = 0
    t0 = time.perf_counter()

    for img_path in tqdm(images, desc="source images", unit="img"):
        try:
            source = Image.open(img_path).convert("RGB")
        except Exception as exc:
            log.warning(f"Cannot open {img_path.name}: {exc} – skipped.")
            n_failed += 1
            continue

        for v in range(args.num_variants):
            out_name = f"{img_path.stem}_v{v:03d}{img_path.suffix}"
            out_file = output_path / out_name

            if args.skip_existing and out_file.exists():
                n_skipped += 1
                continue

            try:
                variant = infer(pipeline, source, args, args.seed + v)
                variant.save(out_file)
                n_generated += 1
            except Exception as exc:
                log.error(f"Failed on {img_path.name} variant {v}: {exc}")
                n_failed += 1

    elapsed = time.perf_counter() - t0
    rate = n_generated / max(elapsed, 1e-6)
    log.info(
        f"Done in {elapsed:.1f}s — "
        f"generated: {n_generated}, skipped: {n_skipped}, failed: {n_failed}  "
        f"({rate:.1f} img/s)"
    )
    log.info(f"Output directory: {output_path.resolve()}")


if __name__ == "__main__":
    main()
