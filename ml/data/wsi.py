"""Optional Whole-Slide Image (WSI) patch extraction utility using OpenSlide.

Note: On Windows, OpenSlide requires native binaries (`openslide-win64`) in PATH
plus `pip install openslide-python`. This module degrades gracefully when OpenSlide
is unavailable, without blocking patch-level WILDS-Camelyon17 experiments.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image


def is_openslide_available() -> Tuple[bool, str]:
    try:
        import openslide  # type: ignore[import-not-found]

        return True, f"OpenSlide {openslide.__version__} available"
    except Exception as exc:
        return False, (
            f"OpenSlide unavailable ({type(exc).__name__}: {exc}). "
            "On Windows, download openslide-win64 binaries from https://openslide.org/download/, "
            "add its bin/ directory to PATH, and run `pip install openslide-python`."
        )


def extract_wsi_patches(
    wsi_path: Path,
    output_dir: Path,
    patch_size: int = 256,
    level: int = 1,
    tissue_threshold: float = 0.25,
    max_patches: Optional[int] = None,
) -> List[Dict[str, object]]:
    """Tile a CAMELYON17 `.tif` WSI into tissue-filtered RGB patches with coordinates."""
    ok, msg = is_openslide_available()
    if not ok:
        raise RuntimeError(msg)

    import openslide  # type: ignore[import-not-found]

    output_dir.mkdir(parents=True, exist_ok=True)
    slide = openslide.OpenSlide(str(wsi_path))
    w_lvl, h_lvl = slide.level_dimensions[level]
    downsample = float(slide.level_downsamples[level])

    records: List[Dict[str, object]] = []
    idx = 0
    for y in range(0, h_lvl - patch_size + 1, patch_size):
        for x in range(0, w_lvl - patch_size + 1, patch_size):
            x0, y0 = int(x * downsample), int(y * downsample)
            region = slide.read_region((x0, y0), level, (patch_size, patch_size)).convert("RGB")
            arr = np.asarray(region)
            # Simple HSV-like saturation + brightness tissue filter (excludes white glass background)
            gray = arr.mean(axis=2)
            sat = arr.max(axis=2).astype(np.float32) - arr.min(axis=2).astype(np.float32)
            tissue_frac = float(((gray < 220) & (sat > 15)).mean())
            if tissue_frac < tissue_threshold:
                continue
            fname = f"{wsi_path.stem}_x{x0}_y{y0}.png"
            region.save(output_dir / fname)
            records.append(
                {
                    "filename": fname,
                    "x_coord": x0,
                    "y_coord": y0,
                    "level": level,
                    "patch_size": patch_size,
                    "tissue_fraction": round(tissue_frac, 4),
                }
            )
            idx += 1
            if max_patches and idx >= max_patches:
                slide.close()
                return records

    slide.close()
    return records
