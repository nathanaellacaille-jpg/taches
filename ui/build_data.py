#!/usr/bin/env python3
"""Prépare les photos et leurs profondeurs Depth Pro 2 pour l'interface ui/index.html.

Usage : python ui/build_data.py "Titre=photo.jpg:photo-depth.npz" [...] [--max-side 1600]

Pour chaque photo : data/<id>.jpg (redimensionnée, droite) et data/<id>-depth.png, l'inverse de la
profondeur (1/m) sur 16 bits répartis en R (octet fort) et G (octet faible), 0 = infini.
data/photos.json liste les photos avec leur focale en pixels et l'échelle de la profondeur.
"""

import argparse
import json
import re
import unicodedata
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("items", nargs="+", help='"Titre=photo.jpg:profondeur.npz"')
    p.add_argument("--out", default=str(Path(__file__).parent / "data"))
    p.add_argument("--max-side", type=int, default=1600)
    args = p.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    entries = []
    for item in args.items:
        title, rest = item.split("=", 1)
        photo, npz = rest.rsplit(":", 1)
        ascii_title = unicodedata.normalize("NFKD", title).encode("ascii", "ignore").decode()
        pid = re.sub(r"[^a-z0-9]+", "-", ascii_title.lower()).strip("-")
        img = ImageOps.exif_transpose(Image.open(photo)).convert("RGB")
        data = np.load(npz)
        depth, f_px = data["depth"], float(data["focallength_px"])
        if depth.shape != (img.height, img.width):
            raise SystemExit(f"{photo} : profondeur {depth.shape} ≠ photo {img.size[::-1]}")

        scale = min(1.0, args.max_side / max(img.size))
        size = (round(img.width * scale), round(img.height * scale))
        img = img.resize(size, Image.Resampling.LANCZOS)
        inv = np.where(np.isfinite(depth), 1.0 / np.maximum(depth, 1e-3), 0.0).astype(np.float32)
        inv = np.asarray(Image.fromarray(inv, mode="F").resize(size, Image.Resampling.BOX))
        inv_max = float(np.percentile(inv[inv > 0], 99.9)) if (inv > 0).any() else 1.0
        q = np.clip(np.round(inv / inv_max * 65535), 0, 65535).astype(np.uint16)
        rgb = np.zeros((*q.shape, 3), np.uint8)
        rgb[..., 0], rgb[..., 1] = q >> 8, q & 255

        img.save(out / f"{pid}.jpg", quality=90)
        Image.fromarray(rgb).save(out / f"{pid}-depth.png", optimize=True)
        entries.append(dict(id=pid, title=title, width=size[0], height=size[1],
                            f_px=f_px * scale, inv_max=inv_max))
        print(f"{title}: {size[0]}x{size[1]}, focale {f_px * scale:.0f} px")
    (out / "photos.json").write_text(json.dumps(entries, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
