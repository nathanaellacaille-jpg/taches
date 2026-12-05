#!/usr/bin/env python3
"""Simulation de boîtiers et d'objectifs Leica à partir d'une profondeur Apple Depth Pro 2.

Étapes :
  1. Charge une photo (orientation EXIF corrigée, focale EXIF lue si présente).
  2. Calcule la profondeur métrique de chaque pixel avec Depth Pro 2.
  3. Simule un boîtier (format du capteur, recadrages numériques du Q, capteur Monochrom, film du M6)
     et un objectif : flou de défocalisation physique (cercle de confusion selon focale, ouverture,
     distance de mise au point et taille du capteur), bokeh à lamelles, œil de chat en bord de champ,
     aberration sphérique (bokeh doux derrière, cerclé devant), pelures d'oignon des asphériques,
     obstruction centrale (Thambar), aberration chromatique longitudinale, glow, vignetage ; puis
     rendu façon boîtier ou film (look, contraste, saturation, netteté, halation, grain).
  4. Sauvegarde le résultat (EXIF d'origine conservé, sans prétendre venir d'un Leica).

Exemples :
  python leica_depth.py photo.jpg --body m11 --lens noctilux-50 --af-point 0.4,0.55
  python leica_depth.py photo.jpg --body q3 --frame 50 --look classic
  python leica_depth.py photo.jpg --body m11-monochrom --lens summilux-35 --bw-filter red
  python leica_depth.py photo.jpg --body m6 --film cinestill-800t --lens summilux-50-classic
  python leica_depth.py photo.jpg --lens thambar-90 --aperture 2.2
  python leica_depth.py photo.jpg --save-depth          # garde la profondeur (photo-depth.npz)
  python leica_depth.py photo.jpg --depth photo-depth.npz --aperture 2   # rejoue sans recalcul
  python leica_depth.py photo.jpg --save-profile mon_profil.json ...      # profil utilisateur
  python leica_depth.py --list                                            # boîtiers, objectifs...

Le caractère des objectifs, les looks et les films sont des approximations artistiques, pas des
mesures ni les traitements de Leica ou des fabricants de films. Les poids Depth Pro 2 sont sous
licence Apple « Research Purposes ».
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from dataclasses import asdict, dataclass, fields, replace
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

DIAG_35MM = math.hypot(36.0, 24.0)  # 43.27 mm, diagonale d'un capteur plein format

# ---------------------------------------------------------------------------------------------
# Boîtiers : format du capteur, monture, objectif fixe et recadrages, capteur N&B, film.
# ---------------------------------------------------------------------------------------------
BODIES: dict[str, dict] = {
    "m11": dict(name="M11", sensor=(36.0, 24.0), mount="M"),
    "m11-monochrom": dict(name="M11 Monochrom", sensor=(36.0, 24.0), mount="M", mono=True),
    "m10-r": dict(name="M10-R", sensor=(36.0, 24.0), mount="M"),
    "m6": dict(name="M6 (film 135)", sensor=(36.0, 24.0), mount="M", film=True),
    "q3": dict(name="Q3", sensor=(36.0, 24.0), fixed_lens="summilux-28-q",
               frames=(28, 35, 50, 75, 90)),
    "q3-43": dict(name="Q3 43", sensor=(36.0, 24.0), fixed_lens="apo-summicron-43-q",
                  frames=(43, 60, 75, 90, 120, 150)),
    "sl3": dict(name="SL3", sensor=(36.0, 24.0), mount="L"),
    "cl": dict(name="CL (APS-C)", sensor=(23.6, 15.6), mount="L"),
}
MOUNTS_ACCEPTED = {"M": {"M"}, "L": {"L", "M"}}  # un boîtier L prend les M avec une bague

# ---------------------------------------------------------------------------------------------
# Objectifs : focale, ouverture max, distance mini, monture, et « caractère » (approximatif).
#   blades/roundness : diaphragme ; bubble : liseré symétrique ; sa : aberration sphérique
#   (+ = sous-corrigée : arrière-plan doux, avant-plan cerclé) ; onion : pelures d'oignon ;
#   obstruction : disque central masqué (bokeh en anneau) ; cat_eye : œil de chat en bord de champ ;
#   glow : halo à pleine ouverture ; vignette ; loca : aberration chromatique longitudinale.
# ---------------------------------------------------------------------------------------------
def _lens(name, focal, ap, close, mount="M", **c):
    base = dict(blades=11, roundness=0.85, bubble=0.0, sa=0.1, onion=0.0, obstruction=0.0,
                cat_eye=0.3, glow=0.1, vignette=0.4, loca=0.015)
    return dict(name=name, focal_mm=focal, max_aperture=ap, close_focus_m=close, mount=mount,
                **{**base, **c})


LENSES: dict[str, dict] = {
    "noctilux-50": _lens("Noctilux-M 50 f/0.95 ASPH", 50, 0.95, 1.0, roundness=0.92, sa=0.3,
                         onion=0.25, cat_eye=0.55, glow=0.35, vignette=0.55, loca=0.035),
    "summilux-50": _lens("Summilux-M 50 f/1.4 ASPH", 50, 1.4, 0.7, sa=0.15, onion=0.2,
                         cat_eye=0.35, glow=0.15, vignette=0.40, loca=0.02),
    "summilux-50-classic": _lens("Summilux-M 50 f/1.4 (pré-ASPH)", 50, 1.4, 1.0, blades=10,
                                 roundness=0.75, sa=0.45, cat_eye=0.6, glow=0.45,
                                 vignette=0.55, loca=0.03),
    "summilux-35": _lens("Summilux-M 35 f/1.4 ASPH", 35, 1.4, 0.4, blades=9, roundness=0.80,
                         sa=0.15, onion=0.2, cat_eye=0.45, glow=0.12, vignette=0.45, loca=0.02),
    "summicron-28": _lens("Summicron-M 28 f/2 ASPH", 28, 2.0, 0.7, blades=9, roundness=0.70,
                          sa=0.08, onion=0.15, cat_eye=0.3, glow=0.05, loca=0.012),
    "apo-summicron-50": _lens("APO-Summicron-M 50 f/2 ASPH", 50, 2.0, 0.7, roundness=0.95,
                              sa=0.03, onion=0.1, cat_eye=0.2, glow=0.0, vignette=0.30,
                              loca=0.004),
    "summilux-75": _lens("Summilux-M 75 f/1.4", 75, 1.4, 0.75, roundness=0.88, sa=0.25,
                         cat_eye=0.35, glow=0.18, vignette=0.30, loca=0.025),
    "apo-summicron-90": _lens("APO-Summicron-M 90 f/2 ASPH", 90, 2.0, 1.0, roundness=0.95,
                              sa=0.03, onion=0.1, cat_eye=0.15, glow=0.0, vignette=0.25,
                              loca=0.004),
    "thambar-90": _lens("Thambar-M 90 f/2.2 (flou artistique)", 90, 2.2, 1.0, blades=20,
                        roundness=0.97, sa=0.7, obstruction=0.3, cat_eye=0.3, glow=0.7,
                        vignette=0.35, loca=0.03),
    "summilux-28-q": _lens("Summilux 28 f/1.7 ASPH (Q3)", 28, 1.7, 0.3, mount="Q", blades=9,
                           roundness=0.75, sa=0.08, onion=0.3, cat_eye=0.3, glow=0.06,
                           vignette=0.35, loca=0.012),
    "apo-summicron-43-q": _lens("APO-Summicron 43 f/2 ASPH (Q3 43)", 43, 2.0, 0.6, mount="Q",
                                roundness=0.9, sa=0.04, onion=0.15, cat_eye=0.2, glow=0.0,
                                vignette=0.3, loca=0.005),
    "summilux-tl-35": _lens("Summilux-TL 35 f/1.4 ASPH (APS-C)", 35, 1.4, 0.33, mount="L",
                            blades=9, roundness=0.8, sa=0.12, onion=0.2, cat_eye=0.3,
                            glow=0.1, vignette=0.35, loca=0.018),
}
LENS_CHARACTER_KEYS = ("blades", "roundness", "bubble", "sa", "onion", "obstruction", "cat_eye",
                       "glow", "vignette", "loca")

# Looks : contraste, saturation, virage (chaud en haut, froid en bas), noirs relevés,
# N&B (mélange ou None) et teinte du N&B (multiplie surtout les ombres).
LOOKS: dict[str, dict] = {
    "standard":      dict(contrast=0.0,  saturation=0.0,   split=0.0,  fade=0.0),
    "vivid":         dict(contrast=0.5,  saturation=0.30,  split=0.0,  fade=0.0),
    "natural":       dict(contrast=-0.3, saturation=-0.1,  split=0.0,  fade=0.01),
    "chrome":        dict(contrast=0.3,  saturation=-0.25, split=0.6,  fade=0.03),
    "classic":       dict(contrast=0.2,  saturation=-0.15, split=0.5,  fade=0.025),
    "contemporary":  dict(contrast=0.45, saturation=0.15,  split=-0.5, fade=0.0),
    "eternal":       dict(contrast=0.1,  saturation=-0.35, split=0.35, fade=0.05),
    "monochrome":    dict(contrast=0.3,  mono=True),
    "monochrome-hc": dict(contrast=0.9,  mono=True, mix=(0.50, 0.40, 0.10)),
    "selenium":      dict(contrast=0.45, mono=True, tone=(0.93, 0.97, 1.06)),
    "sepia":         dict(contrast=0.2,  mono=True, tone=(1.10, 0.98, 0.80), fade=0.02),
    "blue":          dict(contrast=0.3,  mono=True, tone=(0.82, 0.95, 1.15)),
}
BW_FILTERS = {  # réponse d'un capteur ou film N&B, avec filtre couleur devant l'objectif
    "none": (0.30, 0.50, 0.20), "yellow": (0.40, 0.50, 0.10), "orange": (0.55, 0.38, 0.07),
    "red": (0.72, 0.26, 0.02), "green": (0.20, 0.70, 0.10),
}
FILMS: dict[str, dict] = {
    "portra-400": dict(name="Portra 400", contrast=-0.15, saturation=-0.1, warmth=0.6, fade=0.02,
                       grain=0.8, grain_size=1.2, halation=0.25),
    "ektar-100": dict(name="Ektar 100", contrast=0.35, saturation=0.35, warmth=0.2, fade=0.0,
                      grain=0.35, grain_size=0.9, halation=0.15),
    "gold-200": dict(name="Gold 200", contrast=0.1, saturation=0.15, warmth=0.9, fade=0.02,
                     grain=0.7, grain_size=1.1, halation=0.2),
    "cinestill-800t": dict(name="CineStill 800T", contrast=0.1, saturation=0.05, warmth=-1.0,
                           fade=0.02, grain=1.1, grain_size=1.3, halation=0.9),
    "tri-x-400": dict(name="Tri-X 400", contrast=0.7, mono=(0.30, 0.45, 0.25), fade=0.0,
                      grain=1.3, grain_size=1.4, halation=0.1),
    "hp5-400": dict(name="HP5 Plus 400", contrast=0.4, mono=(0.32, 0.43, 0.25), fade=0.01,
                    grain=1.2, grain_size=1.3, halation=0.08),
}


@dataclass
class Settings:
    """Tous les réglages ; ce qui est enregistré dans un profil JSON."""

    # Boîtier et objectif
    body: str = "m11"
    lens: str | None = None                # None = objectif fixe du boîtier, ou summilux-50
    frame: float | None = None             # recadrage numérique en mm équivalent (Q3, Q3 43)
    film: str | None = None                # film (M6, ou n'importe quel boîtier)
    bw_filter: str = "none"                # filtre couleur pour le N&B
    aperture: float | None = None          # f-number ; None = pleine ouverture
    focus_distance: float | None = None    # mètres ; None = autofocus sur af_point
    af_point: tuple[float, float] = (0.5, 0.5)  # (x, y) normalisés dans le cadre final
    af_size: float = 0.03                  # taille de la zone AF spot (fraction de la diagonale)
    match_fov: bool = True                 # recadre la photo à l'angle de champ de l'objectif
    strict_close_focus: bool = False       # True : impose la distance mini de l'objectif
    # Caractère de l'objectif (None = valeur du préréglage)
    blades: int | None = None
    roundness: float | None = None
    bubble: float | None = None
    sa: float | None = None
    onion: float | None = None
    obstruction: float | None = None
    cat_eye: float | None = None
    glow: float | None = None
    vignette: float | None = None
    loca: float | None = None
    blade_rotation: float = 0.0            # degrés
    # Rendu du bokeh
    bokeh_strength: float = 1.0            # multiplie le flou physique
    highlight_boost: float = 3.0           # fait ressortir les boules de bokeh
    highlight_threshold: float = 0.85
    max_blur: float = 0.05                 # rayon max du flou, en fraction de la diagonale
    # Rendu couleur (réglages type boîtier, -2 à +2)
    look: str = "standard"
    exposure: float = 0.0                  # IL
    contrast: float = 0.0
    saturation: float = 0.0
    sharpening: float = 0.0
    warmth: float = 0.0                    # balance des blancs : - froid, + chaud
    grain: float | None = None             # 0 = aucun, 1 = léger, 3 = fort (None : selon film)
    grain_size: float | None = None
    halation: float | None = None          # halo rouge des hautes lumières (None : selon film)
    # Profondeur
    model: str = "auto"                    # auto, depthpro2-s, -b, -l, -h
    depth_max_side: int | None = None      # calcule la profondeur à taille réduite si besoin
    seed: int = 0


# ---------------------------------------------------------------------------------------------
# Outils image
# ---------------------------------------------------------------------------------------------
def srgb_to_linear(x: np.ndarray) -> np.ndarray:
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4).astype(np.float32)


def linear_to_srgb(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, 0.0, 1.0)
    return np.where(x <= 0.0031308, x * 12.92, 1.055 * x ** (1 / 2.4) - 0.055).astype(np.float32)


def luminance(x: np.ndarray) -> np.ndarray:
    return x[..., 0] * 0.2126 + x[..., 1] * 0.7152 + x[..., 2] * 0.0722


def gaussian_blur(img: np.ndarray, sigma: float, device: torch.device) -> np.ndarray:
    """Flou gaussien séparable (H, W) ou (H, W, C)."""
    if sigma <= 0.1:
        return img
    radius = int(math.ceil(3 * sigma))
    xs = torch.arange(-radius, radius + 1, dtype=torch.float32, device=device)
    k = torch.exp(-0.5 * (xs / sigma) ** 2)
    k = k / k.sum()
    t = torch.from_numpy(np.ascontiguousarray(img)).to(device)
    squeeze = t.ndim == 2
    t = t[None, None] if squeeze else t.permute(2, 0, 1)[:, None]
    pad_h = min(radius, t.shape[-2] - 1)
    pad_w = min(radius, t.shape[-1] - 1)
    t = F.pad(t, (pad_w, pad_w, 0, 0), mode="reflect")
    t = F.conv2d(t, k.view(1, 1, 1, -1)[..., radius - pad_w: radius + pad_w + 1])
    t = F.pad(t, (0, 0, pad_h, pad_h), mode="reflect")
    t = F.conv2d(t, k.view(1, 1, -1, 1)[..., radius - pad_h: radius + pad_h + 1, :])
    out = t[0, 0] if squeeze else t[:, 0].permute(1, 2, 0)
    return out.cpu().numpy()


def smoothstep(e0: float, e1: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - e0) / max(e1 - e0, 1e-6), 0.0, 1.0)
    return t * t * (3 - 2 * t)


# ---------------------------------------------------------------------------------------------
# 1-2. Profondeur
# ---------------------------------------------------------------------------------------------
def default_checkpoint_dir() -> Path:
    env = os.environ.get("DEPTHPRO2_CHECKPOINTS")
    if env:
        return Path(env)
    return Path(__file__).resolve().parent / "ml-depth-pro-2" / "checkpoints"


def estimate_depth(image: np.ndarray, f_px: float | None, s: Settings,
                   checkpoints: Path, device: torch.device) -> tuple[np.ndarray, float]:
    """Retourne la profondeur en mètres (H, W) et la focale en pixels."""
    import depth_pro_2.model as dp_model
    from depth_pro_2 import create_model_and_transforms

    dp_model.CHECKPOINT_DIR = checkpoints  # utilise les poids locaux s'ils y sont
    name = s.model
    if name == "auto":
        name = "depthpro2-h" if device.type in ("cuda", "mps") else "depthpro2-b"
    print(f"[profondeur] modèle {name} sur {device.type}")

    h, w = image.shape[:2]
    work, scale = image, 1.0
    if s.depth_max_side and max(h, w) > s.depth_max_side:
        scale = s.depth_max_side / max(h, w)
        size = (round(w * scale), round(h * scale))
        work = np.asarray(Image.fromarray(image).resize(size, Image.Resampling.LANCZOS))

    model, transform = create_model_and_transforms(name, device=device)
    t0 = time.time()
    with torch.inference_mode():
        pred = model.infer(transform(work), f_px=None if f_px is None else f_px * scale)
    focal = float(pred["focallength_px"]) / scale
    inv = pred["inverse_depth"].float()
    if scale != 1.0:  # on rééchantillonne l'inverse de la profondeur, plus régulier
        inv = F.interpolate(inv[None, None], size=(h, w), mode="bilinear",
                            align_corners=False)[0, 0]
    inv = inv.cpu().numpy()
    depth = np.where(inv > 0, focal / (w * np.maximum(inv, 1e-12)), np.inf).astype(np.float32)
    print(f"[profondeur] {time.time() - t0:.1f} s, focale {focal:.0f} px "
          f"({'EXIF' if f_px else 'estimée'})")
    del model
    return depth, focal


# ---------------------------------------------------------------------------------------------
# 3. Simulation optique
# ---------------------------------------------------------------------------------------------
_KERNEL_CACHE: dict = {}


def aperture_kernel(radius: float, s: Settings, rim: float,
                    shift: tuple[float, float] = (0.0, 0.0), clip: float = 1.04) -> np.ndarray:
    """Image d'un point flou (bokeh) de rayon `radius` pixels.

    Diaphragme à lamelles arrondies ; `rim` éclaire (+) ou adoucit (-) le bord (bulle de savon,
    aberration sphérique) ; pelures d'oignon ; obstruction centrale ; et œil de chat : le disque
    est coupé par un second disque de rayon `clip` décalé de `shift` (en rayons), comme par le
    fût de l'objectif. En fermant le diaphragme, la pupille rapetisse dans ce disque fixe : `shift`
    et `clip` grandissent relativement à elle et l'œil de chat disparaît.
    """
    key = (round(radius * 4) / 4, s.blades, round(s.roundness, 3), round(s.blade_rotation, 1),
           round(rim, 3), round(s.onion, 3), round(s.obstruction, 3),
           round(shift[0], 2), round(shift[1], 2), round(clip, 3))
    if key in _KERNEL_CACHE:
        return _KERNEL_CACHE[key]
    radius = key[0]
    if radius < 0.5:
        k = np.ones((1, 1), np.float32)
        _KERNEL_CACHE[key] = k
        return k
    ss = 4 if radius < 16 else 2 if radius < 60 else 1  # suréchantillonnage (anticrénelage)
    half = int(math.ceil(radius)) + 1
    n = 2 * half + 1
    c = (np.arange(n * ss, dtype=np.float32) + 0.5) / ss - half - 0.5
    x, y = np.meshgrid(c, c)
    rho = np.hypot(x, y)
    if s.blades >= 3:
        seg = 2 * math.pi / s.blades
        a = np.mod(np.arctan2(y, x) - math.radians(s.blade_rotation), seg) - seg / 2
        limit = radius * (s.roundness + (1 - s.roundness) * math.cos(seg / 2) / np.cos(a))
    else:
        limit = np.full_like(rho, radius)
    rn = rho / limit
    inside = rn <= 1.0
    if shift != (0.0, 0.0):
        inside &= np.hypot(x - shift[0] * radius, y - shift[1] * radius) <= radius * clip
    if s.obstruction > 0:
        inside &= rn >= s.obstruction
    weight = 1.0 + rim * rn ** 4
    if s.onion > 0:
        weight = weight * (1.0 + 0.25 * s.onion * np.sin(rn * 2 * math.pi * 6))
    weight = np.where(inside, np.maximum(weight, 0.08), 0.0).astype(np.float32)
    k = weight.reshape(n, ss, n, ss).mean(axis=(1, 3))
    total = k.sum()
    k = k / total if total > 0 else aperture_kernel(radius, s, rim)
    _KERNEL_CACHE[key] = k
    return k


def iris_at(s: Settings, max_aperture: float, N: float) -> dict:
    """Comportement du diaphragme à f/N.

    À pleine ouverture les lamelles sont escamotées : la pupille est ronde. Dès qu'on ferme, les
    lamelles dessinent leur polygone (atteint vers 1,5 diaph), de plus en plus anguleux aux
    petites ouvertures, où le rayon de courbure des lamelles devient grand devant la pupille.
    L'aberration sphérique (et le liseré bulle de savon) vient des rayons marginaux : elle
    diminue comme le carré du rapport d'ouverture. Les arêtes droites donnent des étoiles de
    diffraction sur les points lumineux nets, visibles à partir de 2 diaph environ.
    """
    k = N / max_aperture
    stops = 2 * math.log2(k)
    if s.blades < 3:
        return dict(k=k, stops=stops, roundness=1.0, sa=s.sa / k ** 2, bubble=s.bubble / k ** 2,
                    star=0.0)
    closing = float(smoothstep(0.0, 1.5, stops))
    polygon = closing * (1 - s.roundness + 0.8 * s.roundness * float(smoothstep(1.5, 7.0, stops)))
    roundness = 1 - min(polygon, 1.0)
    star = float(smoothstep(1.5, 4.5, stops)) * min(1.0, 5 * (1 - roundness))
    return dict(k=k, stops=stops, roundness=roundness, sa=s.sa / k ** 2,
                bubble=s.bubble / k ** 2, star=star)


def star_kernel(length: float, blades: int, rotation: float) -> np.ndarray:
    """Étoile de diffraction : une branche perpendiculaire à chaque arête du diaphragme.

    Nombre impair de lamelles : 2 branches par lamelle ; nombre pair : les branches opposées se
    superposent, une par lamelle (comme sur les vrais objectifs).
    """
    n = int(math.ceil(length)) + 2
    k = np.zeros((2 * n + 1, 2 * n + 1), np.float32)
    count = 2 * blades if blades % 2 else blades
    seg = 2 * math.pi / blades
    r = np.arange(0.75, length, 0.25, dtype=np.float32)
    w = np.exp(-3 * r / length) / (1 + r / 4)
    for i in range(count):
        a = math.radians(rotation) + seg / 2 + i * 2 * math.pi / count
        x, y = n + r * math.cos(a), n + r * math.sin(a)
        x0, y0 = np.floor(x).astype(int), np.floor(y).astype(int)
        fx, fy = x - x0, y - y0
        for dy, dx, ww in ((0, 0, (1 - fx) * (1 - fy)), (0, 1, fx * (1 - fy)),
                           (1, 0, (1 - fx) * fy), (1, 1, fx * fy)):
            np.add.at(k, (y0 + dy, x0 + dx), w * ww)
    return k / k.sum()


def fft_convolve(stack: torch.Tensor, kernels: list[np.ndarray]) -> torch.Tensor:
    """Convolution « same » de chaque canal (C, H, W) par son noyau, via FFT."""
    C, H, W = stack.shape
    kh = max(k.shape[0] for k in kernels)
    kw = max(k.shape[1] for k in kernels)
    fh, fw = H + kh - 1, W + kw - 1
    ker = torch.zeros((C, kh, kw), dtype=torch.float32, device=stack.device)
    for i, k in enumerate(kernels):
        oy, ox = (kh - k.shape[0]) // 2, (kw - k.shape[1]) // 2
        ker[i, oy:oy + k.shape[0], ox:ox + k.shape[1]] = torch.from_numpy(k)
    spec = torch.fft.rfft2(stack, s=(fh, fw)) * torch.fft.rfft2(ker, s=(fh, fw))
    full = torch.fft.irfft2(spec, s=(fh, fw))
    return full[:, kh // 2: kh // 2 + H, kw // 2: kw // 2 + W]


def blur_levels(max_abs: float) -> np.ndarray:
    """Rayons des couches : pas de 1 px pour les petits flous, puis géométriques (~12 %)."""
    rs, r = [0.0], 0.0
    while r < max_abs:
        r += max(1.0, 0.12 * r)
        rs.append(r)
    rs = np.array(rs, np.float32)
    return np.concatenate([-rs[:0:-1], rs])


def render_defocus(lin: np.ndarray, coc: np.ndarray, s: Settings,
                   device: torch.device, field_scale: float = 1.0,
                   stop_ratio: float = 1.0) -> np.ndarray:
    """Profondeur de champ par couches, composées du plus loin au plus proche.

    coc : rayon signé du cercle de confusion en pixels (+ derrière le plan net, - devant).
    Chaque couche est floutée par l'image d'un point flou puis superposée (opérateur « over »),
    ce qui laisse le flou d'avant-plan déborder sur le sujet net, mais pas l'arrière-plan.
    Avec l'œil de chat, la forme varie dans le champ : chaque couche est découpée en zones qui se
    recouvrent (poids en tente), chacune floutée par la forme de son emplacement. `field_scale`
    ramène l'image à sa place dans le champ quand elle ne couvre qu'une partie du capteur.
    `stop_ratio` (N / ouverture max) réduit l'œil de chat quand on ferme le diaphragme.
    """
    H, W = coc.shape
    levels = blur_levels(float(np.abs(coc).max()))
    levels = levels[(levels >= coc.min() - 1.0) & (levels <= coc.max() + 1.0)]
    if len(levels) < 2:
        return lin
    idx = np.clip(np.searchsorted(levels, coc, side="right") - 1, 0, len(levels) - 2)
    t = ((coc - levels[idx]) / (levels[idx + 1] - levels[idx])).clip(0, 1).astype(np.float32)

    gx = gy = 7  # grille des zones pour l'œil de chat (assez fine pour ne pas dédoubler)
    cxs, cys = np.linspace(0, W - 1, gx), np.linspace(0, H - 1, gy)
    half_diag = math.hypot(W, H) / 2 / field_scale
    img = torch.from_numpy(lin).to(device).permute(2, 0, 1)
    out = torch.zeros_like(img)
    total = torch.zeros((1, H, W), device=device)
    ca = s.loca
    clip = 1.04 * stop_ratio
    corner = 1.3 * s.cat_eye * (math.hypot(W, H) / 2 / half_diag) ** 1.5
    cat_eye = s.cat_eye > 0 and stop_ratio * (1.04 - corner) < 1.0  # sinon plus aucune coupure
    for k in range(len(levels) - 1, -1, -1):  # du plus loin (+) au plus proche (-)
        mask = np.where(idx == k, 1.0 - t, 0.0) + np.where(idx == k - 1, t, 0.0)
        ys, xs = np.nonzero(mask > 1e-4)
        if len(ys) == 0:
            continue
        r = float(levels[k])
        # aberration sphérique sous-corrigée : bord doux derrière, cerclé devant
        rim = s.bubble + (s.sa if r < 0 else -0.6 * s.sa)
        scales = [1 - ca, 1 + ca, 1 - ca, 1.0] if r > 0 else [1 + ca, 1 - ca, 1 + ca, 1.0]
        zones = [(None, (0.0, 0.0))]
        if cat_eye and abs(r) >= 3:
            zones = []
            for cy in cys:
                for cx in cxs:
                    fx, fy = (cx - W / 2) / half_diag, (cy - H / 2) / half_diag
                    amount = 1.3 * s.cat_eye * math.hypot(fx, fy) ** 1.5 * stop_ratio
                    norm = math.hypot(fx, fy) or 1.0
                    zones.append(((cx, cy), (amount * fx / norm, amount * fy / norm)))
        y_min, y_max, x_min, x_max = ys.min(), ys.max(), xs.min(), xs.max()
        acc = None  # somme des zones de la couche, composée une fois complète
        for center, shift in zones:
            kernels = [aperture_kernel(abs(r) * sc, s, rim, shift, clip) for sc in scales]
            pad = max(kk.shape[0] for kk in kernels) // 2 + 1
            if center is None:
                zy0, zy1, zx0, zx1 = y_min, y_max + 1, x_min, x_max + 1
                weight = None
            else:  # zone en tente autour de son centre
                dx, dy = cxs[1] - cxs[0], cys[1] - cys[0]
                zx0, zx1 = max(int(center[0] - dx), x_min), min(int(center[0] + dx) + 1, x_max + 1)
                zy0, zy1 = max(int(center[1] - dy), y_min), min(int(center[1] + dy) + 1, y_max + 1)
                if zx0 >= zx1 or zy0 >= zy1:
                    continue
                wx = np.clip(1 - np.abs(np.arange(zx0, zx1) - center[0]) / dx, 0, 1)
                wy = np.clip(1 - np.abs(np.arange(zy0, zy1) - center[1]) / dy, 0, 1)
                weight = (wy[:, None] * wx[None, :]).astype(np.float32)
            zm = mask[zy0:zy1, zx0:zx1]
            if weight is not None:
                zm = zm * weight
            if not (zm > 1e-4).any():
                continue
            y0, y1 = max(zy0 - pad, 0), min(zy1 + pad, H)
            x0, x1 = max(zx0 - pad, 0), min(zx1 + pad, W)
            m = np.zeros((y1 - y0, x1 - x0), np.float32)
            m[zy0 - y0:zy1 - y0, zx0 - x0:zx1 - x0] = zm
            mt = torch.from_numpy(m).to(device)[None]
            stack = torch.cat([img[:, y0:y1, x0:x1] * mt, mt], dim=0)
            if abs(r) >= 0.5:
                stack = fft_convolve(stack, kernels).clamp_min(0)
            if center is None:
                _composite(out, total, stack[:3], stack[3:].clamp(0, 1), (y0, y1, x0, x1))
            else:
                if acc is None:
                    acc = torch.zeros((4, H, W), device=device)
                acc[:, y0:y1, x0:x1] += stack
        if acc is not None:
            _composite(out, total, acc[:3], acc[3:].clamp(0, 1), (0, H, 0, W))
    result = out / total.clamp_min(1e-4)
    result = torch.where(total > 1e-4, result, img)
    return result.permute(1, 2, 0).cpu().numpy()


def _composite(out, total, color, alpha, box):
    y0, y1, x0, x1 = box
    out[:, y0:y1, x0:x1] = color + out[:, y0:y1, x0:x1] * (1 - alpha)
    total[:, y0:y1, x0:x1] = alpha + total[:, y0:y1, x0:x1] * (1 - alpha)


def dof_summary(f: float, N: float, S: float, coc_mm: float) -> str:
    """Profondeur de champ comme sur l'échelle de l'objectif (cercle de confusion du format)."""
    Hm = f * f / (N * coc_mm) + f
    near = S * (Hm - f) / (Hm + S - 2 * f)
    far = S * (Hm - f) / (Hm - S) if S < Hm else math.inf
    far_s = "∞" if math.isinf(far) else f"{far / 1000:.2f} m"
    return f"zone nette {near / 1000:.2f} m → {far_s} (hyperfocale {Hm / 1000:.1f} m)"


# ---------------------------------------------------------------------------------------------
# Rendu couleur, film
# ---------------------------------------------------------------------------------------------
def apply_look(rgb: np.ndarray, look: dict, contrast: float, saturation: float,
               mono_mix: tuple | None) -> np.ndarray:
    contrast = look.get("contrast", 0.0) + contrast
    saturation = look.get("saturation", 0.0) + saturation
    split = look.get("split", 0.0)
    fade = look.get("fade", 0.0)

    if mono_mix is not None:
        y = np.clip(rgb @ np.array(mono_mix, np.float32), 0, 1)
        rgb = np.repeat(y[..., None], 3, axis=2)
        if "tone" in look:  # virage : surtout dans les ombres et tons moyens
            tone = np.array(look["tone"], np.float32)
            rgb = rgb * (tone + (1 - tone) * y[..., None] ** 2)
    else:
        y = luminance(rgb)[..., None]
        rgb = y + (rgb - y) * (1.0 + saturation)
        if split:
            yy = luminance(np.clip(rgb, 0, 1))[..., None]
            warm = np.array([1.0, 0.45, -0.6], np.float32) * 0.025 * split
            cool = np.array([-0.5, 0.0, 0.6], np.float32) * 0.02 * split
            rgb = rgb + warm * smoothstep(0.5, 1.0, yy) + cool * (1 - smoothstep(0.0, 0.5, yy))

    rgb = np.clip(rgb, 0, 1)
    if contrast >= 0:  # courbe en S
        rgb = rgb + (rgb * rgb * (3 - 2 * rgb) - rgb) * min(contrast, 1.5)
    else:
        rgb = 0.5 + (rgb - 0.5) * (1 + 0.35 * contrast)
    if fade:
        rgb = fade + rgb * (1 - fade)
    return np.clip(rgb, 0, 1).astype(np.float32)


def add_halation(lin: np.ndarray, amount: float, mono: bool, device: torch.device) -> np.ndarray:
    """Halo des hautes lumières renvoyé par le support du film (rouge-orangé en couleur)."""
    if amount <= 0:
        return lin
    H, W = lin.shape[:2]
    hl = np.maximum(luminance(lin) - 0.6, 0)  # n'apparaît que sur les zones très exposées
    diag = math.hypot(W, H)
    halo = 0.6 * gaussian_blur(hl, 0.004 * diag, device) + 0.4 * gaussian_blur(hl, 0.012 * diag,
                                                                               device)
    tint = np.array([0.6, 0.6, 0.6] if mono else [1.0, 0.32, 0.1], np.float32)
    return lin + amount * 1.5 * halo[..., None] * tint


def add_grain(rgb: np.ndarray, amount: float, size: float, color: bool, seed: int,
              device: torch.device) -> np.ndarray:
    if amount <= 0:
        return rgb
    rng = np.random.default_rng(seed)
    H, W = rgb.shape[:2]
    sigma = 0.55 * size * max(math.hypot(H, W) / 3000.0, 0.5)

    def field():
        n = gaussian_blur(rng.standard_normal((H, W)).astype(np.float32), sigma, device)
        return n / (n.std() + 1e-6)

    shared = field()
    noise = np.repeat(shared[..., None], 3, axis=2)
    if color:  # grain couleur : chaque couche du film a un peu de grain propre
        noise = 0.75 * noise + 0.25 * np.stack([field() for _ in range(3)], axis=2)
    y = luminance(rgb)
    amp = 0.025 * amount * (0.35 + 2.6 * y * (1 - y))  # surtout dans les tons moyens
    return np.clip(rgb + noise * amp[..., None], 0, 1)


# ---------------------------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------------------------
def resolve_settings(args: argparse.Namespace) -> Settings:
    names = {f.name for f in fields(Settings)}
    merged = asdict(Settings())
    if args.profile:
        profile = json.loads(Path(args.profile).read_text())
        unknown = set(profile) - names
        if unknown:
            sys.exit(f"Clés inconnues dans le profil : {', '.join(sorted(unknown))}")
        merged.update(profile)
    merged.update({k: v for k, v in vars(args).items() if k in names and v is not None})
    for key, table in (("body", BODIES), ("look", LOOKS), ("bw_filter", BW_FILTERS)):
        if merged[key] not in table:
            sys.exit(f"{key} inconnu {merged[key]!r} ; choix : {', '.join(table)}")
    if merged["film"] is not None and merged["film"] not in FILMS:
        sys.exit(f"Film inconnu {merged['film']!r} ; choix : {', '.join(FILMS)}")
    merged["af_point"] = tuple(merged["af_point"])
    return Settings(**merged)


def setup_body_and_lens(s: Settings) -> tuple[dict, dict]:
    """Applique les règles du boîtier : objectif fixe, monture, film."""
    body = BODIES[s.body]
    if "fixed_lens" in body:
        if s.lens and s.lens != body["fixed_lens"]:
            print(f"[boîtier] le {body['name']} a un objectif fixe : {s.lens} ignoré")
        s.lens = body["fixed_lens"]
    elif s.lens is None:
        s.lens = "summilux-50"
    if s.lens not in LENSES:
        sys.exit(f"Objectif inconnu {s.lens!r} ; choix : {', '.join(LENSES)}")
    lens = LENSES[s.lens]
    if "fixed_lens" not in body and lens["mount"] not in MOUNTS_ACCEPTED[body["mount"]]:
        sys.exit(f"{lens['name']} (monture {lens['mount']}) ne se monte pas sur le "
                 f"{body['name']} (monture {body['mount']})")
    if body.get("film") and s.film is None:
        s.film = "portra-400"
    if s.frame is not None and "frames" not in body:
        print(f"[boîtier] le {body['name']} n'a pas de recadrage numérique : --frame ignoré")
        s.frame = None
    for key in LENS_CHARACTER_KEYS:  # caractère du préréglage sauf réglage explicite
        if getattr(s, key) is None:
            setattr(s, key, lens[key])
    s.blades = int(s.blades)
    return body, lens


def run(args: argparse.Namespace) -> None:
    s = resolve_settings(args)
    body, lens = setup_body_and_lens(s)
    if args.save_profile:
        Path(args.save_profile).write_text(json.dumps(asdict(s), indent=2, ensure_ascii=False))
        print(f"[profil] enregistré dans {args.save_profile}")

    N = s.aperture if s.aperture is not None else lens["max_aperture"]
    if N < lens["max_aperture"]:
        print(f"[objectif] f/{N} impossible, ouverture max f/{lens['max_aperture']}")
        N = lens["max_aperture"]
    iris = iris_at(s, lens["max_aperture"], N)
    optics = replace(s, roundness=iris["roundness"], sa=iris["sa"], bubble=iris["bubble"])
    film = FILMS.get(s.film) if s.film else None
    look = LOOKS[s.look]
    mono_mix = None  # N&B : capteur Monochrom, film N&B, ou look N&B
    if film and "mono" in film:
        mono_mix = film["mono"]
    elif body.get("mono") or look.get("mono"):
        mono_mix = look.get("mix") or BW_FILTERS[s.bw_filter]
        if s.bw_filter != "none":
            mono_mix = BW_FILTERS[s.bw_filter]
        if body.get("mono") and not look.get("mono"):
            look = LOOKS["monochrome"]
    grain = s.grain if s.grain is not None else (film["grain"] if film else 0.0)
    grain_size = s.grain_size if s.grain_size is not None else (
        film["grain_size"] if film else 1.0)
    halation = s.halation if s.halation is not None else (film["halation"] if film else 0.0)

    device = torch.device(args.device) if args.device else (
        torch.device("cuda") if torch.cuda.is_available()
        else torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu"))

    # 1. Photo
    from depth_pro_2 import load_rgb
    src = Path(args.input)
    image, exif_f_px = load_rgb(src)
    H, W = image.shape[:2]
    print(f"[photo] {src.name} {W}x{H}")

    # 2. Profondeur
    if args.depth:
        data = np.load(args.depth)
        depth, f_px = data["depth"].astype(np.float32), float(data["focallength_px"])
        if depth.shape != (H, W):
            sys.exit(f"La profondeur {depth.shape} ne correspond pas à la photo {(H, W)}.")
        print(f"[profondeur] chargée depuis {args.depth}")
    else:
        depth, f_px = estimate_depth(image, exif_f_px, s, Path(args.checkpoints), device)
    out_path = Path(args.output) if args.output else src.with_name(f"{src.stem}-leica.jpg")
    if args.save_depth:
        npz = out_path.with_name(f"{src.stem}-depth.npz")
        np.savez_compressed(npz, depth=depth, focallength_px=f_px)
        finite = np.isfinite(depth)
        lo, hi = np.percentile(depth[finite], [2, 98]) if finite.any() else (1, 2)
        inv = np.where(finite, 1 / np.clip(depth, lo, hi), 1 / hi)
        vis = (255 * (inv - 1 / hi) / (1 / lo - 1 / hi)).clip(0, 255).astype(np.uint8)
        Image.fromarray(vis).save(npz.with_suffix(".png"))
        print(f"[profondeur] enregistrée : {npz} et {npz.with_suffix('.png')}")

    # 3a. Cadrage : angle de champ de l'objectif sur ce capteur, puis recadrage numérique (Q)
    sensor_diag = math.hypot(*body["sensor"])
    crop_factor = DIAG_35MM / sensor_diag
    f_lens = float(lens["focal_mm"])
    f_eq = f_lens * crop_factor
    f35_photo = f_px * DIAG_35MM / math.hypot(W, H)
    image_eq = f_eq  # focale équivalente du cadre de l'image : par défaut, celui de l'objectif
    if s.match_fov and f_eq > f35_photo * 1.02:
        ratio = f35_photo / f_eq
        cw, ch = round(W * ratio), round(H * ratio)
        x0, y0 = (W - cw) // 2, (H - ch) // 2
        image, depth = image[y0:y0 + ch, x0:x0 + cw], depth[y0:y0 + ch, x0:x0 + cw]
        H, W = ch, cw
        print(f"[cadrage] photo ≈ {f35_photo:.0f} mm éq. → {W}x{H} pour {f_eq:.0f} mm éq.")
    elif f_eq < f35_photo * 0.98:
        image_eq = f35_photo  # la photo ne couvre qu'une partie du capteur
        print(f"[cadrage] la photo (≈ {f35_photo:.0f} mm éq.) est plus serrée que "
              f"{f_eq:.0f} mm éq. : elle couvre {100 * f_eq / f35_photo:.0f} % de la diagonale "
              "du capteur")
    px_per_mm = math.hypot(W, H) / (sensor_diag * f_eq / image_eq)
    frame_ratio = 1.0
    if s.frame is not None:
        frame_ratio = min(1.0, image_eq / s.frame)
        print(f"[cadrage] recadrage numérique {s.frame:g} mm éq. "
              f"({W * frame_ratio:.0f}x{H * frame_ratio:.0f} px)")

    # 3b. Mise au point (le collimateur est donné dans le cadre final)
    finite = np.isfinite(depth)
    if s.focus_distance is not None:
        S = float(s.focus_distance)
        print(f"[MAP] manuelle à {S:.2f} m")
    else:
        ax = 0.5 + (s.af_point[0] - 0.5) * frame_ratio
        ay = 0.5 + (s.af_point[1] - 0.5) * frame_ratio
        r = max(2, int(s.af_size * frame_ratio * math.hypot(W, H) / 2))
        cx, cy = int(ax * (W - 1)), int(ay * (H - 1))
        win = depth[max(cy - r, 0):cy + r + 1, max(cx - r, 0):cx + r + 1]
        win = win[np.isfinite(win)]
        S = float(np.median(win)) if win.size else float(np.median(depth[finite]))
        print(f"[MAP] AF spot ({s.af_point[0]:.2f}, {s.af_point[1]:.2f}) → {S:.2f} m")
    if S < lens["close_focus_m"]:
        if s.strict_close_focus:
            print(f"[MAP] {S:.2f} m < distance mini {lens['close_focus_m']} m : MAP à la "
                  "distance mini")
            S = lens["close_focus_m"]
        else:
            print(f"[MAP] {S:.2f} m est sous la distance mini de l'objectif "
                  f"({lens['close_focus_m']} m) ; conservée (--strict-close-focus pour l'imposer)")
    coc_limit = 0.03 / crop_factor
    print(f"[boîtier] {body['name']}{' · ' + film['name'] if film else ''} · {lens['name']} "
          f"à f/{N:g}, MAP {S:.2f} m, {dof_summary(f_lens, N, S * 1000, coc_limit)}")

    # 3c. Cercle de confusion (rayon signé en pixels)
    f, Smm = f_lens, S * 1000.0
    d = np.maximum(np.where(finite, depth * 1000.0, np.inf), f * 1.01)
    coc_mm = (f * f) / (N * (Smm - f)) * (1.0 - Smm / d)
    coc = (0.5 * coc_mm * px_per_mm * s.bokeh_strength).astype(np.float32)
    limit = s.max_blur * math.hypot(W, H)
    coc = np.clip(coc, -limit, limit)
    print(f"[bokeh] rayon max {np.abs(coc).max():.1f} px (arrière-plan {coc.max():.1f}, "
          f"avant-plan {-coc.min():.1f}){' · œil de chat' if s.cat_eye > 0 else ''}")
    shape = "rond" if iris["roundness"] > 0.995 else f"{s.blades} lamelles, arrondi {iris['roundness']:.2f}"
    diffraction_px = 0.42 * 0.00055 * N * px_per_mm  # sigma de la tache d'Airy, en pixels
    stars = f", étoiles {iris['star']:.2f}" if iris["star"] > 0.02 else ""
    print(f"[ouverture] {iris['stops']:+.1f} diaph : diaphragme {shape}{stars}, "
          f"diffraction {diffraction_px:.2f} px")

    # 3d. Pipeline linéaire : netteté, exposition, balance, hautes lumières, bokeh, glow, vignetage
    t0 = time.time()
    rgb = image.astype(np.float32) / 255.0
    sharp = 0.35 + 0.25 * s.sharpening
    if sharp > 0:
        rgb = np.clip(rgb + sharp * (rgb - gaussian_blur(rgb, 1.0, device)), 0, 1)
    lin = srgb_to_linear(rgb) * (2.0 ** s.exposure)
    warmth = s.warmth + (film.get("warmth", 0.0) if film else 0.0)
    lin *= np.array([1 + 0.04 * warmth, 1.0, 1 - 0.04 * warmth], np.float32)
    boost = 1.0 + s.highlight_boost * smoothstep(s.highlight_threshold, 1.0, luminance(lin))
    lin = lin * boost[..., None]
    sources = lin
    lin = render_defocus(lin, coc, optics, device, f_eq / image_eq, iris["k"])
    if iris["star"] > 0.02:  # étoiles sur les points lumineux nets (sources dans le plan net)
        length = 0.035 * math.hypot(W, H) * min(N / 11, 1.5)
        # seules les sources ponctuelles très lumineuses (pas les grandes plages claires)
        hl = np.maximum(sources - 1.5, 0) * (np.abs(coc) < 1.5)[..., None]
        hl = np.maximum(hl - gaussian_blur(hl, 0.004 * math.hypot(W, H), device), 0)
        if hl.any():
            ker = star_kernel(length, s.blades, s.blade_rotation)
            t = torch.from_numpy(np.ascontiguousarray(hl.transpose(2, 0, 1))).to(device)
            star = fft_convolve(t, [ker] * 3).clamp_min(0).permute(1, 2, 0).cpu().numpy()
            lin = lin + 6.0 * iris["star"] * star
    if diffraction_px > 0.3:  # la diffraction adoucit tout aux petites ouvertures
        lin = gaussian_blur(lin, diffraction_px, device)

    wide_open = lens["max_aperture"] / N  # 1 à pleine ouverture, diminue en fermant
    if s.glow > 0:
        hl = np.maximum(lin - 0.5, 0)
        lin = lin + s.glow * wide_open ** 2 * gaussian_blur(hl, 0.006 * math.hypot(W, H), device)
    if s.vignette > 0:
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        rn = np.hypot((xx - W / 2) / (W / 2), (yy - H / 2) / (H / 2)) / math.sqrt(2)
        amount = s.vignette * min(1.0, max(0.15, 1 - math.log2(1 / wide_open) / 2.5))
        lin = lin * (1 - amount * rn ** 2.5)[..., None]
    lin = add_halation(lin, halation, mono_mix is not None, device)
    if film:  # épaule du film : les hautes lumières s'arrondissent au lieu de brûler
        lin = lin * 1.25 / (1 + 0.25 * lin)
    rgb = linear_to_srgb(lin)
    print(f"[rendu] {time.time() - t0:.1f} s")

    # Look ou film, grain, recadrage numérique
    if film:
        film_look = {k: film[k] for k in ("contrast", "saturation", "fade") if k in film}
        rgb = apply_look(rgb, film_look, 0.25 * s.contrast, 0.15 * s.saturation, mono_mix)
    else:
        rgb = apply_look(rgb, look, 0.25 * s.contrast, 0.15 * s.saturation, mono_mix)
    if frame_ratio < 1.0:
        fw, fh = round(W * frame_ratio), round(H * frame_ratio)
        fx, fy = (W - fw) // 2, (H - fh) // 2
        rgb = rgb[fy:fy + fh, fx:fx + fw]
    rgb = add_grain(rgb, grain, grain_size, mono_mix is None, s.seed, device)

    # 4. Sauvegarde, avec l'EXIF d'origine (orientation remise à 1 : l'image est déjà droite).
    # Make et Model restent ceux de l'appareil d'origine : l'image ne se présente pas comme
    # sortie d'un Leica ; le logiciel est indiqué.
    result = Image.fromarray((rgb * 255 + 0.5).astype(np.uint8))
    with Image.open(src) as original:
        exif = original.getexif()
    exif[0x0112] = 1
    exif[0x0131] = (f"leica_depth.py (simulation {body['name']}, {lens['name']} f/{N:g}"
                    f"{', ' + film['name'] if film else ''})")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    save_kwargs = {"exif": exif.tobytes()}
    if out_path.suffix.lower() in (".jpg", ".jpeg"):
        save_kwargs.update(quality=95, subsampling=0)
    result.save(out_path, **save_kwargs)
    print(f"[sortie] {out_path}")


def print_catalog() -> None:
    print("Boîtiers :")
    for k, b in BODIES.items():
        extra = (f"objectif fixe {b['fixed_lens']}, recadrages {b['frames']}" if "fixed_lens" in b
                 else f"monture {b['mount']}")
        print(f"  {k:16} {b['name']:16} capteur {b['sensor'][0]}x{b['sensor'][1]} mm, {extra}"
              f"{', N&B' if b.get('mono') else ''}{', film' if b.get('film') else ''}")
    print("Objectifs :")
    for k, lz in LENSES.items():
        print(f"  {k:20} {lz['name']} (monture {lz['mount']}, MAP mini {lz['close_focus_m']} m)")
    print("Looks :", ", ".join(LOOKS))
    print("Films :", ", ".join(f"{k} ({v['name']})" for k, v in FILMS.items()))
    print("Filtres N&B :", ", ".join(BW_FILTERS))


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Simule un boîtier et un objectif Leica sur une photo grâce à Depth Pro 2.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("input", nargs="?", help="photo d'entrée (JPEG, PNG, HEIC...)")
    p.add_argument("-o", "--output", help="fichier de sortie (défaut : <photo>-leica.jpg)")
    p.add_argument("--list", action="store_true", help="liste boîtiers, objectifs, looks, films")

    g = p.add_argument_group("boîtier et objectif")
    g.add_argument("--body", choices=list(BODIES), help="boîtier simulé (défaut m11)")
    g.add_argument("--lens", choices=list(LENSES),
                   help="objectif (défaut : celui du Q, sinon summilux-50)")
    g.add_argument("--frame", type=float, help="recadrage numérique du Q en mm équivalent")
    g.add_argument("--film", choices=list(FILMS), help="film (M6 : portra-400 par défaut)")
    g.add_argument("--bw-filter", choices=list(BW_FILTERS), help="filtre couleur pour le N&B")
    g.add_argument("--aperture", "-f", type=float, help="ouverture f/N (défaut : pleine ouverture)")
    g.add_argument("--focus-distance", type=float, help="mise au point manuelle en mètres")
    g.add_argument("--af-point", type=lambda v: tuple(float(x) for x in v.split(",")),
                   help="collimateur AF x,y entre 0 et 1 (défaut 0.5,0.5)")
    g.add_argument("--af-size", type=float, help="taille de la zone AF (fraction de la diagonale)")
    g.add_argument("--match-fov", action=argparse.BooleanOptionalAction, default=None,
                   help="recadre la photo à l'angle de champ de l'objectif")
    g.add_argument("--strict-close-focus", action=argparse.BooleanOptionalAction, default=None,
                   help="refuse une MAP plus proche que la distance mini de l'objectif")

    g = p.add_argument_group("caractère de l'objectif (remplace le préréglage)")
    g.add_argument("--blades", type=int, help="nombre de lamelles du diaphragme")
    g.add_argument("--roundness", type=float, help="arrondi des lamelles une fois diaphragmé (rond à pleine ouverture)")
    g.add_argument("--bubble", type=float, help="liseré lumineux symétrique (bulle de savon)")
    g.add_argument("--sa", type=float, help="aberration sphérique : bokeh doux derrière, cerclé "
                                            "devant (négatif : l'inverse)")
    g.add_argument("--onion", type=float, help="pelures d'oignon (lentilles asphériques)")
    g.add_argument("--obstruction", type=float, help="disque central masqué, bokeh en anneau")
    g.add_argument("--cat-eye", type=float, help="œil de chat en bord de champ (0 = désactivé, "
                                                 "plus rapide)")
    g.add_argument("--glow", type=float, help="halo des hautes lumières à pleine ouverture")
    g.add_argument("--vignette", type=float, help="vignetage à pleine ouverture (0 à 1)")
    g.add_argument("--loca", type=float, help="aberration chromatique longitudinale")
    g.add_argument("--blade-rotation", type=float, help="rotation du diaphragme en degrés")
    g.add_argument("--bokeh-strength", type=float, help="multiplie le flou physique")
    g.add_argument("--highlight-boost", type=float, help="intensité des boules de bokeh")
    g.add_argument("--highlight-threshold", type=float, help="seuil des hautes lumières (0-1)")
    g.add_argument("--max-blur", type=float, help="rayon de flou max (fraction de la diagonale)")

    g = p.add_argument_group("rendu (comme les menus du boîtier, -2 à +2)")
    g.add_argument("--look", choices=list(LOOKS), help="style d'image (défaut standard)")
    g.add_argument("--exposure", type=float, help="correction d'exposition en IL")
    g.add_argument("--contrast", type=float, help="contraste -2..+2")
    g.add_argument("--saturation", type=float, help="saturation -2..+2")
    g.add_argument("--sharpening", type=float, help="netteté -2..+2")
    g.add_argument("--warmth", type=float, help="balance des blancs : -2 froid .. +2 chaud")
    g.add_argument("--grain", type=float, help="grain (0 = aucun ; défaut : selon le film)")
    g.add_argument("--grain-size", type=float, help="taille du grain")
    g.add_argument("--halation", type=float, help="halo rouge du film (défaut : selon le film)")
    g.add_argument("--seed", type=int, help="graine du grain")

    g = p.add_argument_group("profondeur et profils")
    g.add_argument("--model", choices=["auto", "depthpro2-s", "depthpro2-b", "depthpro2-l",
                                       "depthpro2-h"],
                   help="taille de Depth Pro 2 (auto : H sur GPU, B sur CPU)")
    g.add_argument("--depth-max-side", type=int,
                   help="calcule la profondeur à cette taille max (moins de mémoire)")
    g.add_argument("--depth", help="réutilise une profondeur .npz déjà calculée")
    g.add_argument("--save-depth", action="store_true", help="enregistre la profondeur")
    g.add_argument("--checkpoints", default=str(default_checkpoint_dir()),
                   help="dossier des poids Depth Pro 2")
    g.add_argument("--device", help="cpu, cuda ou mps (défaut : automatique)")
    g.add_argument("--profile", help="charge un profil utilisateur JSON")
    g.add_argument("--save-profile", help="enregistre les réglages dans un profil JSON")
    args = p.parse_args(argv)
    if args.list:
        print_catalog()
        sys.exit(0)
    if not args.input:
        p.error("photo d'entrée manquante")
    return args


if __name__ == "__main__":
    run(parse_args())
