#!/usr/bin/env python3
"""Simulation d'objectif Leica à partir d'une carte de profondeur Apple Depth Pro 2.

Étapes :
  1. Charge une photo (orientation EXIF corrigée, focale EXIF lue si présente).
  2. Calcule la profondeur métrique de chaque pixel avec Depth Pro 2.
  3. Simule un objectif Leica : flou de défocalisation physique (cercle de confusion calculé
     à partir de la focale, de l'ouverture et de la distance de mise au point sur un capteur
     24x36), bokeh à lamelles, liseré « bulle de savon », aberration chromatique longitudinale,
     « glow » à pleine ouverture, vignetage, puis rendu couleur façon boîtier (look, contraste,
     saturation, netteté, grain), avec des réglages de -2 à +2 comme dans les menus de l'appareil.
  4. Sauvegarde le résultat (EXIF d'origine conservé), et en option la profondeur.

Exemples :
  python leica_depth.py photo.jpg
  python leica_depth.py photo.jpg -o rendu.jpg --lens noctilux-50 --aperture 0.95 --af-point 0.4,0.55
  python leica_depth.py photo.jpg --lens apo-summicron-90 --aperture 2.8 --look monochrome-hc --grain 1
  python leica_depth.py photo.jpg --save-depth          # garde la profondeur (photo-depth.npz)
  python leica_depth.py photo.jpg --depth photo-depth.npz --aperture 2   # rejoue sans recalcul
  python leica_depth.py photo.jpg --save-profile mon_profil.json ...      # comme un profil utilisateur
  python leica_depth.py photo.jpg --profile mon_profil.json

Les caractères des objectifs (lamelles, glow, vignetage...) sont des approximations artistiques,
pas des mesures optiques. Les poids Depth Pro 2 sont sous licence Apple « Research Purposes ».
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps

DIAG_35MM = math.hypot(36.0, 24.0)  # 43.27 mm, diagonale d'un capteur plein format

# ---------------------------------------------------------------------------------------------
# Objectifs : focale, ouverture max, distance mini, et « caractère » (approximatif).
# ---------------------------------------------------------------------------------------------
LENSES: dict[str, dict] = {
    "noctilux-50": dict(name="Noctilux-M 50 f/0.95", focal_mm=50, max_aperture=0.95,
                        close_focus_m=1.0, blades=11, roundness=0.92, bubble=0.25, glow=0.35,
                        vignette=0.55, loca=0.035),
    "summilux-50": dict(name="Summilux-M 50 f/1.4", focal_mm=50, max_aperture=1.4,
                        close_focus_m=0.7, blades=11, roundness=0.85, bubble=0.12, glow=0.15,
                        vignette=0.40, loca=0.02),
    "summilux-35": dict(name="Summilux-M 35 f/1.4", focal_mm=35, max_aperture=1.4,
                        close_focus_m=0.4, blades=9, roundness=0.80, bubble=0.10, glow=0.12,
                        vignette=0.45, loca=0.02),
    "summilux-28-q": dict(name="Summilux 28 f/1.7 (type Q)", focal_mm=28, max_aperture=1.7,
                          close_focus_m=0.3, blades=9, roundness=0.75, bubble=0.06, glow=0.06,
                          vignette=0.35, loca=0.012),
    "summicron-28": dict(name="Summicron-M 28 f/2", focal_mm=28, max_aperture=2.0,
                         close_focus_m=0.7, blades=9, roundness=0.70, bubble=0.05, glow=0.05,
                         vignette=0.40, loca=0.012),
    "apo-summicron-50": dict(name="APO-Summicron-M 50 f/2", focal_mm=50, max_aperture=2.0,
                             close_focus_m=0.7, blades=11, roundness=0.95, bubble=0.03, glow=0.0,
                             vignette=0.30, loca=0.004),
    "summilux-75": dict(name="Summilux-M 75 f/1.4", focal_mm=75, max_aperture=1.4,
                        close_focus_m=0.75, blades=11, roundness=0.88, bubble=0.10, glow=0.18,
                        vignette=0.30, loca=0.025),
    "apo-summicron-90": dict(name="APO-Summicron-M 90 f/2", focal_mm=90, max_aperture=2.0,
                             close_focus_m=1.0, blades=11, roundness=0.95, bubble=0.03, glow=0.0,
                             vignette=0.25, loca=0.004),
}
LENS_CHARACTER_KEYS = ("blades", "roundness", "bubble", "glow", "vignette", "loca")

# Looks couleur : (contraste, saturation, virage chaud des hautes lumières/froid des ombres,
# noirs relevés, mélange N&B ou None).
LOOKS: dict[str, dict] = {
    "standard":      dict(contrast=0.0,  saturation=0.0,  split=0.0,  fade=0.0,  mono=None),
    "vivid":         dict(contrast=0.5,  saturation=0.30, split=0.0,  fade=0.0,  mono=None),
    "natural":       dict(contrast=-0.3, saturation=-0.1, split=0.0,  fade=0.01, mono=None),
    "chrome":        dict(contrast=0.3,  saturation=-0.25, split=0.6, fade=0.03, mono=None),
    "monochrome":    dict(contrast=0.3,  saturation=0.0,  split=0.0,  fade=0.0,
                          mono=(0.30, 0.59, 0.11)),
    "monochrome-hc": dict(contrast=0.9,  saturation=0.0,  split=0.0,  fade=0.0,
                          mono=(0.50, 0.40, 0.10)),
}


@dataclass
class Settings:
    """Tous les réglages ; ce qui est enregistré dans un profil JSON."""

    # Objectif et prise de vue
    lens: str = "summilux-50"
    aperture: float | None = None          # f-number ; None = pleine ouverture
    focus_distance: float | None = None    # mètres ; None = autofocus sur af_point
    af_point: tuple[float, float] = (0.5, 0.5)  # (x, y) normalisés dans le cadre final
    af_size: float = 0.03                  # taille de la zone AF spot (fraction de la diagonale)
    match_fov: bool = True                 # recadre pour l'angle de champ de l'objectif
    strict_close_focus: bool = False       # True : impose la distance mini de l'objectif
    # Caractère de l'objectif (None = valeur du préréglage)
    blades: int | None = None
    roundness: float | None = None
    bubble: float | None = None
    glow: float | None = None
    vignette: float | None = None
    loca: float | None = None
    blade_rotation: float = 0.0            # degrés
    # Rendu du bokeh
    bokeh_strength: float = 1.0            # multiplie le cercle de confusion physique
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
    grain: float = 0.0                     # 0 = aucun, 1 = léger, 3 = fort
    grain_size: float = 1.0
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
# 1-2. Chargement et profondeur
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


def aperture_kernel(radius: float, blades: int, roundness: float, rotation: float,
                    bubble: float) -> np.ndarray:
    """Forme du diaphragme (bokeh) : polygone à lamelles arrondi, bord plus lumineux."""
    key = (round(radius * 4) / 4, blades, round(roundness, 3), round(rotation, 2),
           round(bubble, 3))
    if key in _KERNEL_CACHE:
        return _KERNEL_CACHE[key]
    radius = key[0]
    if radius < 0.5:
        k = np.ones((1, 1), np.float32)
        _KERNEL_CACHE[key] = k
        return k
    ss = 4 if radius < 40 else 2  # suréchantillonnage pour l'anticrénelage
    half = int(math.ceil(radius)) + 1
    n = 2 * half + 1
    c = (np.arange(n * ss, dtype=np.float32) + 0.5) / ss - half - 0.5
    x, y = np.meshgrid(c, c)
    rho = np.hypot(x, y)
    if blades >= 3:
        seg = 2 * math.pi / blades
        a = np.mod(np.arctan2(y, x) - math.radians(rotation), seg) - seg / 2
        poly = math.cos(seg / 2) / np.cos(a)
        limit = radius * (roundness + (1 - roundness) * poly)
    else:
        limit = np.full_like(rho, radius)
    inside = rho <= limit
    weight = np.where(inside, 1.0 + bubble * (rho / limit) ** 6, 0.0).astype(np.float32)
    k = weight.reshape(n, ss, n, ss).mean(axis=(1, 3))
    k /= k.sum()
    _KERNEL_CACHE[key] = k
    return k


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
                   device: torch.device) -> np.ndarray:
    """Profondeur de champ par couches, composées du plus loin au plus proche.

    coc : rayon signé du cercle de confusion en pixels (+ derrière le plan net, - devant).
    Chaque couche est floutée par la forme du diaphragme puis superposée (opérateur « over »),
    ce qui laisse le flou d'avant-plan déborder sur le sujet net, mais pas l'arrière-plan.
    """
    H, W = coc.shape
    levels = blur_levels(float(np.abs(coc).max()))
    levels = levels[(levels >= coc.min() - 1.0) & (levels <= coc.max() + 1.0)]
    if len(levels) < 2:
        return lin
    idx = np.clip(np.searchsorted(levels, coc, side="right") - 1, 0, len(levels) - 2)
    t = ((coc - levels[idx]) / (levels[idx + 1] - levels[idx])).clip(0, 1).astype(np.float32)

    img = torch.from_numpy(lin).to(device).permute(2, 0, 1)
    out = torch.zeros_like(img)
    total = torch.zeros((1, H, W), device=device)
    ca = s.loca
    for k in range(len(levels) - 1, -1, -1):  # du plus loin (+) au plus proche (-)
        mask = np.where(idx == k, 1.0 - t, 0.0) + np.where(idx == k - 1, t, 0.0)
        ys, xs = np.nonzero(mask > 1e-4)
        if len(ys) == 0:
            continue
        r = float(levels[k])
        scales = [1 - ca, 1 + ca, 1 - ca, 1.0] if r > 0 else [1 + ca, 1 - ca, 1 + ca, 1.0]
        kernels = [aperture_kernel(abs(r) * sc, s.blades, s.roundness, s.blade_rotation,
                                   s.bubble) for sc in scales]
        pad = max(kk.shape[0] for kk in kernels) // 2 + 1
        y0, y1 = max(ys.min() - pad, 0), min(ys.max() + pad + 1, H)
        x0, x1 = max(xs.min() - pad, 0), min(xs.max() + pad + 1, W)
        m = torch.from_numpy(mask[y0:y1, x0:x1].astype(np.float32)).to(device)[None]
        stack = torch.cat([img[:, y0:y1, x0:x1] * m, m], dim=0)
        if abs(r) >= 0.5:
            stack = fft_convolve(stack, kernels).clamp_min(0)
        color, alpha = stack[:3], stack[3:].clamp(0, 1)
        out[:, y0:y1, x0:x1] = color + out[:, y0:y1, x0:x1] * (1 - alpha)
        total[:, y0:y1, x0:x1] = alpha + total[:, y0:y1, x0:x1] * (1 - alpha)
    result = out / total.clamp_min(1e-4)
    result = torch.where(total > 1e-4, result, img)
    return result.permute(1, 2, 0).cpu().numpy()


def dof_summary(f: float, N: float, S: float) -> str:
    """Profondeur de champ (cercle de confusion 0,03 mm) comme sur l'échelle de l'objectif."""
    c = 0.03
    Hm = f * f / (N * c) + f
    near = S * (Hm - f) / (Hm + S - 2 * f)
    far = S * (Hm - f) / (Hm - S) if S < Hm else math.inf
    far_s = "∞" if math.isinf(far) else f"{far / 1000:.2f} m"
    return f"zone nette {near / 1000:.2f} m → {far_s} (hyperfocale {Hm / 1000:.1f} m)"


# ---------------------------------------------------------------------------------------------
# Rendu couleur
# ---------------------------------------------------------------------------------------------
def apply_look(rgb: np.ndarray, s: Settings) -> np.ndarray:
    look = LOOKS[s.look]
    contrast = look["contrast"] + 0.25 * s.contrast
    saturation = look["saturation"] + 0.15 * s.saturation

    if look["mono"] is not None:
        y = rgb @ np.array(look["mono"], np.float32)
        rgb = np.repeat(y[..., None], 3, axis=2)
    else:
        y = luminance(rgb)[..., None]
        rgb = y + (rgb - y) * (1.0 + saturation)
        if look["split"]:
            yy = luminance(np.clip(rgb, 0, 1))[..., None]
            warm = np.array([1.0, 0.45, -0.6], np.float32) * 0.025 * look["split"]
            cool = np.array([-0.5, 0.0, 0.6], np.float32) * 0.02 * look["split"]
            rgb = rgb + warm * smoothstep(0.5, 1.0, yy) + cool * (1 - smoothstep(0.0, 0.5, yy))

    rgb = np.clip(rgb, 0, 1)
    if contrast >= 0:  # courbe en S
        rgb = rgb + (rgb * rgb * (3 - 2 * rgb) - rgb) * min(contrast, 1.5)
    else:
        rgb = 0.5 + (rgb - 0.5) * (1 + 0.35 * contrast)
    if look["fade"]:
        rgb = look["fade"] + rgb * (1 - look["fade"])
    return np.clip(rgb, 0, 1).astype(np.float32)


def add_grain(rgb: np.ndarray, s: Settings, device: torch.device) -> np.ndarray:
    if s.grain <= 0:
        return rgb
    rng = np.random.default_rng(s.seed)
    H, W = rgb.shape[:2]
    scale = math.hypot(H, W) / 3000.0
    noise = rng.standard_normal((H, W)).astype(np.float32)
    sigma = 0.55 * s.grain_size * max(scale, 0.5)
    noise = gaussian_blur(noise, sigma, device)
    noise /= noise.std() + 1e-6
    y = luminance(rgb)
    amp = 0.025 * s.grain * (0.35 + 2.6 * y * (1 - y))  # surtout dans les tons moyens
    return np.clip(rgb + (noise * amp)[..., None], 0, 1)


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
    if merged["lens"] not in LENSES:
        sys.exit(f"Objectif inconnu {merged['lens']!r} ; choix : {', '.join(LENSES)}")
    if merged["look"] not in LOOKS:
        sys.exit(f"Look inconnu {merged['look']!r} ; choix : {', '.join(LOOKS)}")
    merged["af_point"] = tuple(merged["af_point"])
    return Settings(**merged)


def run(args: argparse.Namespace) -> None:
    s = resolve_settings(args)
    if args.save_profile:
        Path(args.save_profile).write_text(json.dumps(asdict(s), indent=2, ensure_ascii=False))
        print(f"[profil] enregistré dans {args.save_profile}")

    lens = LENSES[s.lens]
    for key in LENS_CHARACTER_KEYS:  # caractère du préréglage sauf réglage explicite
        if getattr(s, key) is None:
            setattr(s, key, lens[key])
    s.blades = int(s.blades)
    N = s.aperture if s.aperture is not None else lens["max_aperture"]
    if N < lens["max_aperture"]:
        print(f"[objectif] f/{N} impossible, ouverture max f/{lens['max_aperture']}")
        N = lens["max_aperture"]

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

    # 3a. Cadrage : la focale de la photo en équivalent 24x36 vs celle de l'objectif simulé
    f35_photo = f_px * DIAG_35MM / math.hypot(W, H)
    f_lens = float(lens["focal_mm"])
    if s.match_fov and f_lens > f35_photo * 1.02:
        ratio = f35_photo / f_lens
        cw, ch = round(W * ratio), round(H * ratio)
        x0, y0 = (W - cw) // 2, (H - ch) // 2
        image = image[y0:y0 + ch, x0:x0 + cw]
        depth = depth[y0:y0 + ch, x0:x0 + cw]
        H, W = ch, cw
        print(f"[cadrage] photo ≈ {f35_photo:.0f} mm éq. → recadrage {W}x{H} pour {f_lens:.0f} mm")
    elif f_lens < f35_photo * 0.98:
        print(f"[cadrage] la photo (≈ {f35_photo:.0f} mm éq.) est plus serrée que "
              f"{f_lens:.0f} mm : pas de recadrage possible, flou calculé pour {f_lens:.0f} mm")
    px_per_mm = math.hypot(W, H) / DIAG_35MM  # capteur 24x36 ramené au cadre final

    # 3b. Mise au point
    finite = np.isfinite(depth)
    if s.focus_distance is not None:
        S = float(s.focus_distance)
        print(f"[MAP] manuelle à {S:.2f} m")
    else:
        ax, ay = s.af_point
        r = max(2, int(s.af_size * math.hypot(W, H) / 2))
        cx, cy = int(ax * (W - 1)), int(ay * (H - 1))
        win = depth[max(cy - r, 0):cy + r + 1, max(cx - r, 0):cx + r + 1]
        win = win[np.isfinite(win)]
        S = float(np.median(win)) if win.size else float(np.median(depth[finite]))
        print(f"[MAP] AF spot ({ax:.2f}, {ay:.2f}) → {S:.2f} m")
    if S < lens["close_focus_m"]:
        if s.strict_close_focus:
            print(f"[MAP] {S:.2f} m < distance mini {lens['close_focus_m']} m : MAP à la "
                  "distance mini")
            S = lens["close_focus_m"]
        else:
            print(f"[MAP] {S:.2f} m est sous la distance mini de l'objectif "
                  f"({lens['close_focus_m']} m) ; conservée (--strict-close-focus pour l'imposer)")
    print(f"[objectif] {lens['name']} à f/{N:g}, MAP {S:.2f} m, "
          f"{dof_summary(f_lens, N, S * 1000)}")

    # 3c. Cercle de confusion (rayon signé en pixels)
    f, Smm = f_lens, S * 1000.0
    d = np.maximum(np.where(finite, depth * 1000.0, np.inf), f * 1.01)
    coc_mm = (f * f) / (N * (Smm - f)) * (1.0 - Smm / d)
    coc = (0.5 * coc_mm * px_per_mm * s.bokeh_strength).astype(np.float32)
    limit = s.max_blur * math.hypot(W, H)
    coc = np.clip(coc, -limit, limit)
    print(f"[bokeh] rayon max {np.abs(coc).max():.1f} px (arrière-plan {coc.max():.1f}, "
          f"avant-plan {-coc.min():.1f})")

    # 3d. Pipeline linéaire : netteté, exposition, balance, hautes lumières, bokeh, glow, vignetage
    t0 = time.time()
    rgb = image.astype(np.float32) / 255.0
    sharp = 0.35 + 0.25 * s.sharpening
    if sharp > 0:
        rgb = np.clip(rgb + sharp * (rgb - gaussian_blur(rgb, 1.0, device)), 0, 1)
    lin = srgb_to_linear(rgb) * (2.0 ** s.exposure)
    lin *= np.array([1 + 0.04 * s.warmth, 1.0, 1 - 0.04 * s.warmth], np.float32)
    boost = 1.0 + s.highlight_boost * smoothstep(s.highlight_threshold, 1.0, luminance(lin))
    lin = render_defocus(lin * boost[..., None], coc, s, device)

    wide_open = lens["max_aperture"] / N  # 1 à pleine ouverture, diminue en fermant
    if s.glow > 0:
        hl = np.maximum(lin - 0.5, 0)
        sigma = 0.006 * math.hypot(W, H)
        lin = lin + s.glow * wide_open ** 2 * gaussian_blur(hl, sigma, device)
    if s.vignette > 0:
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        rn = np.hypot((xx - W / 2) / (W / 2), (yy - H / 2) / (H / 2)) / math.sqrt(2)
        amount = s.vignette * min(1.0, max(0.15, 1 - math.log2(1 / wide_open) / 2.5))
        lin = lin * (1 - amount * rn ** 2.5)[..., None]
    rgb = linear_to_srgb(lin)
    print(f"[rendu] {time.time() - t0:.1f} s")

    # Look, grain
    rgb = add_grain(apply_look(rgb, s), s, device)

    # 4. Sauvegarde, avec l'EXIF d'origine (orientation remise à 1 : l'image est déjà droite)
    result = Image.fromarray((rgb * 255 + 0.5).astype(np.uint8))
    with Image.open(src) as original:
        exif = original.getexif()
    exif[0x0112] = 1
    out_path.parent.mkdir(parents=True, exist_ok=True)
    save_kwargs = {"exif": exif.tobytes()}
    if out_path.suffix.lower() in (".jpg", ".jpeg"):
        save_kwargs.update(quality=95, subsampling=0)
    result.save(out_path, **save_kwargs)
    print(f"[sortie] {out_path}")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Simule un objectif Leica sur une photo grâce à la profondeur Depth Pro 2.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("input", help="photo d'entrée (JPEG, PNG, HEIC...)")
    p.add_argument("-o", "--output", help="fichier de sortie (défaut : <photo>-leica.jpg)")

    g = p.add_argument_group("objectif et prise de vue")
    g.add_argument("--lens", choices=list(LENSES), default=None,
                   help="objectif simulé (défaut summilux-50)")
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
    g.add_argument("--roundness", type=float, help="arrondi des lamelles, 0 polygone à 1 rond")
    g.add_argument("--bubble", type=float, help="liseré lumineux du bokeh (bulle de savon)")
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
    g.add_argument("--grain", type=float, help="grain argentique (0 = aucun)")
    g.add_argument("--grain-size", type=float, help="taille du grain")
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
    return p.parse_args(argv)


if __name__ == "__main__":
    run(parse_args())
