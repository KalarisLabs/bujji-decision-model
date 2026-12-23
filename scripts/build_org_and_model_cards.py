#!/usr/bin/env python3
"""
scripts/build_org_and_model_cards.py

Builds cohesive 16:9 hero graphics and the Kalaris Labs HF Organization banner
under `assets/org/` using the official Kalaris Labs wordmarks from
`assets/brand/` and Kalaris Labs' authentic source graphics.

Outputs:
  - assets/org/kalaris_org_banner.png (1600x460)
  - assets/org/bujji_hero.jpg         (1600x900)
  - assets/org/tulsi_hero.jpg         (1600x900)
  - assets/org/valmiki_hero.jpg       (1600x900)
  - assets/org/radha_hero.jpg         (1600x900)
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = REPO_ROOT / "assets" / "org"
BRAND_DIR = REPO_ROOT / "assets" / "brand"

# Sources
BUJJI_SRC = REPO_ROOT / "assets" / "bujji_hero.jpg"
TULSI_SRC = Path(r"C:\Users\KalarisLabs\Downloads\Tulsi Particle Leaf Banner.png")
STEALTH_SRC = Path(r"C:\Users\KalarisLabs\Downloads\Kalaris Labs_ Stealth Tech Backdrop.png")
VALMIKI_PLATE = Path(
    r"C:\Users\KalarisLabs\.gemini\antigravity\brain\c3142438-6dda-4b10-9b0b-b18ba557625a\hero_quill_editorial_v2_1798013628166.jpg"
)
RADHA_PLATE = Path(
    r"C:\Users\KalarisLabs\.gemini\antigravity\brain\c3142438-6dda-4b10-9b0b-b18ba557625a\indic_asr_hero_backdrop_1798013611334.jpg"
)

WORDMARK_BLACK = BRAND_DIR / "kalaris-wordmark-black.png"
WORDMARK_WHITE = BRAND_DIR / "kalaris-wordmark-white.png"

FONTS_DIR = Path(r"C:\Windows\Fonts")
FONT_GEORGIA = str(FONTS_DIR / "georgia.ttf")
FONT_SEGOE_BOLD = str(FONTS_DIR / "segoeuib.ttf")
FONT_SEGOE_REG = str(FONTS_DIR / "segoeui.ttf")
FONT_SEGOE_LIGHT = str(FONTS_DIR / "segoeuil.ttf")


def _load_clean_wordmark(path: Path, target_color: tuple[int, int, int]) -> Image.Image:
    """Load transparent wordmark PNG, crop tightly, and normalize RGB to eliminate edge speckles."""
    im = Image.open(path).convert("RGBA")
    arr = np.asarray(im, dtype=np.uint8).copy()
    alpha = arr[..., 3]
    # Remove very faint JPEG/export noise speckles while keeping smooth antialiasing
    alpha = np.where(alpha < 18, 0, alpha).astype(np.uint8)
    arr[..., 0] = target_color[0]
    arr[..., 1] = target_color[1]
    arr[..., 2] = target_color[2]
    arr[..., 3] = alpha
    clean = Image.fromarray(arr, mode="RGBA")
    bbox = clean.getbbox()
    return clean.crop(bbox) if bbox else clean


def _paste_wordmark(canvas: Image.Image, wm: Image.Image, x: int, y: int, width: int) -> tuple[int, int]:
    ratio = width / wm.width
    new_h = max(1, int(round(wm.height * ratio)))
    resized = wm.resize((width, new_h), Image.Resampling.LANCZOS)
    canvas.paste(resized, (x, y), resized)
    return width, new_h


def _fit_16x9(img: Image.Image, size: tuple[int, int] = (1600, 900)) -> Image.Image:
    return ImageOps.fit(img.convert("RGB"), size, method=Image.Resampling.LANCZOS, centering=(0.5, 0.5))


def _draw_tracked_text(
    draw: ImageDraw.ImageDraw,
    xy: tuple[float, float],
    text: str,
    font: ImageFont.FreeTypeFont,
    fill: tuple[int, int, int] | tuple[int, int, int, int],
    tracking: float = 0.0,
    anchor: str = "la",
) -> None:
    if tracking == 0.0:
        draw.text(xy, text, font=font, fill=fill, anchor=anchor)
        return
    widths = [draw.textlength(ch, font=font) for ch in text]
    total_w = sum(widths) + tracking * max(0, len(text) - 1)
    x, y = xy
    if anchor.startswith("m"):
        x -= total_w / 2.0
    elif anchor.startswith("r"):
        x -= total_w
    cur_x = x
    v_anchor = "l" + anchor[1]
    for ch, w in zip(text, widths):
        draw.text((cur_x, y), ch, font=font, fill=fill, anchor=v_anchor)
        cur_x += w + tracking


def build_org_banner() -> Path:
    W, H = 1600, 460
    src = Image.open(STEALTH_SRC).convert("RGB")
    sw, sh = src.size

    # Start with seamless dark charcoal-obsidian matching the stealth backdrop
    bg_arr = np.asarray(src)
    # Extract clean left-top starburst crop and right-bottom starburst crop (avoid top-right logo!)
    canvas = Image.new("RGB", (W, H), (0, 0, 0))

    tl_crop = src.crop((0, 0, int(sw * 0.24), int(sh * 0.42)))
    tl_scaled = tl_crop.resize((360, 360), Image.Resampling.LANCZOS)
    canvas.paste(tl_scaled, (0, 0))

    br_crop = src.crop((int(sw * 0.78), int(sh * 0.52), sw, sh))
    br_scaled = br_crop.resize((340, 360), Image.Resampling.LANCZOS)
    canvas.paste(br_scaled, (W - 340, H - 360))

    # Very subtle radial emerald-slate vignette glow behind the center wordmark
    yy, xx = np.mgrid[0:H, 0:W]
    dx = (xx - W * 0.5) / (W * 0.46)
    dy = (yy - H * 0.48) / (H * 0.85)
    glow = np.clip(1.0 - (dx * dx + dy * dy), 0.0, 1.0) ** 2.0
    c_arr = np.asarray(canvas, dtype=np.float32)
    c_arr[..., 0] = np.clip(c_arr[..., 0] + glow * 8.0, 0, 255)
    c_arr[..., 1] = np.clip(c_arr[..., 1] + glow * 26.0, 0, 255)
    c_arr[..., 2] = np.clip(c_arr[..., 2] + glow * 19.0, 0, 255)
    canvas = Image.fromarray(c_arr.astype(np.uint8), mode="RGB")

    # Crisp centered official white Kalaris Labs wordmark
    wm_white = _load_clean_wordmark(WORDMARK_WHITE, (255, 255, 255))
    wm_w = 560
    wm_x = (W - wm_w) // 2
    wm_y = 104
    _, wm_h = _paste_wordmark(canvas, wm_white, wm_x, wm_y, wm_w)

    draw = ImageDraw.Draw(canvas)
    # Minimal Kalaris emerald accent hairline rule
    rule_y = wm_y + wm_h + 38
    draw.rectangle((W // 2 - 48, rule_y, W // 2 + 48, rule_y + 3), fill=(14, 159, 110))

    sub_font = ImageFont.truetype(FONT_SEGOE_REG, 29)
    tag_font = ImageFont.truetype(FONT_SEGOE_BOLD, 16)
    _draw_tracked_text(
        draw,
        (W / 2, rule_y + 42),
        "Open-weight models & infrastructure for the agentic era",
        sub_font,
        (220, 224, 222),
        tracking=0.4,
        anchor="mm",
    )
    _draw_tracked_text(
        draw,
        (W / 2, rule_y + 84),
        "DECISION  ·  MEDICAL  ·  WRITING  ·  SPEECH",
        tag_font,
        (52, 211, 153),
        tracking=4.0,
        anchor="mm",
    )

    out = OUT_DIR / "kalaris_org_banner.png"
    canvas.save(out, format="PNG", optimize=True)
    return out


def build_bujji_hero() -> Path:
    im = _fit_16x9(Image.open(BUJJI_SRC), (1600, 900))
    out = OUT_DIR / "bujji_hero.jpg"
    im.save(out, format="JPEG", quality=93, optimize=True)
    return out


def build_tulsi_hero() -> Path:
    src = Image.open(TULSI_SRC).convert("RGB")
    target_w, target_h = 1600, 900
    scaled_h = int(round(src.height * (target_w / src.width)))
    resized = src.resize((target_w, scaled_h), Image.Resampling.LANCZOS)
    arr = np.asarray(resized)
    pad_total = max(0, target_h - scaled_h)
    pad_top = pad_total // 2
    pad_bot = pad_total - pad_top
    # Extend top & bottom edge rows cleanly to preserve the exact cobalt gradient and avoid clipping "T"
    padded = np.pad(arr, ((pad_top, pad_bot), (0, 0), (0, 0)), mode="edge")
    im = Image.fromarray(padded[:target_h, :target_w], mode="RGB")
    out = OUT_DIR / "tulsi_hero.jpg"
    im.save(out, format="JPEG", quality=93, optimize=True)
    return out


def build_valmiki_hero() -> Path:
    canvas = _fit_16x9(Image.open(VALMIKI_PLATE), (1600, 900))
    wm_black = _load_clean_wordmark(WORDMARK_BLACK, (17, 17, 16))
    # Match Bujji hero placement: top-left wordmark, clean stacked label & bold title
    _paste_wordmark(canvas, wm_black, 84, 76, 390)

    draw = ImageDraw.Draw(canvas)
    label_font = ImageFont.truetype(FONT_SEGOE_BOLD, 42)
    title_font = ImageFont.truetype(FONT_SEGOE_BOLD, 128)
    meta_font = ImageFont.truetype(FONT_SEGOE_REG, 24)

    draw.text((84, 385), "Writing Model", font=label_font, fill=(24, 24, 22), anchor="la")
    draw.text((78, 438), "Valmiki", font=title_font, fill=(17, 17, 16), anchor="la")
    # Crisp subtle accent bar + model size subtitle
    draw.rectangle((86, 594, 146, 598), fill=(217, 119, 6))
    draw.text((86, 616), "9B  ·  Pre-2022 Human Prose  ·  Apache 2.0", font=meta_font, fill=(84, 84, 76), anchor="la")

    out = OUT_DIR / "valmiki_hero.jpg"
    canvas.save(out, format="JPEG", quality=93, optimize=True)
    return out


def build_radha_hero() -> Path:
    canvas = _fit_16x9(Image.open(RADHA_PLATE), (1600, 900))
    wm_white = _load_clean_wordmark(WORDMARK_WHITE, (255, 255, 255))

    draw = ImageDraw.Draw(canvas)
    # Match Tulsi hero placement: tall elegant white serif title upper-left, subtitle beneath, white wordmark bottom-left
    title_font = ImageFont.truetype(FONT_GEORGIA, 192)
    sub_font = ImageFont.truetype(FONT_SEGOE_REG, 32)
    meta_font = ImageFont.truetype(FONT_SEGOE_BOLD, 20)

    draw.text((72, 132), "Radha", font=title_font, fill=(255, 255, 255), anchor="la")
    draw.text((84, 358), "Speech-to-Text Model", font=sub_font, fill=(224, 242, 254), anchor="la")
    _draw_tracked_text(
        draw,
        (84, 412),
        "INDIC  ·  HINGLISH  ·  GLOBAL",
        meta_font,
        (167, 243, 208),
        tracking=3.0,
        anchor="la",
    )

    _paste_wordmark(canvas, wm_white, 74, 676, 360)

    out = OUT_DIR / "radha_hero.jpg"
    canvas.save(out, format="JPEG", quality=93, optimize=True)
    return out


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    built = [
        build_org_banner(),
        build_bujji_hero(),
        build_tulsi_hero(),
        build_valmiki_hero(),
        build_radha_hero(),
    ]
    for p in built:
        with Image.open(p) as im:
            print(f"BUILT {p.relative_to(REPO_ROOT).as_posix()} | {im.size[0]}x{im.size[1]} | {p.stat().st_size:,} bytes")


if __name__ == "__main__":
    main()
