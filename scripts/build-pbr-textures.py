#!/usr/bin/env python3
"""Download CC0 PBR texture sets from Poly Haven and build compact runtime assets:
  - 512x512 ASTC 4x4 full mip chain (.pbmip, 10 mip levels 512..1)
  - 512x512 JPEG q84 fallback (.jpg) for GPUs without ASTC support
  - Tiny astcenc-encoded magenta/black checker (.pbmip) for missing-texture fallback

All source textures are CC0 1.0 Public Domain from https://polyhaven.com/textures
and attributed in ASSETS.md.
"""

import json
import os
import struct
import subprocess
import tempfile
import urllib.request
from pathlib import Path
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "app" / "src" / "main" / "assets" / "pbr"
SIZE = 512
BLOCK_W = 4
BLOCK_H = 4

# Poly Haven CC0 1.0 texture slugs -> local material folder
MATERIALS = {
    "ground": "asphalt_02",
    "concrete": "cracked_concrete_wall",
    "brick": "dark_brick_wall",
    "metal": "metal_plate",
}

MAPS = {
    "albedo": ("Diffuse", True),   # (Poly Haven key, is_srgb)
    "normal": ("nor_gl", False),
    "roughness": ("Rough", False),
    "ao": ("AO", False),
}


def download(url: str, dest: Path) -> None:
    req = urllib.request.Request(url, headers={"User-Agent": "doom-rust-pbr-builder/1.0"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        dest.write_bytes(resp.read())


def normalize_normal_image(img: Image.Image) -> Image.Image:
    """Renormalize tangent-space normal vectors after resizing."""
    rgb = img.convert("RGB")
    px = rgb.load()
    w, h = rgb.size
    for y in range(h):
        for x in range(w):
            r, g, b = px[x, y]
            nx = (r / 255.0) * 2.0 - 1.0
            ny = (g / 255.0) * 2.0 - 1.0
            nz = (b / 255.0) * 2.0 - 1.0
            length = (nx * nx + ny * ny + nz * nz) ** 0.5
            if length < 1e-5:
                nx, ny, nz = 0.0, 0.0, 1.0
            else:
                nx, ny, nz = nx / length, ny / length, nz / length
            px[x, y] = (
                max(0, min(255, int(round((nx * 0.5 + 0.5) * 255.0)))),
                max(0, min(255, int(round((ny * 0.5 + 0.5) * 255.0)))),
                max(0, min(255, int(round((nz * 0.5 + 0.5) * 255.0)))),
            )
    return rgb


def build_pbmip(src_img: Image.Image, out_path: Path, is_srgb: bool, is_normal: bool, tmp_dir: Path) -> None:
    """Encode full mip chain (SIZE..1) using astcenc into a compact DPBR container."""
    mips = []
    w, h = SIZE, SIZE
    cur = src_img.convert("RGBA").resize((w, h), Image.Resampling.LANCZOS)
    if is_normal:
        cur = normalize_normal_image(cur).convert("RGBA")

    while True:
        png_path = tmp_dir / f"mip_{w}x{h}.png"
        astc_path = tmp_dir / f"mip_{w}x{h}.astc"
        cur.save(png_path, "PNG")

        mode_flag = "-cs" if is_srgb else "-cl"
        cmd = [
            "astcenc",
            mode_flag,
            str(png_path),
            str(astc_path),
            f"{BLOCK_W}x{BLOCK_H}",
            "-medium",
            "-silent",
        ]
        subprocess.run(cmd, check=True)
        raw = astc_path.read_bytes()
        assert raw[:4] == b"\x13\xab\xa1\x5c", f"Unexpected ASTC magic in {astc_path}"
        assert raw[4] == BLOCK_W and raw[5] == BLOCK_H and raw[6] == 1, (
            f"Unexpected ASTC block dims {raw[4]}x{raw[5]}x{raw[6]} in {astc_path}"
        )
        payload = raw[16:]  # strip 16-byte .astc file header
        bx = (w + BLOCK_W - 1) // BLOCK_W
        by = (h + BLOCK_H - 1) // BLOCK_H
        expected_len = bx * by * 16
        assert len(payload) == expected_len, (
            f"Unexpected ASTC payload len for {w}x{h}: got {len(payload)}, expected {expected_len}"
        )
        mips.append(payload)

        if w == 1 and h == 1:
            break
        w = max(1, w // 2)
        h = max(1, h // 2)
        cur = cur.resize((w, h), Image.Resampling.BOX)
        if is_normal:
            cur = normalize_normal_image(cur).convert("RGBA")

    # Header: magic(4) version(1) is_srgb(1) bw(1) bh(1) w(2) h(2) mip_count(1) reserved(3)
    header = struct.pack(
        "<4sBBBBHHB3x",
        b"DPBR",
        1,
        1 if is_srgb else 0,
        BLOCK_W,
        BLOCK_H,
        SIZE,
        SIZE,
        len(mips),
    )
    assert len(header) == 16
    with out_path.open("wb") as f:
        f.write(header)
        for m in mips:
            f.write(struct.pack("<I", len(m)))
            f.write(m)


def make_magenta_checker(size: int) -> Image.Image:
    img = Image.new("RGBA", (size, size), (0, 0, 0, 255))
    cell = max(1, size // 8)
    px = img.load()
    for y in range(size):
        for x in range(size):
            if ((x // cell) + (y // cell)) % 2 == 0:
                px[x, y] = (255, 0, 255, 255)
    return img


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)

        # 1. Build missing-texture magenta checker fallback (.pbmip, both sRGB & linear)
        checker = make_magenta_checker(SIZE)
        build_pbmip(checker, OUT_DIR / "missing_srgb.pbmip", True, False, tmp_dir)
        build_pbmip(checker, OUT_DIR / "missing_linear.pbmip", False, False, tmp_dir)
        print("Built missing_srgb.pbmip and missing_linear.pbmip")

        # 2. Fetch and encode each CC0 material from Poly Haven
        for mat_name, slug in MATERIALS.items():
            print(f"\n=== Fetching {mat_name} ({slug}) ===")
            api_url = f"https://api.polyhaven.com/files/{slug}"
            req = urllib.request.Request(api_url, headers={"User-Agent": "doom-rust-pbr-builder/1.0"})
            with urllib.request.urlopen(req, timeout=20) as resp:
                files = json.loads(resp.read())

            mat_dir = OUT_DIR / mat_name
            mat_dir.mkdir(parents=True, exist_ok=True)

            for map_name, (ph_key, is_srgb) in MAPS.items():
                entry = files[ph_key]["1k"]
                fmt = "jpg" if "jpg" in entry else "png"
                url = entry[fmt]["url"]
                src_path = tmp_dir / f"{slug}_{ph_key}.{fmt}"
                print(f"  Downloading {map_name} ({ph_key}, {fmt})...")
                download(url, src_path)

                img = Image.open(src_path)
                is_normal = (map_name == "normal")
                base = img.convert("RGB").resize((SIZE, SIZE), Image.Resampling.LANCZOS)
                if is_normal:
                    base = normalize_normal_image(base)

                # Save compact JPEG fallback (used only when GPU lacks ASTC)
                jpg_path = mat_dir / f"{map_name}.jpg"
                base.save(jpg_path, "JPEG", quality=84, optimize=True)

                # Save ASTC 4x4 full mip chain
                pbmip_path = mat_dir / f"{map_name}.pbmip"
                build_pbmip(img, pbmip_path, is_srgb, is_normal, tmp_dir)
                print(
                    f"    -> {pbmip_path.name}: {pbmip_path.stat().st_size // 1024} KB | "
                    f"{jpg_path.name}: {jpg_path.stat().st_size // 1024} KB"
                )

    total_pbmip = sum(p.stat().st_size for p in OUT_DIR.rglob("*.pbmip"))
    total_jpg = sum(p.stat().st_size for p in OUT_DIR.rglob("*.jpg"))
    print(f"\nTOTAL .pbmip: {total_pbmip / (1024*1024):.2f} MiB | TOTAL .jpg: {total_jpg / (1024*1024):.2f} MiB")


if __name__ == "__main__":
    main()
