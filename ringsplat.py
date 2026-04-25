#!/usr/bin/env python3
"""ringsplat — equirectangular 360 panorama → 3D Gaussian Splat.

Wraps Apple ml-sharp into a horizontal-ring 360 pipeline that runs end-to-end
on Apple Silicon (MPS). Each face is inferred in a fresh subprocess so GPU
memory is returned to the OS between faces — sidestepping the MPS shared-memory
exhaustion that breaks naive multi-face setups.

Pipeline:
  1. equirect → N perspective face crops (horizontal ring)
  2. each face → SHARP via separate subprocess
  3. face .ply → rotate splats into world frame (yaw on Y axis)
  4. (optional) Voronoi yaw clip to drop overlap
  5. concat → single merged .ply
"""

from __future__ import annotations

import argparse
import math
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import py360convert
from PIL import Image
from plyfile import PlyData, PlyElement


VERTEX_DTYPE = np.dtype([
    ("x", "f4"), ("y", "f4"), ("z", "f4"),
    ("f_dc_0", "f4"), ("f_dc_1", "f4"), ("f_dc_2", "f4"),
    ("opacity", "f4"),
    ("scale_0", "f4"), ("scale_1", "f4"), ("scale_2", "f4"),
    ("rot_0", "f4"), ("rot_1", "f4"), ("rot_2", "f4"), ("rot_3", "f4"),
])


def yaw_rotation(yaw_deg: float) -> np.ndarray:
    """Rotation matrix around world Y (up). Right-handed."""
    a = math.radians(yaw_deg)
    c, s = math.cos(a), math.sin(a)
    return np.array([
        [c, 0.0, s],
        [0.0, 1.0, 0.0],
        [-s, 0.0, c],
    ], dtype=np.float32)


def yaw_quaternion(yaw_deg: float) -> np.ndarray:
    """Quaternion (w, x, y, z) for yaw rotation around Y axis."""
    a = math.radians(yaw_deg) * 0.5
    return np.array([math.cos(a), 0.0, math.sin(a), 0.0], dtype=np.float32)


def quat_mul(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    """Hamilton product. q1, q2 shape (...,4) in (w,x,y,z)."""
    w1, x1, y1, z1 = q1[..., 0], q1[..., 1], q1[..., 2], q1[..., 3]
    w2, x2, y2, z2 = q2[..., 0], q2[..., 1], q2[..., 2], q2[..., 3]
    return np.stack([
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ], axis=-1)


def crop_faces(panorama_path: Path, side_count: int, face_size: int,
               fov_deg: float, work_dir: Path) -> list[tuple[float, Path]]:
    """Render N horizontal perspective face crops from an equirect image.

    Returns list of (yaw_deg, face_png_path).
    """
    work_dir.mkdir(parents=True, exist_ok=True)
    img = np.array(Image.open(panorama_path).convert("RGB"))
    yaws = [(360.0 / side_count) * i for i in range(side_count)]
    out: list[tuple[float, Path]] = []
    for i, yaw in enumerate(yaws):
        face = py360convert.e2p(
            img, fov_deg=fov_deg, u_deg=yaw, v_deg=0.0,
            out_hw=(face_size, face_size),
        )
        face_path = work_dir / f"face_{i:02d}_yaw{int(yaw)}.png"
        Image.fromarray(face.astype(np.uint8)).save(face_path)
        out.append((yaw, face_path))
        print(f"  face {i+1}/{side_count}: yaw={yaw:.1f}°, fov={fov_deg:.1f}° -> {face_path.name}")
    return out


def run_sharp_subprocess(sharp_bin: Path, face_path: Path,
                         out_dir: Path, device: str, env_extra: dict) -> Path:
    """Run `sharp predict` for a single face in a fresh subprocess.

    The subprocess exits when done — releasing all MPS allocations to the OS.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    import os
    env = os.environ.copy()
    env.update(env_extra)
    cmd = [str(sharp_bin), "predict", "-i", str(face_path),
           "-o", str(out_dir), "--device", device]
    print(f"  $ {' '.join(cmd)}")
    subprocess.run(cmd, check=True, env=env)
    ply = out_dir / (face_path.stem + ".ply")
    if not ply.exists():
        raise FileNotFoundError(f"SHARP did not produce {ply}")
    return ply


def load_face_vertex(ply_path: Path) -> np.ndarray:
    """Read only the 'vertex' element from a SHARP ply."""
    data = PlyData.read(str(ply_path))
    v = data["vertex"].data
    n = v.shape[0]
    out = np.empty(n, dtype=VERTEX_DTYPE)
    for name in VERTEX_DTYPE.names:
        out[name] = v[name]
    return out


def transform_to_world(verts: np.ndarray, yaw_deg: float) -> np.ndarray:
    """Apply yaw rotation to positions and quaternion. DC SH unchanged."""
    R = yaw_rotation(yaw_deg)
    pos = np.stack([verts["x"], verts["y"], verts["z"]], axis=-1)
    pos_world = pos @ R.T
    q_yaw = yaw_quaternion(yaw_deg)  # rotate by yaw
    q_face = np.stack([verts["rot_0"], verts["rot_1"],
                       verts["rot_2"], verts["rot_3"]], axis=-1)
    q_world = quat_mul(q_yaw[None, :], q_face)
    out = verts.copy()
    out["x"], out["y"], out["z"] = pos_world[:, 0], pos_world[:, 1], pos_world[:, 2]
    out["rot_0"], out["rot_1"], out["rot_2"], out["rot_3"] = (
        q_world[:, 0], q_world[:, 1], q_world[:, 2], q_world[:, 3])
    return out


def scale_align_faces(face_verts: list[np.ndarray],
                      anchor_percentile: float = 50.0) -> list[np.ndarray]:
    """Rescale each face so all faces share the same anchor-percentile radius.

    SHARP estimates metric depth per image, but absolute scale drifts between
    views with different scene composition. Aligning a chosen percentile of
    |position| (default median) is a cheap proxy that evens out face-to-face
    distance mismatch (no DA360 needed). Higher percentiles (90, 99) align
    the *outer* envelope — visually rounder when seen from above.

    Positions scale linearly; Gaussian scales (log convention) get log(s) added.
    """
    anchors = []
    for v in face_verts:
        r = np.sqrt(v["x"].astype(np.float64) ** 2
                    + v["y"].astype(np.float64) ** 2
                    + v["z"].astype(np.float64) ** 2)
        anchors.append(float(np.percentile(r, anchor_percentile)))
    g_anchor = float(np.median(anchors))
    print(f"  scale-align p{anchor_percentile:g}: "
          f"per-face = {[f'{a:.2f}' for a in anchors]}  -> {g_anchor:.2f}")
    out = []
    for v, a in zip(face_verts, anchors):
        s = g_anchor / max(a, 1e-6)
        log_s = float(np.log(s))
        nv = v.copy()
        for k in ("x", "y", "z"):
            nv[k] = (v[k].astype(np.float64) * s).astype(np.float32)
        for k in ("scale_0", "scale_1", "scale_2"):
            nv[k] = (v[k].astype(np.float64) + log_s).astype(np.float32)
        out.append(nv)
    return out


def radial_cutoff(verts: np.ndarray, percentile: float) -> np.ndarray:
    """Drop splats whose |position| exceeds the given percentile."""
    r = np.sqrt(verts["x"].astype(np.float64) ** 2
                + verts["y"].astype(np.float64) ** 2
                + verts["z"].astype(np.float64) ** 2)
    thr = float(np.percentile(r, percentile))
    return verts[r <= thr]


def voronoi_yaw_clip(verts: np.ndarray, yaw_deg: float,
                     half_width_deg: float) -> np.ndarray:
    """Keep only splats whose direction-from-origin yaw lies in
    [yaw - half, yaw + half]. Drops overlapping splats from neighboring faces.
    """
    pos = np.stack([verts["x"], verts["y"], verts["z"]], axis=-1)
    splat_yaw = np.degrees(np.arctan2(pos[:, 0], pos[:, 2]))  # camera looks +z, x right
    delta = (splat_yaw - yaw_deg + 180.0) % 360.0 - 180.0
    keep = np.abs(delta) <= half_width_deg
    return verts[keep]


SH_C0 = 0.28209479177387814  # 1 / (2 * sqrt(pi)), SH degree-0 coefficient


def add_legacy_pointcloud_fields(verts: np.ndarray) -> np.ndarray:
    """Augment SHARP-style ply with red/green/blue (uchar) and outward nx/ny/nz
    so legacy point-cloud loaders (TouchDesigner Point File In, MeshLab, etc.)
    can display color and shading without a GS-aware shader.
    """
    n = verts.shape[0]
    legacy_dtype = np.dtype(VERTEX_DTYPE.descr + [
        ("nx", "f4"), ("ny", "f4"), ("nz", "f4"),
        ("r", "f4"), ("g", "f4"), ("b", "f4"), ("a", "f4"),
        ("red", "u1"), ("green", "u1"), ("blue", "u1"), ("Alpha", "u1"),
    ])
    out = np.empty(n, dtype=legacy_dtype)
    for name in VERTEX_DTYPE.names:
        out[name] = verts[name]

    # f_dc_* (SH degree 0) -> linear [0,1] and sRGB-ish [0,255].
    for src, dst_f, dst_u in (
        ("f_dc_0", "r", "red"),
        ("f_dc_1", "g", "green"),
        ("f_dc_2", "b", "blue"),
    ):
        c = np.clip(0.5 + SH_C0 * verts[src], 0.0, 1.0)
        out[dst_f] = c.astype(np.float32)
        out[dst_u] = (c * 255.0).astype(np.uint8)

    # opacity (logit) -> sigmoid -> alpha [0,1] + Alpha [0,255]
    a = 1.0 / (1.0 + np.exp(-verts["opacity"]))
    out["a"] = a.astype(np.float32)
    out["Alpha"] = (a * 255.0).astype(np.uint8)

    # outward radial normal (point-from-origin direction)
    pos = np.stack([verts["x"], verts["y"], verts["z"]], axis=-1)
    norms = np.linalg.norm(pos, axis=-1, keepdims=True) + 1e-8
    n_unit = pos / norms
    out["nx"], out["ny"], out["nz"] = n_unit[:, 0], n_unit[:, 1], n_unit[:, 2]
    return out


def write_merged_ply(verts: np.ndarray, out_path: Path,
                     legacy_pointcloud: bool = False) -> None:
    if legacy_pointcloud:
        verts = add_legacy_pointcloud_fields(verts)
    el = PlyElement.describe(verts, "vertex")
    PlyData([el], text=False, byte_order="<").write(str(out_path))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, type=Path)
    ap.add_argument("--output", required=True, type=Path)
    ap.add_argument("--side-count", type=int, default=8)
    ap.add_argument("--face-size", type=int, default=512)
    ap.add_argument("--fov-deg", type=float, default=None,
                    help="default = 360/side_count * 1.2 (20%% overlap)")
    ap.add_argument("--device", default="mps", choices=["mps", "cuda", "cpu"])
    ap.add_argument("--workdir", type=Path, default=Path("./work_sharp360"))
    import os
    default_sharp = (os.environ.get("RINGSPLAT_SHARP_BIN")
                     or shutil.which("sharp")
                     or "")
    ap.add_argument("--sharp-bin", type=Path, default=Path(default_sharp),
                    help="Path to ml-sharp's `sharp` CLI (env: RINGSPLAT_SHARP_BIN, "
                         "or first `sharp` on PATH).")
    ap.add_argument("--clip-yaw", action="store_true",
                    help="Hard yaw Voronoi clip to drop overlap region")
    ap.add_argument("--keep-work", action="store_true")
    ap.add_argument("--scale-align", action="store_true",
                    help="Rescale each face so faces share a common anchor "
                         "radius. Cheap fix for SHARP's per-face metric drift.")
    ap.add_argument("--anchor-percentile", type=float, default=50.0,
                    help="Percentile of |position| to align across faces "
                         "(50=median, 90/99=outer envelope). Use 99 for "
                         "round-from-above results. Default: 50.")
    ap.add_argument("--radius-cutoff", type=float, default=None,
                    help="Drop splats farther than this percentile from origin, "
                         "per face. e.g. 99.5 chops outlier tails. Default: off.")
    ap.add_argument("--legacy-pointcloud", action="store_true",
                    help="Also write red/green/blue + nx/ny/nz so non-GS "
                         "viewers (TouchDesigner Point File In, MeshLab) "
                         "can show color directly.")
    args = ap.parse_args()

    if not str(args.sharp_bin):
        sys.exit("error: --sharp-bin not provided and `sharp` not on PATH. "
                 "Install Apple ml-sharp (https://github.com/apple/ml-sharp) "
                 "and set RINGSPLAT_SHARP_BIN or pass --sharp-bin.")
    if args.fov_deg is None:
        args.fov_deg = 360.0 / args.side_count * 1.2  # 20% overlap

    print(f"[1/4] Cropping {args.side_count} faces (fov={args.fov_deg:.1f}°, "
          f"size={args.face_size})...")
    faces_dir = args.workdir / "faces"
    plys_dir = args.workdir / "plys"
    faces = crop_faces(args.input, args.side_count, args.face_size,
                       args.fov_deg, faces_dir)

    print(f"\n[2/4] SHARP per-face inference (device={args.device}, "
          f"each in fresh subprocess)...")
    env_extra = {"PYTORCH_MPS_HIGH_WATERMARK_RATIO": "0.0"} if args.device == "mps" else {}
    plys: list[tuple[float, Path]] = []
    for yaw, face_path in faces:
        print(f"\n  -- face yaw={yaw:.1f}° --")
        ply = run_sharp_subprocess(args.sharp_bin, face_path,
                                   plys_dir, args.device, env_extra)
        plys.append((yaw, ply))

    print(f"\n[3/4] Loading + rotating {len(plys)} face plys into world frame...")
    half_w = (360.0 / args.side_count) / 2.0
    raw_verts: list[np.ndarray] = []
    for yaw, ply_path in plys:
        v = load_face_vertex(ply_path)
        v = transform_to_world(v, yaw)
        raw_verts.append(v)
    if args.scale_align:
        raw_verts = scale_align_faces(raw_verts,
                                      anchor_percentile=args.anchor_percentile)
    if args.radius_cutoff is not None:
        before = sum(len(v) for v in raw_verts)
        raw_verts = [radial_cutoff(v, args.radius_cutoff) for v in raw_verts]
        after = sum(len(v) for v in raw_verts)
        print(f"  radius cutoff p{args.radius_cutoff:g}: "
              f"{before:,} -> {after:,} ({after*100/before:.1f}%)")
    all_verts: list[np.ndarray] = []
    for (yaw, _), v in zip(plys, raw_verts):
        if args.clip_yaw:
            before = len(v)
            v = voronoi_yaw_clip(v, yaw, half_w)
            print(f"  yaw={yaw:.1f}°: {before:,} -> {len(v):,} after clip")
        else:
            print(f"  yaw={yaw:.1f}°: {len(v):,} splats")
        all_verts.append(v)

    merged = np.concatenate(all_verts)
    print(f"\n[4/4] Merged {len(merged):,} splats -> {args.output}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_merged_ply(merged, args.output,
                     legacy_pointcloud=args.legacy_pointcloud)

    if not args.keep_work:
        shutil.rmtree(args.workdir, ignore_errors=True)
        print(f"  cleaned {args.workdir}")
    else:
        print(f"  kept work dir {args.workdir}")

    sz_mb = args.output.stat().st_size / 1024 / 1024
    print(f"\nDone: {merged.shape[0]:,} splats, {sz_mb:.1f} MB")


if __name__ == "__main__":
    main()
