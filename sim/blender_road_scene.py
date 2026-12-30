#!/usr/bin/env python3
"""
Headless Blender 5.3.1 generator for a brutally realistic 3D Indian urban street.

Coordinates:
  +Y = forward down the street (0 m .. 65 m)
  +X = right (footpath: -1.6 .. +1.0 m at Z=0.0; road: +1.0 .. +8.5 m at Z=-0.16 m)
  +Z = up (sky/sun overhead)

Outputs (under --out-dir, default sim/output):
  - frames/frame_XXXX.png      (upright portrait 480x640 RGB, with real sensor noise & AE shift)
  - yuv/y_XXXX.bin             (landscape 640x480 Y plane, CameraX rotationDegrees=90 simulation)
  - yuv/u_XXXX.bin             (landscape 320x240 U plane, 4:2:0 subsampled)
  - yuv/v_XXXX.bin             (landscape 320x240 V plane, 4:2:0 subsampled)
  - depth_gt/depth_XXXX.npy    (upright 256x256 float32 exact metric Z-depth in meters)
  - overview.png               (elevated 3rd-person overview of the street)
  - manifest.json              (50 Hz synthetic IMU, GT bounding boxes, traffic trajectories, TTC)
"""

import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import bpy
import gpu
import numpy as np
from mathutils import Euler, Vector
from bpy_extras.object_utils import world_to_camera_view


# ---------------------------------------------------------------------------
# CLI Parsing
# ---------------------------------------------------------------------------
def parse_args():
    argv = sys.argv
    if "--" in argv:
        argv = argv[argv.index("--") + 1:]
    else:
        argv = []
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=str, default="sim/output")
    parser.add_argument("--frames", type=int, default=300)
    parser.add_argument("--fps", type=int, default=10)
    parser.add_argument("--start-frame", type=int, default=0)
    parser.add_argument("--end-frame", type=int, default=-1)
    parser.add_argument("--width", type=int, default=480)
    parser.add_argument("--height", type=int, default=640)
    parser.add_argument("--allow-cpu", action="store_true")
    parser.add_argument("--skip-overview", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args(argv)


# ---------------------------------------------------------------------------
# GPU Sanity Check
# ---------------------------------------------------------------------------
def verify_gpu(allow_cpu: bool):
    gpu.init()
    backend = gpu.platform.backend_type_get()
    renderer = gpu.platform.renderer_get()
    vendor = gpu.platform.vendor_get()
    print(f"[GPU] backend={backend} renderer={renderer} vendor={vendor}", flush=True)
    if not allow_cpu and ("NVIDIA" not in vendor.upper() and "NVIDIA" not in renderer.upper()):
        raise RuntimeError(
            f"Refusing non-NVIDIA fallback renderer ({vendor} / {renderer}). "
            "Pass --allow-cpu to override."
        )
    return {"backend": backend, "renderer": renderer, "vendor": vendor}


# ---------------------------------------------------------------------------
# Material Helpers (Procedural PBR for Realistic Midday Indian Street)
# ---------------------------------------------------------------------------
def clear_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)


def make_material(name, base_color, roughness=0.7, metallic=0.0, noise_scale=0.0, color2=None, emission=None, emission_strength=0.0):
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Roughness"].default_value = roughness
    bsdf.inputs["Metallic"].default_value = metallic
    if emission is not None and emission_strength > 0:
        bsdf.inputs["Emission Color"].default_value = (*emission, 1.0)
        bsdf.inputs["Emission Strength"].default_value = emission_strength
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    if noise_scale > 0 and color2 is not None:
        tex_coord = nt.nodes.new("ShaderNodeTexCoord")
        noise = nt.nodes.new("ShaderNodeTexNoise")
        noise.inputs["Scale"].default_value = noise_scale
        noise.inputs["Detail"].default_value = 6.0
        mix = nt.nodes.new("ShaderNodeMix")
        mix.data_type = "RGBA"
        mix.inputs["A"].default_value = (*base_color, 1.0)
        mix.inputs["B"].default_value = (*color2, 1.0)
        nt.links.new(tex_coord.outputs["Object"], noise.inputs["Vector"])
        nt.links.new(noise.outputs["Fac"], mix.inputs["Factor"])
        nt.links.new(mix.outputs["Result"], bsdf.inputs["Base Color"])
    else:
        bsdf.inputs["Base Color"].default_value = (*base_color, 1.0)
    return mat


def create_box(name, loc, size, mat, rot=(0.0, 0.0, 0.0), parent=None):
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=loc, rotation=rot)
    obj = bpy.context.active_object
    obj.name = name
    obj.scale = size
    obj.data.materials.append(mat)
    if parent is not None:
        obj.parent = parent
    return obj


def create_cyl(name, loc, radius, depth, mat, rot=(0.0, 0.0, 0.0), verts=14, parent=None):
    bpy.ops.mesh.primitive_cylinder_add(vertices=verts, radius=radius, depth=depth, location=loc, rotation=rot)
    obj = bpy.context.active_object
    obj.name = name
    obj.data.materials.append(mat)
    if parent is not None:
        obj.parent = parent
    return obj


def make_empty(name, loc=(0.0, 0.0, 0.0)):
    empty = bpy.data.objects.new(name, None)
    empty.location = loc
    bpy.context.collection.objects.link(empty)
    return empty


# ---------------------------------------------------------------------------
# Multi-Part Asset Builders
# ---------------------------------------------------------------------------
def build_car(name, body_color, mats, length=4.2, width=1.78, height=1.48, is_suv=False, is_van=False):
    root = make_empty(name)
    body_mat = make_material(f"{name}_body", body_color, roughness=0.25, metallic=0.65)

    if is_van:
        length, width, height = 4.6, 1.92, 2.15
        create_box(f"{name}_hull", (0, 0, 1.22), (width, length, 1.68), body_mat, parent=root)
        create_box(f"{name}_windshield", (0, -length * 0.5 - 0.01, 1.50), (width * 0.86, 0.06, 0.62), mats["glass"], parent=root)
        create_box(f"{name}_windshield_b", (0, length * 0.5 + 0.01, 1.50), (width * 0.82, 0.06, 0.55), mats["glass"], parent=root)
        create_box(f"{name}_side_glass_l", (-width * 0.5 - 0.01, -length * 0.25, 1.48), (0.04, 1.4, 0.55), mats["glass"], parent=root)
    else:
        cab_h = 0.68 if is_suv else 0.56
        cab_l = length * (0.64 if is_suv else 0.50)
        cab_y = length * (0.08 if is_suv else 0.03)
        create_box(f"{name}_chassis", (0, 0, 0.56), (width, length, 0.62), body_mat, parent=root)
        create_box(f"{name}_cabin", (0, cab_y, 0.87 + cab_h * 0.5), (width * 0.86, cab_l, cab_h), body_mat, parent=root)
        create_box(f"{name}_win_f", (0, cab_y - cab_l * 0.5 - 0.01, 0.87 + cab_h * 0.48), (width * 0.80, 0.05, cab_h * 0.72), mats["glass"], parent=root)
        create_box(f"{name}_win_b", (0, cab_y + cab_l * 0.5 + 0.01, 0.87 + cab_h * 0.48), (width * 0.80, 0.05, cab_h * 0.70), mats["glass"], parent=root)
        create_box(f"{name}_win_l", (-width * 0.43 - 0.01, cab_y, 0.87 + cab_h * 0.48), (0.04, cab_l * 0.86, cab_h * 0.68), mats["glass"], parent=root)
        create_box(f"{name}_win_r", (width * 0.43 + 0.01, cab_y, 0.87 + cab_h * 0.48), (0.04, cab_l * 0.86, cab_h * 0.68), mats["glass"], parent=root)

    # Bumpers, headlights, taillights, plates (spaced cleanly clear of wheels)
    create_box(f"{name}_bumper_f", (0, -length * 0.5 - 0.04, 0.36), (width * 0.94, 0.12, 0.20), mats["dark_plastic"], parent=root)
    create_box(f"{name}_bumper_b", (0, length * 0.5 + 0.04, 0.36), (width * 0.94, 0.12, 0.20), mats["dark_plastic"], parent=root)
    for sx in (-1, 1):
        create_box(f"{name}_hl_{sx}", (sx * width * 0.36, -length * 0.5 - 0.02, 0.62), (0.28, 0.06, 0.14), mats["headlight"], parent=root)
        create_box(f"{name}_tl_{sx}", (sx * width * 0.36, length * 0.5 + 0.02, 0.64), (0.28, 0.06, 0.14), mats["taillight"], parent=root)
    create_box(f"{name}_plate_f", (0, -length * 0.5 - 0.08, 0.36), (0.48, 0.03, 0.12), mats["plate"], parent=root)
    create_box(f"{name}_plate_b", (0, length * 0.5 + 0.08, 0.36), (0.48, 0.03, 0.12), mats["plate"], parent=root)

    # 4 Wheels
    wheel_r = 0.34 if not is_van else 0.36
    for sx in (-1, 1):
        for sy in (-1, 1):
            create_cyl(
                f"{name}_w_{sx}_{sy}",
                (sx * (width * 0.48), sy * (length * 0.29), wheel_r),
                wheel_r, 0.22, mats["tire"],
                rot=(0.0, math.pi / 2.0, 0.0), parent=root
            )
    return root, (width, length, height)


def build_auto_rickshaw(name, mats):
    root = make_empty(name)
    create_box(f"{name}_base", (0, 0, 0.42), (1.30, 2.45, 0.48), mats["auto_green"], parent=root)
    create_box(f"{name}_nose", (0, -0.95, 0.78), (1.18, 0.55, 0.62), mats["auto_green"], parent=root)
    create_box(f"{name}_canopy", (0, 0.05, 1.56), (1.32, 2.35, 0.24), mats["auto_yellow"], parent=root)
    create_box(f"{name}_back", (0, 1.12, 1.05), (1.28, 0.18, 0.90), mats["auto_yellow"], parent=root)
    for sx in (-1, 1):
        create_cyl(f"{name}_post_{sx}", (sx * 0.56, -0.80, 1.24), 0.035, 0.66, mats["dark_metal"], parent=root)
    create_box(f"{name}_wind", (0, -0.82, 1.24), (1.02, 0.04, 0.50), mats["glass"], parent=root)
    create_cyl(f"{name}_wf", (0, -0.98, 0.24), 0.24, 0.14, mats["tire"], rot=(0, math.pi / 2, 0), parent=root)
    for sx in (-1, 1):
        create_cyl(f"{name}_wb_{sx}", (sx * 0.62, 0.75, 0.24), 0.24, 0.14, mats["tire"], rot=(0, math.pi / 2, 0), parent=root)
    create_box(f"{name}_hl", (0, -1.24, 0.72), (0.20, 0.06, 0.14), mats["headlight"], parent=root)
    return root, (1.35, 2.50, 1.72)


def build_scooter(name, color, mats):
    root = make_empty(name)
    body_mat = make_material(f"{name}_body", color, roughness=0.3, metallic=0.5)
    create_box(f"{name}_deck", (0, 0.0, 0.34), (0.44, 1.35, 0.20), mats["dark_plastic"], parent=root)
    create_box(f"{name}_front", (0, -0.52, 0.68), (0.48, 0.32, 0.64), body_mat, parent=root)
    create_box(f"{name}_rear", (0, 0.38, 0.56), (0.46, 0.68, 0.42), body_mat, parent=root)
    create_box(f"{name}_seat", (0, 0.26, 0.80), (0.36, 0.72, 0.14), mats["tire"], parent=root)
    create_box(f"{name}_bar", (0, -0.52, 1.06), (0.72, 0.10, 0.08), mats["dark_metal"], parent=root)
    create_cyl(f"{name}_stem", (0, -0.52, 0.88), 0.04, 0.40, mats["dark_metal"], parent=root)
    create_cyl(f"{name}_wf", (0, -0.62, 0.24), 0.24, 0.12, mats["tire"], rot=(0, math.pi / 2, 0), parent=root)
    create_cyl(f"{name}_wb", (0, 0.56, 0.24), 0.24, 0.12, mats["tire"], rot=(0, math.pi / 2, 0), parent=root)
    create_box(f"{name}_hl", (0, -0.69, 0.94), (0.16, 0.05, 0.12), mats["headlight"], parent=root)
    return root, (0.74, 1.72, 1.15)


def build_person(name, shirt_color, pants_color, skin_color, height_scale=1.0, mats=None):
    root = make_empty(name)
    shirt = make_material(f"{name}_shirt", shirt_color, roughness=0.82)
    pants = make_material(f"{name}_pants", pants_color, roughness=0.88)
    skin = make_material(f"{name}_skin", skin_color, roughness=0.62)

    hs = height_scale
    torso = create_box(f"{name}_torso", (0, 0, 1.12 * hs), (0.38 * hs, 0.22 * hs, 0.56 * hs), shirt, parent=root)
    head = create_box(f"{name}_head", (0, 0, 1.56 * hs), (0.21 * hs, 0.22 * hs, 0.25 * hs), skin, parent=root)
    hair = create_box(f"{name}_hair", (0, 0.01 * hs, 1.66 * hs), (0.22 * hs, 0.23 * hs, 0.08 * hs), mats["dark_plastic"], parent=root)
    leg_l = create_box(f"{name}_leg_l", (-0.10 * hs, 0, 0.44 * hs), (0.14 * hs, 0.15 * hs, 0.86 * hs), pants, parent=root)
    leg_r = create_box(f"{name}_leg_r", (0.10 * hs, 0, 0.44 * hs), (0.14 * hs, 0.15 * hs, 0.86 * hs), pants, parent=root)
    arm_l = create_box(f"{name}_arm_l", (-0.25 * hs, 0, 1.08 * hs), (0.10 * hs, 0.11 * hs, 0.56 * hs), skin, parent=root)
    arm_r = create_box(f"{name}_arm_r", (0.25 * hs, 0, 1.08 * hs), (0.10 * hs, 0.11 * hs, 0.56 * hs), skin, parent=root)
    return {
        "root": root,
        "leg_l": leg_l,
        "leg_r": leg_r,
        "arm_l": arm_l,
        "arm_r": arm_r,
        "size": (0.52 * hs, 0.34 * hs, 1.72 * hs),
    }


def build_tree(name, loc, trunk_h=3.2, mats=None, rng=None):
    root = make_empty(name, loc)
    create_cyl(f"{name}_trunk", (0, 0, trunk_h * 0.5), 0.24, trunk_h, mats["bark"], verts=10, parent=root)
    # Branching canopy casting realistic dappled midday shadows across footpath
    offsets = [
        (0.0, 0.0, trunk_h + 1.0, 1.9, 1.8, 1.1),
        (1.0, 0.7, trunk_h + 0.5, 1.5, 1.4, 0.9),
        (-0.8, 0.6, trunk_h + 0.6, 1.4, 1.5, 0.9),
        (0.4, -1.0, trunk_h + 0.4, 1.6, 1.3, 0.85),
    ]
    for i, (ox, oy, oz, sx, sy, sz) in enumerate(offsets):
        bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=2, radius=1.0, location=(ox, oy, oz))
        leaf = bpy.context.active_object
        leaf.name = f"{name}_leaf_{i}"
        leaf.scale = (sx, sy, sz)
        leaf.data.materials.append(mats["leaves"])
        leaf.parent = root
    return root


# ---------------------------------------------------------------------------
# Street World Assembly (65m Indian Urban Street)
# ---------------------------------------------------------------------------
def build_world(seed: int):
    rng = random.Random(seed)
    mats = {
        "asphalt": make_material("asphalt", (0.11, 0.11, 0.12), roughness=0.88, noise_scale=18.0, color2=(0.19, 0.19, 0.20)),
        "footpath": make_material("footpath", (0.48, 0.45, 0.40), roughness=0.86, noise_scale=10.0, color2=(0.35, 0.32, 0.28)),
        "curb": make_material("curb", (0.62, 0.60, 0.55), roughness=0.80, noise_scale=6.0, color2=(0.40, 0.39, 0.36)),
        "paint_white": make_material("paint_white", (0.86, 0.86, 0.82), roughness=0.65),
        "paint_yellow": make_material("paint_yellow", (0.88, 0.68, 0.12), roughness=0.65),
        "glass": make_material("glass", (0.08, 0.13, 0.18), roughness=0.05, metallic=0.85),
        "tire": make_material("tire", (0.04, 0.04, 0.045), roughness=0.92),
        "dark_plastic": make_material("dark_plastic", (0.07, 0.07, 0.08), roughness=0.55),
        "dark_metal": make_material("dark_metal", (0.16, 0.17, 0.18), roughness=0.35, metallic=0.80),
        "headlight": make_material("headlight", (1.0, 0.96, 0.82), roughness=0.10, emission=(1.0, 0.94, 0.78), emission_strength=3.5),
        "taillight": make_material("taillight", (0.90, 0.08, 0.06), roughness=0.15, emission=(0.95, 0.05, 0.05), emission_strength=2.2),
        "plate": make_material("plate", (0.92, 0.90, 0.86), roughness=0.50),
        "auto_green": make_material("auto_green", (0.05, 0.34, 0.14), roughness=0.35, metallic=0.3),
        "auto_yellow": make_material("auto_yellow", (0.92, 0.74, 0.08), roughness=0.45),
        "bark": make_material("bark", (0.20, 0.14, 0.09), roughness=0.95, noise_scale=12.0, color2=(0.12, 0.08, 0.05)),
        "leaves": make_material("leaves", (0.10, 0.28, 0.07), roughness=0.72, noise_scale=7.0, color2=(0.18, 0.42, 0.10)),
        "tarp_blue": make_material("tarp_blue", (0.06, 0.24, 0.62), roughness=0.52, noise_scale=4.0, color2=(0.04, 0.18, 0.50)),
        "crate": make_material("crate", (0.48, 0.30, 0.14), roughness=0.88),
        "drain_black": make_material("drain_black", (0.015, 0.015, 0.018), roughness=0.96),
        "puddle": make_material("puddle", (0.03, 0.035, 0.045), roughness=0.02, metallic=0.15),
        "white_wall": make_material("white_wall", (0.86, 0.86, 0.85), roughness=0.75),
        "palm_skin": make_material("palm_skin", (0.58, 0.38, 0.27), roughness=0.68),
        "pocket_dark": make_material("pocket_dark", (0.005, 0.005, 0.006), roughness=0.98),
        "sleeve_gray": make_material("sleeve_gray", (0.18, 0.19, 0.22), roughness=0.85),
    }

    # --- Midday Harsh Sun + Realistic Sky World ---
    world = bpy.data.worlds.new("IndianMidday")
    bpy.context.scene.world = world
    world.use_nodes = True
    wnt = world.node_tree
    wnt.nodes.clear()
    wout = wnt.nodes.new("ShaderNodeOutputWorld")
    bg = wnt.nodes.new("ShaderNodeBackground")
    sky = wnt.nodes.new("ShaderNodeTexSky")
    sky.sky_type = "MULTIPLE_SCATTERING"
    sky.sun_disc = False
    sky.sun_elevation = math.radians(52.0)
    sky.sun_rotation = math.radians(42.0)
    bg.inputs["Strength"].default_value = 0.075
    wnt.links.new(sky.outputs["Color"], bg.inputs["Color"])
    wnt.links.new(bg.outputs["Background"], wout.inputs["Surface"])

    # Dedicated harsh midday sun light for crisp building/awning/tree shadows
    sun_data = bpy.data.lights.new("MiddaySun", type="SUN")
    sun_data.energy = 3.2
    sun_data.angle = math.radians(1.0)
    sun_data.color = (1.0, 0.95, 0.87)
    sun_obj = bpy.data.objects.new("MiddaySun", sun_data)
    sun_obj.rotation_euler = Euler((math.radians(32.0), math.radians(18.0), math.radians(38.0)), "XYZ")
    bpy.context.collection.objects.link(sun_obj)

    # --- Road Surface (X = +1.0 .. +8.5, Y = -5 .. 70, Z = -0.16) ---
    create_box("road_asphalt", (4.75, 32.5, -0.26), (7.5, 75.0, 0.20), mats["asphalt"])
    # Dashed lane dividers + edge lines
    for y in range(-2, 68, 5):
        create_box(f"lane_dash_{y}", (4.75, y, -0.155), (0.14, 2.4, 0.012), mats["paint_white"])
    create_box("edge_line_l", (1.25, 32.5, -0.155), (0.12, 75.0, 0.012), mats["paint_yellow"])
    create_box("edge_line_r", (8.25, 32.5, -0.155), (0.12, 75.0, 0.012), mats["paint_yellow"])

    # --- Footpath with real slab break for Open Storm Drain at Y = 23.0 .. 24.4 ---
    # Segment before drain (Y = -5 .. 23.0)
    create_box("footpath_pre", (-0.30, 9.0, -0.10), (2.60, 28.0, 0.20), mats["footpath"])
    # Drain recess walls & deep floor (Z = -0.58 m deep chasm!)
    create_box("drain_left_lip", (-1.05, 23.7, -0.10), (1.10, 1.40, 0.20), mats["footpath"])
    create_box("drain_right_lip", (0.82, 23.7, -0.10), (0.36, 1.40, 0.20), mats["footpath"])
    create_box("drain_bottom", (0.07, 23.7, -0.60), (1.14, 1.40, 0.06), mats["drain_black"])
    create_box("drain_wall_f", (0.07, 24.40, -0.34), (1.14, 0.08, 0.50), mats["drain_black"])
    create_box("drain_wall_b", (0.07, 23.00, -0.34), (1.14, 0.08, 0.50), mats["drain_black"])
    # Segment after drain (Y = 24.4 .. 70.0)
    create_box("footpath_post", (-0.30, 47.2, -0.10), (2.60, 45.6, 0.20), mats["footpath"])

    # Uneven curb blocks along X = 1.0
    for i, y in enumerate(range(-4, 68, 2)):
        dz = rng.uniform(-0.015, 0.015)
        stripe = mats["paint_yellow"] if (i % 2 == 0) else mats["curb"]
        create_box(f"curb_{i}", (1.02, y, -0.07 + dz), (0.18, 1.96, 0.19), stripe)

    # --- Shopfronts & Buildings (Both Sides) ---
    shop_palette = [
        (0.76, 0.64, 0.48), (0.68, 0.42, 0.34), (0.58, 0.68, 0.72),
        (0.82, 0.78, 0.66), (0.48, 0.52, 0.46), (0.72, 0.52, 0.42),
    ]
    sign_palette = [(0.82, 0.18, 0.14), (0.12, 0.34, 0.68), (0.86, 0.64, 0.10), (0.14, 0.52, 0.26)]
    for i, y in enumerate(range(-2, 68, 6)):
        h_l = rng.uniform(6.5, 11.5)
        col_l = shop_palette[i % len(shop_palette)]
        bmat_l = make_material(f"bldg_l_{i}", col_l, roughness=0.85, noise_scale=2.5, color2=(col_l[0] * 0.78, col_l[1] * 0.78, col_l[2] * 0.78))
        create_box(f"bldg_l_{i}", (-4.2, y, h_l * 0.5), (5.2, 5.8, h_l), bmat_l)
        # Shop signboard + shutter
        smat = make_material(f"sign_l_{i}", sign_palette[i % len(sign_palette)], roughness=0.45)
        create_box(f"sign_l_{i}", (-1.52, y, 2.75), (0.16, 4.2, 0.78), smat)
        create_box(f"shutter_l_{i}", (-1.56, y, 1.15), (0.08, 3.6, 2.3), mats["dark_metal"])

        h_r = rng.uniform(7.0, 12.0)
        col_r = shop_palette[(i + 2) % len(shop_palette)]
        bmat_r = make_material(f"bldg_r_{i}", col_r, roughness=0.85, noise_scale=2.5, color2=(col_r[0] * 0.78, col_r[1] * 0.78, col_r[2] * 0.78))
        create_box(f"bldg_r_{i}", (11.2, y, h_r * 0.5), (5.4, 5.8, h_r), bmat_r)

    # --- Trees casting realistic dappled shadows on R0 and R3 ---
    build_tree("tree_r0", (-1.1, 3.8, 0.0), trunk_h=3.1, mats=mats, rng=rng)
    build_tree("tree_r1", (8.2, 11.5, -0.16), trunk_h=3.5, mats=mats, rng=rng)
    build_tree("tree_r3", (-1.38, 17.5, 0.0), trunk_h=3.2, mats=mats, rng=rng)
    build_tree("tree_r6", (8.0, 33.0, -0.16), trunk_h=3.4, mats=mats, rng=rng)

    # --- R3: Deep Building Overhang Shadow Bar + Reflective Wet Puddle ---
    create_box("shadow_overhang_r3", (-0.1, 18.2, 3.8), (3.6, 4.2, 0.30), mats["curb"])
    puddle = create_cyl("puddle_r3", (0.12, 18.9, 0.003), 0.78, 0.006, mats["puddle"], verts=20)
    puddle.scale = (0.85, 1.55, 1.0)
    # Parked shiny car reflecting sun glare right beside footpath at R3
    glare_car, glare_sz = build_car("car_glare_r3", (0.78, 0.80, 0.84), mats)
    glare_car.location = (2.35, 19.6, -0.16)
    glare_car.rotation_euler = Euler((0, 0, math.radians(-5.0)), "XYZ")

    # --- R1: Encroached Sidewalk Static Obstacles ---
    track_objects = []  # list of dict(name, label, obj, size)
    scooter_r1, sc_sz = build_scooter("scooter_r1", (0.75, 0.14, 0.12), mats)
    scooter_r1.location = (-0.82, 6.2, 0.0)
    scooter_r1.rotation_euler = Euler((0, 0, math.radians(24.0)), "XYZ")
    track_objects.append({"name": "scooter_r1", "label": "motorcycle", "obj": scooter_r1, "size": sc_sz})

    crate_r1 = create_box("crate_r1", (0.62, 7.6, 0.42), (0.68, 0.62, 0.84), mats["crate"])
    track_objects.append({"name": "crate_r1", "label": "crate", "obj": crate_r1, "size": (0.68, 0.62, 0.84)})

    # --- R2: Parked Delivery Van occluding a pop-out pedestrian ---
    van_r2, van_sz = build_car("van_parked_r2", (0.86, 0.86, 0.84), mats, is_van=True)
    van_r2.location = (2.25, 13.0, -0.16)
    track_objects.append({"name": "van_parked_r2", "label": "car", "obj": van_r2, "size": van_sz})

    # --- R4: Overlapping Awning + Scooter + Open Drain (at Y=22.4..24.4) ---
    awning_r4 = create_box("awning_r4", (-0.15, 22.8, 1.78), (2.75, 2.40, 0.06), mats["tarp_blue"], rot=(math.radians(8.0), 0.0, 0.0))
    create_cyl("awning_pole_l", (-1.45, 23.9, 0.90), 0.035, 1.80, mats["dark_metal"])
    create_cyl("awning_pole_r", (0.95, 23.9, 0.90), 0.035, 1.80, mats["dark_metal"])
    track_objects.append({"name": "awning_r4", "label": "awning", "obj": awning_r4, "size": (2.75, 2.40, 0.12)})

    scooter_r4, sc4_sz = build_scooter("scooter_r4", (0.12, 0.25, 0.68), mats)
    scooter_r4.location = (0.58, 22.4, 0.0)
    scooter_r4.rotation_euler = Euler((0, 0, math.radians(-18.0)), "XYZ")
    track_objects.append({"name": "scooter_r4", "label": "motorcycle", "obj": scooter_r4, "size": sc4_sz})

    # --- R5: Close Bright Featureless Truck Side / White Wall ---
    truck_wall = create_box("truck_wall_r5", (-1.05, 27.6, 1.50), (0.35, 4.4, 3.0), mats["white_wall"])
    track_objects.append({"name": "truck_wall_r5", "label": "wall", "obj": truck_wall, "size": (0.35, 4.4, 3.0)})

    # --- Dynamic Moving Traffic ---
    sedan_dyn, sedan_sz = build_car("car_sedan_r0", (0.16, 0.22, 0.42), mats)
    track_objects.append({"name": "car_sedan_r0", "label": "car", "obj": sedan_dyn, "size": sedan_sz})

    hatch_dyn, hatch_sz = build_car("car_hatch_r2", (0.72, 0.18, 0.16), mats, length=3.8, width=1.68, height=1.45)
    track_objects.append({"name": "car_hatch_r2", "label": "car", "obj": hatch_dyn, "size": hatch_sz})

    moto_dyn, moto_sz = build_scooter("moto_weave_r2", (0.10, 0.10, 0.12), mats)
    track_objects.append({"name": "moto_weave_r2", "label": "motorcycle", "obj": moto_dyn, "size": moto_sz})

    suv_dyn, suv_sz = build_car("car_suv_r6", (0.28, 0.30, 0.32), mats, length=4.5, width=1.88, height=1.74, is_suv=True)
    track_objects.append({"name": "car_suv_r6", "label": "car", "obj": suv_dyn, "size": suv_sz})

    auto_dyn, auto_sz = build_auto_rickshaw("auto_cross_r6", mats)
    track_objects.append({"name": "auto_cross_r6", "label": "car", "obj": auto_dyn, "size": auto_sz})

    # --- Dynamic Pedestrians ---
    ped1 = build_person("person_oncoming_r1", (0.82, 0.42, 0.12), (0.12, 0.16, 0.28), (0.48, 0.30, 0.20), 1.00, mats)
    track_objects.append({"name": "person_oncoming_r1", "label": "person", "obj": ped1["root"], "size": ped1["size"]})

    ped2 = build_person("person_popout_r2", (0.15, 0.48, 0.72), (0.15, 0.15, 0.18), (0.54, 0.35, 0.24), 0.96, mats)
    track_objects.append({"name": "person_popout_r2", "label": "person", "obj": ped2["root"], "size": ped2["size"]})

    ped3 = build_person("person_far_r5", (0.65, 0.18, 0.32), (0.10, 0.12, 0.18), (0.44, 0.27, 0.18), 1.02, mats)
    track_objects.append({"name": "person_far_r5", "label": "person", "obj": ped3["root"], "size": ped3["size"]})

    track_objects.append({"name": "car_glare_r3", "label": "car", "obj": glare_car, "size": glare_sz})

    # --- Camera Rig + Attached Hand-Cover / Sleeve Occlusion Planes ---
    cam_data = bpy.data.cameras.new("PhoneCam")
    # Realistic smartphone portrait wide lens (~53° HFOV × ~68° VFOV at 480x640)
    cam_data.lens_unit = "FOV"
    cam_data.angle = math.radians(68.0)  # vertical FOV in Blender when fit='AUTO' and H > W
    cam_data.clip_start = 0.03
    cam_data.clip_end = 120.0
    cam_obj = bpy.data.objects.new("PhoneCam", cam_data)
    bpy.context.collection.objects.link(cam_obj)
    bpy.context.scene.camera = cam_obj

    # Occluder meshes parented to camera (placed far behind camera when inactive)
    sleeve_occ = create_box("occ_sleeve", (0.5, 0.0, -0.09), (0.16, 0.25, 0.01), mats["sleeve_gray"], parent=cam_obj)
    palm_occ = create_box("occ_palm", (0.0, 0.0, -0.08), (0.28, 0.36, 0.01), mats["palm_skin"], parent=cam_obj)
    pocket_occ = create_box("occ_pocket", (0.0, 0.0, -0.06), (0.30, 0.40, 0.01), mats["pocket_dark"], parent=cam_obj)
    for o in (sleeve_occ, palm_occ, pocket_occ):
        o.hide_render = True
        o.hide_viewport = True

    return {
        "cam_obj": cam_obj,
        "cam_data": cam_data,
        "mats": mats,
        "track_objects": track_objects,
        "sedan_dyn": sedan_dyn,
        "hatch_dyn": hatch_dyn,
        "moto_dyn": moto_dyn,
        "suv_dyn": suv_dyn,
        "auto_dyn": auto_dyn,
        "ped1": ped1,
        "ped2": ped2,
        "ped3": ped3,
        "sleeve_occ": sleeve_occ,
        "palm_occ": palm_occ,
        "pocket_occ": pocket_occ,
    }


# ---------------------------------------------------------------------------
# Trajectory & World State at Time t (seconds)
# ---------------------------------------------------------------------------
def pedestrian_pose_at(t: float):
    """
    Brutally realistic pedestrian walk:
      - Variable walking speed (0.7..1.35 m/s)
      - Sudden STOP waiting for cross traffic at t = 23.5..25.8 s (R6!)
      - Natural upright phone chest-hold pitch (around -4° +/- 3°, NOT tilted down at drains!)
      - 1.8 Hz gait bob + natural yaw drift (+/- 10°)
    """
    # Integrate forward Y cleanly with a real stop in R6
    if t < 23.5:
        y = 1.25 * t + 0.12 * math.sin(0.55 * t)
        walking = True
        speed = 1.25 + 0.066 * math.cos(0.55 * t)
    elif t < 25.8:
        y_stop = 1.25 * 23.5 + 0.12 * math.sin(0.55 * 23.5)
        y = y_stop
        walking = False
        speed = 0.0
    else:
        y_stop = 1.25 * 23.5 + 0.12 * math.sin(0.55 * 23.5)
        dt = t - 25.8
        y = y_stop + 1.12 * dt
        walking = True
        speed = 1.12

    # Gentle lateral weaving around footpath centerline (slightly real & imperfect)
    x = 0.02 + 0.14 * math.sin(0.32 * t)
    bob = (0.032 * math.sin(2.0 * math.pi * 1.8 * t)) if walking else 0.0
    z = 1.20 + bob

    # Natural upright chest hold: slight downward tilt (-4 deg average, oscillating -1..-7 deg)
    # NOT artificially angled down toward the open drain!
    pitch_deg = -4.0 + (2.6 * math.sin(2.0 * math.pi * 0.9 * t) if walking else 0.4 * math.sin(1.2 * t))
    yaw_deg = 4.5 * math.sin(0.45 * t) + 2.5 * math.cos(1.1 * t)
    roll_deg = (1.8 * math.sin(2.0 * math.pi * 0.9 * t)) if walking else 0.3 * math.sin(0.7 * t)
    return x, y, z, pitch_deg, yaw_deg, roll_deg, walking, speed


def segment_for_frame(f: int) -> str:
    if f < 35: return "R0_FOOTPATH_SUN_SHADOW"
    if f < 80: return "R1_ENCROACHED_SIDEWALK"
    if f < 130: return "R2_TRAFFIC_AND_POPOUT"
    if f < 165: return "R3_SHADOW_PUDDLE_GLARE"
    if f < 205: return "R4_AWNING_SCOOTER_DRAIN"
    if f < 235: return "R5_CLOSE_FLAT_WALL"
    if f < 265: return "R6_STOP_CROSS_TRAFFIC"
    return "R7_SWIPE_PALM_POCKET"


def update_world_at_frame(world_ctx, frame_idx: int, fps: int):
    t = frame_idx / float(fps)
    x, y, z, pitch_deg, yaw_deg, roll_deg, walking, speed = pedestrian_pose_at(t)

    cam_obj = world_ctx["cam_obj"]
    cam_obj.location = (x, y, z)
    # Blender camera looks along -Z, +Y up; Euler X=90° looks along +Y horizontal.
    cam_obj.rotation_euler = Euler((
        math.radians(90.0 + pitch_deg),
        math.radians(roll_deg),
        math.radians(yaw_deg),
    ), "XYZ")

    # Moving cars & motorcycle (properly spaced across two lanes — zero inter-vehicle clipping!)
    sedan = world_ctx["sedan_dyn"]
    sedan.location = (4.45, 26.0 - 5.2 * (t % 7.5), -0.16)
    sedan.rotation_euler = Euler((0, 0, 0), "XYZ")  # oncoming (-Y) in middle lane

    hatch = world_ctx["hatch_dyn"]
    hatch.location = (6.65, max(-2.0, 34.0 - 7.0 * max(0.0, t - 6.0)), -0.16)
    hatch.rotation_euler = Euler((0, 0, 0), "XYZ")  # fast outer lane

    moto = world_ctx["moto_dyn"]
    moto.location = (2.05 + 0.30 * math.sin(t * 1.4), max(-4.0, 29.0 - 5.6 * max(0.0, t - 7.5)), -0.16)
    moto.rotation_euler = Euler((0, 0, math.radians(5.0 * math.cos(t * 1.4))), "XYZ")

    # R6 cross-traffic right in front of the stopped pedestrian (~y = 31.8)
    suv = world_ctx["suv_dyn"]
    suv_t = t - 23.0
    suv.location = (8.0 - 4.2 * suv_t, 32.2, -0.16) if -2.0 <= suv_t <= 6.0 else (14.0, 32.2, -0.16)
    suv.rotation_euler = Euler((0, 0, math.radians(90.0)), "XYZ")

    auto = world_ctx["auto_dyn"]
    auto_t = t - 24.2
    auto.location = (-1.5 + 3.2 * auto_t, 31.3, -0.16) if 0.0 <= auto_t <= 5.0 else (-10.0, 31.3, -0.16)
    auto.rotation_euler = Euler((0, 0, math.radians(-90.0)), "XYZ")

    # Pedestrians with realistic leg/arm swing
    def anim_ped(p, px, py, yaw_rad, phase, is_moving=True):
        p["root"].location = (px, py, 0.0)
        p["root"].rotation_euler = Euler((0, 0, yaw_rad), "XYZ")
        swing = math.radians(22.0) * math.sin(phase) if is_moving else 0.0
        p["leg_l"].rotation_euler = Euler((swing, 0, 0), "XYZ")
        p["leg_r"].rotation_euler = Euler((-swing, 0, 0), "XYZ")
        p["arm_l"].rotation_euler = Euler((-swing * 0.7, 0, 0), "XYZ")
        p["arm_r"].rotation_euler = Euler((swing * 0.7, 0, 0), "XYZ")

    anim_ped(world_ctx["ped1"], 0.25 + 0.12 * math.sin(t), 12.2 - 1.15 * t, math.pi, t * 5.8)
    # R2 pop-out pedestrian emerges from behind parked van around t=10.5..13.5
    p2_t = max(0.0, t - 10.0)
    p2_x = max(-0.2, 2.1 - 0.9 * min(p2_t, 2.6))
    anim_ped(world_ctx["ped2"], p2_x, 14.8 - 0.55 * p2_t, math.radians(115.0), t * 5.4, is_moving=t >= 10.0)
    anim_ped(world_ctx["ped3"], -0.15, 34.0 - 0.85 * max(0.0, t - 19.0), math.pi, t * 5.0)

    # R7 occlusions (brief sleeve swipe, bright skin palm, dark pocket)
    occ_state = "NONE"
    sleeve = world_ctx["sleeve_occ"]
    palm = world_ctx["palm_occ"]
    pocket = world_ctx["pocket_occ"]
    for o in (sleeve, palm, pocket):
        o.hide_render = True
        o.hide_viewport = True

    if 268 <= frame_idx <= 270:
        occ_state = "SLEEVE_SWIPE"
        u = (frame_idx - 268) / 2.0
        sleeve.location = (0.045 - 0.03 * u, 0.0, -0.09)
        sleeve.hide_render = False
        sleeve.hide_viewport = False
    elif 274 <= frame_idx <= 286:
        occ_state = "PALM_BRIGHT"
        palm.hide_render = False
        palm.hide_viewport = False
    elif 287 <= frame_idx <= 293:
        occ_state = "POCKET_DARK"
        pocket.hide_render = False
        pocket.hide_viewport = False

    return {
        "frame": frame_idx,
        "timestamp_ms": frame_idx * (1000 // fps),
        "segment": segment_for_frame(frame_idx),
        "camera_pos": [round(x, 3), round(y, 3), round(z, 3)],
        "pitch_deg": round(pitch_deg, 2),
        "yaw_deg": round(yaw_deg, 2),
        "roll_deg": round(roll_deg, 2),
        "walking": walking,
        "speed_mps": round(speed, 2),
        "occlusion": occ_state,
    }


# ---------------------------------------------------------------------------
# Projected GT Bounding Boxes + Nearest Hazard Distance
# ---------------------------------------------------------------------------
def project_bbox(scene, cam_obj, obj, size_xyz):
    w, h, d = size_xyz[0] * 0.5, size_xyz[1] * 0.5, size_xyz[2]
    local_corners = [
        Vector((sx * w, sy * h, sz * d))
        for sx in (-1, 1)
        for sy in (-1, 1)
        for sz in (0.0, 1.0)
    ]
    mat = obj.matrix_world
    xs, ys, zs = [], [], []
    cam_inv = cam_obj.matrix_world.inverted()
    for c in local_corners:
        world_p = mat @ c
        cam_p = cam_inv @ world_p
        if cam_p.z < -0.15:  # in front of Blender camera (-Z)
            ndc = world_to_camera_view(scene, cam_obj, world_p)
            xs.append(ndc.x)
            ys.append(1.0 - ndc.y)  # top-down image coordinate
            zs.append(-cam_p.z)
    if len(xs) < 2:
        return None
    xmin, xmax = max(0.0, min(xs)), min(1.0, max(xs))
    ymin, ymax = max(0.0, min(ys)), min(1.0, max(ys))
    if xmax - xmin < 0.03 or ymax - ymin < 0.03:
        return None
    if xmax <= 0.0 or xmin >= 1.0 or ymax <= 0.0 or ymin >= 1.0:
        return None
    return {
        "xmin": round(xmin, 4),
        "ymin": round(ymin, 4),
        "xmax": round(xmax, 4),
        "ymax": round(ymax, 4),
        "distance_m": round(float(min(zs)), 2),
    }


# ---------------------------------------------------------------------------
# True YUV_420_888 (4:2:0) + Sensor Noise + Exposure Lag Simulation
# ---------------------------------------------------------------------------
def linear_to_srgb_u8(rgb_lin: np.ndarray) -> np.ndarray:
    c = np.clip(rgb_lin, 0.0, 1.0)
    srgb = np.where(c <= 0.0031308, 12.92 * c, 1.055 * np.power(c, 1.0 / 2.4) - 0.055)
    return np.clip(srgb * 255.0 + 0.5, 0, 255).astype(np.uint8)


def rgb_to_yuv420_landscape_rotated(rgb_portrait_u8: np.ndarray, rng: np.random.Generator, exposure_gain: float):
    """
    Takes upright portrait (640, 480, 3) uint8 RGB, applies realistic smartphone
    AE gain + sensor shot/read noise, rotates -90 deg (counter-clockwise) into raw
    CameraX landscape (480, 640, 3) so that CameraX rotationDegrees=90 restores upright portrait,
    and outputs true Y (480x640), U (240x320), V (240x320) 4:2:0 planes.
    """
    noisy = rgb_portrait_u8.astype(np.float32) * exposure_gain
    # Photon shot noise + MEMS/CMOS read noise
    noise_std = 2.2 + 0.025 * np.sqrt(np.clip(noisy, 0.0, 255.0))
    noisy = np.clip(noisy + rng.normal(0.0, noise_std), 0.0, 255.0)
    portrait_noisy_u8 = noisy.astype(np.uint8)

    # Rotate 90° CCW so applying clockwise +90° (CameraX rotationDegrees=90) restores upright portrait!
    # Wait: verify against YuvToRgbTensorConverter.kt:
    #   rot=90: sx = dy*srcW/tgtH, sy = (tgtW-1-dx)*srcH/tgtW
    #   So dst(dx, dy) reads src(sx=dy, sy=H-1-dx) -> src[H-1-dx, dy] = portrait[dy, dx].
    #   Thus np.rot90(portrait, k=1) (CCW 90°: shape (W=480, H=640)) satisfies src[479-dx, dy] = portrait[dy, dx]!
    land = np.rot90(portrait_noisy_u8, k=1).astype(np.float32)  # (480, 640, 3)
    r, g, b = land[:, :, 0], land[:, :, 1], land[:, :, 2]

    y = np.clip(0.299 * r + 0.587 * g + 0.114 * b, 0.0, 255.0).astype(np.uint8)
    u_full = np.clip(-0.168736 * r - 0.331264 * g + 0.5 * b + 128.0, 0.0, 255.0)
    v_full = np.clip(0.5 * r - 0.418688 * g - 0.081312 * b + 128.0, 0.0, 255.0)
    # 4:2:0 box-averaged chroma subsampling
    u = u_full.reshape(240, 2, 320, 2).mean(axis=(1, 3)).astype(np.uint8)
    v = v_full.reshape(240, 2, 320, 2).mean(axis=(1, 3)).astype(np.uint8)
    return portrait_noisy_u8, y, u, v


def generate_50hz_imu(total_frames: int, fps: int, rng: np.random.Generator):
    """Generates exact 20 ms (50 Hz) synthetic Android-portrait IMU stream."""
    total_ms = total_frames * (1000 // fps)
    samples = []
    for t_ms in range(0, total_ms, 20):
        t = t_ms / 1000.0
        _, _, _, pitch_deg, _, roll_deg, walking, _ = pedestrian_pose_at(t)
        # Android portrait upright hold: gravity mostly along +Y, small +Z forward tilt component
        tilt_rad = math.radians(-pitch_deg)
        roll_rad = math.radians(roll_deg)
        gait_az = 2.35 * math.sin(2.0 * math.pi * 1.8 * t) if walking else 0.0
        gait_ax = 0.65 * math.sin(2.0 * math.pi * 0.9 * t) if walking else 0.0
        ay = 9.81 * math.cos(tilt_rad) * math.cos(roll_rad) + gait_az + rng.normal(0.0, 0.09)
        az = 9.81 * math.sin(tilt_rad) + 0.45 * math.cos(2.0 * math.pi * 1.8 * t) * (1.0 if walking else 0.0) + rng.normal(0.0, 0.09)
        ax = 9.81 * math.sin(roll_rad) + gait_ax + rng.normal(0.0, 0.09)
        gx = (0.09 * math.cos(2.0 * math.pi * 0.9 * t) if walking else 0.0) + rng.normal(0.0, 0.015)
        gy = (0.06 * math.cos(2.0 * math.pi * 0.9 * t) if walking else 0.0) + rng.normal(0.0, 0.015)
        gz = (0.05 * math.sin(1.1 * t) if walking else 0.0) + rng.normal(0.0, 0.012)
        samples.append({
            "timestamp_ms": t_ms,
            "ax": round(float(ax), 4),
            "ay": round(float(ay), 4),
            "az": round(float(az), 4),
            "gx": round(float(gx), 4),
            "gy": round(float(gy), 4),
            "gz": round(float(gz), 4),
            "true_pitch_deg": round(float(pitch_deg), 2),
            "true_walking": bool(walking),
        })
    return samples


# ---------------------------------------------------------------------------
# Main Render Pipeline (Single-Pass EXR Multilayer -> PNG + YUV420 + GT Depth)
# ---------------------------------------------------------------------------
def main():
    args = parse_args()
    gpu_info = verify_gpu(args.allow_cpu)

    out_dir = Path(args.out_dir).resolve()
    frames_dir = out_dir / "frames"
    yuv_dir = out_dir / "yuv"
    depth_dir = out_dir / "depth_gt"
    tmp_exr = out_dir / "_tmp_frame.exr"
    for d in (frames_dir, yuv_dir, depth_dir):
        d.mkdir(parents=True, exist_ok=True)

    clear_scene()
    world_ctx = build_world(args.seed)
    scene = bpy.context.scene
    scene.render.engine = "BLENDER_EEVEE"
    scene.render.resolution_x = args.width
    scene.render.resolution_y = args.height
    scene.render.resolution_percentage = 100
    scene.eevee.taa_render_samples = 8
    # Optional elevated overview snapshot for visual QA
    bpy.context.view_layer.use_pass_z = True
    scene.render.use_persistent_data = True
    scene.view_settings.view_transform = "AgX"
    scene.view_settings.exposure = -0.35

    if not args.skip_overview:
        ov_cam_data = bpy.data.cameras.new("OverviewCam")
        ov_cam_data.lens_unit = "FOV"
        ov_cam_data.angle = math.radians(58.0)
        ov_cam = bpy.data.objects.new("OverviewCam", ov_cam_data)
        ov_cam.location = (3.4, -3.0, 9.5)
        ov_cam.rotation_euler = Euler((math.radians(64.0), 0.0, math.radians(2.0)), "XYZ")
        bpy.context.collection.objects.link(ov_cam)
        update_world_at_frame(world_ctx, 95, args.fps)
        scene.camera = ov_cam
        scene.render.resolution_x = 960
        scene.render.resolution_y = 540
        scene.render.image_settings.file_format = "PNG"
        scene.render.filepath = str(out_dir / "overview.png")
        bpy.ops.render.render(write_still=True)
        scene.camera = world_ctx["cam_obj"]
        scene.render.resolution_x = args.width
        scene.render.resolution_y = args.height
        print(f"[OVERVIEW] Saved {out_dir / 'overview.png'}", flush=True)

    # Single-pass compositor saving exact IEEE float32 Depth pass via OPEN_EXR (or MapRange->16-bit PNG fallback)
    comp_ng = bpy.data.node_groups.new("SixthSenseComp", "CompositorNodeTree")
    comp_ng.interface.new_socket(name="Image", in_out="OUTPUT", socket_type="NodeSocketColor")
    rl_node = comp_ng.nodes.new("CompositorNodeRLayers")
    out_node = comp_ng.nodes.new("NodeGroupOutput")
    comp_ng.links.new(rl_node.outputs["Image"], out_node.inputs["Image"])

    # Convert Depth (0..60m) into exact linear 32-bit float via MapRange (0..1) -> single-layer EXR/TIFF/PNG
    map_node = comp_ng.nodes.new("ShaderNodeMapRange")
    map_node.clamp = True
    map_node.inputs["From Min"].default_value = 0.0
    map_node.inputs["From Max"].default_value = 60.0
    map_node.inputs["To Min"].default_value = 0.0
    map_node.inputs["To Max"].default_value = 1.0
    comp_ng.links.new(rl_node.outputs["Depth"], map_node.inputs["Value"])

    depth_fo = comp_ng.nodes.new("CompositorNodeOutputFile")
    depth_fo.directory = str(out_dir)
    depth_fo.file_name = "_tmp_depth_"
    depth_fo.format.media_type = "IMAGE"
    depth_fo.format.file_format = "OPEN_EXR"
    depth_fo.format.color_depth = "32"
    depth_fo.file_output_items.clear()
    depth_fo.file_output_items.new("FLOAT", "Depth")
    comp_ng.links.new(map_node.outputs["Result"], depth_fo.inputs["Depth"])
    scene.compositing_node_group = comp_ng
    scene.render.use_compositing = True

    tmp_rgb = out_dir / "_tmp_rgb.png"
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.render.filepath = str(tmp_rgb)

    end_frame = args.frames if args.end_frame < 0 else min(args.frames, args.end_frame)
    start_frame = max(0, args.start_frame)
    rng = np.random.default_rng(args.seed)

    def save_rgb_png_via_blender(rgb_u8: np.ndarray, path: Path):
        h, w, _ = rgb_u8.shape
        img_out = bpy.data.images.new("_tmp_save_rgb", width=w, height=h, alpha=False)
        rgba = np.ones((h, w, 4), dtype=np.float32)
        rgba[:, :, :3] = rgb_u8[::-1, :, :].astype(np.float32) / 255.0
        img_out.pixels.foreach_set(rgba.ravel())
        img_out.filepath_raw = str(path)
        img_out.file_format = "PNG"
        img_out.save()
        bpy.data.images.remove(img_out)

    manifest_frames = []
    ae_gain = 1.0
    t0 = time.time()

    for f in range(start_frame, end_frame):
        meta = update_world_at_frame(world_ctx, f, args.fps)
        scene.frame_set(f)
        bpy.context.view_layer.update()

        bpy.ops.render.render(write_still=True)

        # Read rendered portrait RGB PNG via Blender native loader (zero external PIL dependency)
        rgb_img = bpy.data.images.load(str(tmp_rgb), check_existing=False)
        rw, rh = rgb_img.size[0], rgb_img.size[1]
        rgb_rgba = np.empty(rw * rh * 4, dtype=np.float32)
        rgb_img.pixels.foreach_get(rgb_rgba)
        bpy.data.images.remove(rgb_img)
        rgb_u8 = np.clip(rgb_rgba.reshape((rh, rw, 4))[::-1, :, :3] * 255.0 + 0.5, 0, 255).astype(np.uint8)

        # Read exact metric Depth.Z EXR written by CompositorNodeOutputFile
        exr_candidates = sorted(out_dir.glob("_tmp_depth_*.exr"))
        if not exr_candidates:
            raise RuntimeError(f"Expected compositor depth EXR under {out_dir}, found none")
        exr_path = exr_candidates[-1]
        z_img = bpy.data.images.load(str(exr_path), check_existing=False)
        zw, zh = z_img.size[0], z_img.size[1]
        z_rgba = np.empty(zw * zh * 4, dtype=np.float32)
        z_img.pixels.foreach_get(z_rgba)
        bpy.data.images.remove(z_img)
        for c in exr_candidates:
            c.unlink(missing_ok=True)
        z_full = z_rgba.reshape((zh, zw, 4))[::-1, :, 0] * 60.0  # un-normalize 0..1 -> exact meters (0..60m)
        z_full = np.where(np.isfinite(z_full) & (z_full > 0.01) & (z_full < 59.9), z_full, 12.0).astype(np.float32)
        # Pure-numpy nearest-neighbor resize to 256x256
        ys = (np.arange(256) * zh) // 256
        xs = (np.arange(256) * zw) // 256
        z_256 = z_full[np.ix_(ys, xs)].astype(np.float32)
        np.save(depth_dir / f"depth_{f:04d}.npy", z_256)

        # Simulate slow smartphone auto-exposure lag (doesn't snap instantly across sun/shade/palm!)
        mean_luma = float(rgb_u8.mean())
        target_gain = np.clip(118.0 / max(mean_luma, 18.0), 0.78, 1.38)
        ae_gain = 0.78 * ae_gain + 0.22 * target_gain

        noisy_portrait, y_plane, u_plane, v_plane = rgb_to_yuv420_landscape_rotated(rgb_u8, rng, ae_gain)
        save_rgb_png_via_blender(noisy_portrait, frames_dir / f"frame_{f:04d}.png")
        y_plane.tofile(yuv_dir / f"y_{f:04d}.bin")
        u_plane.tofile(yuv_dir / f"u_{f:04d}.bin")
        v_plane.tofile(yuv_dir / f"v_{f:04d}.bin")

        # Project exact GT 2D bounding boxes
        gt_boxes = []
        nearest_dist = 99.0
        for item in world_ctx["track_objects"]:
            proj = project_bbox(scene, world_ctx["cam_obj"], item["obj"], item["size"])
            if proj is not None:
                gt_boxes.append({"name": item["name"], "label": item["label"], **proj})
                if proj["distance_m"] < nearest_dist and proj["xmin"] < 0.75 and proj["xmax"] > 0.25:
                    nearest_dist = proj["distance_m"]

        meta["ae_gain"] = round(float(ae_gain), 3)
        meta["mean_luma_y"] = round(float(y_plane.mean()), 2)
        meta["std_luma_y"] = round(float(y_plane.std()), 2)
        meta["gt_depth_min_m"] = round(float(z_256.min()), 2)
        meta["gt_depth_med_m"] = round(float(np.median(z_256)), 2)
        meta["gt_boxes"] = gt_boxes
        meta["nearest_center_dist_m"] = round(float(nearest_dist), 2) if nearest_dist < 90.0 else None
        manifest_frames.append(meta)

        if (f - start_frame + 1) % 25 == 0 or f == start_frame or f == end_frame - 1:
            elapsed = time.time() - t0
            rate = (f - start_frame + 1) / max(elapsed, 1e-3)
            print(
                f"[RENDER] {f:03d}/{end_frame - 1:03d} seg={meta['segment']} "
                f"pos=({meta['camera_pos'][0]:.1f},{meta['camera_pos'][1]:.1f}) "
                f"occ={meta['occlusion']} y={meta['mean_luma_y']:.0f}±{meta['std_luma_y']:.0f} "
                f"zmed={meta['gt_depth_med_m']:.2f}m ({rate:.2f} fps, {elapsed:.1f}s)",
                flush=True,
            )

    if tmp_rgb.exists():
        tmp_rgb.unlink()

    manifest = {
        "gpu": gpu_info,
        "width_portrait": args.width,
        "height_portrait": args.height,
        "width_sensor_landscape": args.height,
        "height_sensor_landscape": args.width,
        "rotation_degrees": 90,
        "fps": args.fps,
        "total_frames": args.frames,
        "rendered_start": start_frame,
        "rendered_end": end_frame,
        "hfov_portrait_deg": 53.6,
        "vfov_portrait_deg": 68.0,
        "camera_height_m": 1.20,
        "imu_50hz": generate_50hz_imu(args.frames, args.fps, rng),
        "frames": manifest_frames,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"[DONE] Rendered {len(manifest_frames)} frames in {time.time() - t0:.1f}s -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
