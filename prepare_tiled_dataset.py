import os
import glob
import math
import json
import random
import argparse
import cv2
import numpy as np

# ==============================================================================
# VOCABULARY & CONSTANTS (MATCHING train_cadNet.py)
# ==============================================================================
CMD_TOKENS = {"<PAD>": 0, "<BOS>": 1, "<EOS>": 2, "<LINE>": 3, "<ARC>": 4, "<CIRCLE>": 5}
LAYER_TOKENS = {"<CUT_030>": 6, "<NORM_009>": 7, "<THIN_005>": 8}
COORD_OFFSET = 10
GRID_SIZE = 512
MAX_SEQ_LEN = 512
MAX_PRIMITIVES = (MAX_SEQ_LEN - 2) // 8  # 63 primitives max


def encode_primitives_to_tokens(primitives):
    """
    Encodes a list of (cmd_str, layer_str, [x1, y1, x2, y2, x3, y3]) into a flat
    token sequence of length <= MAX_SEQ_LEN starting with <BOS> and ending with <EOS>.
    """
    # Sort top-to-bottom, left-to-right for deterministic autoregressive ordering
    primitives = sorted(
        primitives,
        key=lambda p: (
            int(min(p[2][1], p[2][3]) // 16),
            int(min(p[2][0], p[2][2]) // 16),
            CMD_TOKENS[p[0]],
        ),
    )[:MAX_PRIMITIVES]

    tokens = [CMD_TOKENS["<BOS>"]]
    for cmd_str, layer_str, coords in primitives:
        tokens.append(CMD_TOKENS[cmd_str])
        tokens.append(LAYER_TOKENS[layer_str])
        for c in coords:
            q = int(np.clip(round(c), 0, GRID_SIZE - 1)) + COORD_OFFSET
            tokens.append(q)
    tokens.append(CMD_TOKENS["<EOS>"])
    return tokens


# ==============================================================================
# PART 1: REAL FLOORPLANCAD MULTI-SCALE TILE EXTRACTOR (256x256 / 384x384 -> 512x512)
# ==============================================================================
def estimate_stroke_layer(gray_crop, p1, p2):
    """
    Samples perpendicular intensity & darkness along the segment to classify ISO pen weight:
      - Thick dark walls -> <CUT_030>
      - Medium partition walls / fixtures -> <NORM_009>
      - Thin/faint axes, dimensions, swings -> <THIN_005>
    """
    x1, y1 = p1
    x2, y2 = p2
    length = math.hypot(x2 - x1, y2 - y1)
    if length < 1e-3:
        return "<NORM_009>"

    nx = -(y2 - y1) / length
    ny = (x2 - x1) / length
    h, w = gray_crop.shape

    n_samples = min(max(int(length // 2), 6), 30)
    widths = []
    min_intensities = []

    for t in np.linspace(0.1, 0.9, n_samples):
        cx = x1 + t * (x2 - x1)
        cy = y1 + t * (y2 - y1)
        dark_count = 0
        local_min = 255
        for off in range(-4, 5):
            sx = int(round(cx + off * nx))
            sy = int(round(cy + off * ny))
            if 0 <= sx < w and 0 <= sy < h:
                val = int(gray_crop[sy, sx])
                if val < local_min:
                    local_min = val
                if val < 200:
                    dark_count += 1
        widths.append(dark_count)
        min_intensities.append(local_min)

    med_width = float(np.median(widths)) if widths else 1.0
    med_darkness = float(np.median(min_intensities)) if min_intensities else 128.0

    if med_width >= 3.2 and med_darkness < 110:
        return "<CUT_030>"
    elif med_width <= 1.4 or med_darkness > 155:
        return "<THIN_005>"
    return "<NORM_009>"


def merge_collinear_segments(segments, angle_tol_deg=2.0, gap_tol=8.0, perp_tol=3.0):
    """Merges fragmented Hough segments lying on the same architectural wall/axis."""
    if not segments:
        return []

    used = [False] * len(segments)
    merged = []

    for i in range(len(segments)):
        if used[i]:
            continue
        x1, y1, x2, y2 = segments[i]
        used[i] = True
        ang_i = math.degrees(math.atan2(y2 - y1, x2 - x1)) % 180.0

        changed = True
        while changed:
            changed = False
            dx, dy = x2 - x1, y2 - y1
            length = max(math.hypot(dx, dy), 1e-6)
            ux, uy = dx / length, dy / length
            nx, ny = -uy, ux

            for j in range(len(segments)):
                if used[j]:
                    continue
                ax1, ay1, ax2, ay2 = segments[j]
                ang_j = math.degrees(math.atan2(ay2 - ay1, ax2 - ax1)) % 180.0
                diff_ang = min(abs(ang_i - ang_j), 180.0 - abs(ang_i - ang_j))
                if diff_ang > angle_tol_deg:
                    continue

                # Perpendicular distance to line i
                d_perp1 = abs((ax1 - x1) * nx + (ay1 - y1) * ny)
                d_perp2 = abs((ax2 - x1) * nx + (ay2 - y1) * ny)
                if max(d_perp1, d_perp2) > perp_tol:
                    continue

                # Longitudinal projections onto line i
                p_a1 = (ax1 - x1) * ux + (ay1 - y1) * uy
                p_a2 = (ax2 - x1) * ux + (ay2 - y1) * uy
                min_a, max_a = min(p_a1, p_a2), max(p_a1, p_a2)

                if max_a >= -gap_tol and min_a <= length + gap_tol:
                    new_min = min(0.0, min_a)
                    new_max = max(length, max_a)
                    x1, y1 = x1 + new_min * ux, y1 + new_min * uy
                    x2, y2 = x1 + (new_max - new_min) * ux, y1 + (new_max - new_min) * uy
                    used[j] = True
                    changed = True

        merged.append((x1, y1, x2, y2))
    return merged


def extract_primitives_from_real_tile(tile_bgr, min_line_len=16.0):
    """
    Extracts clean structural primitives (ignoring tiny text/furniture clutter < 16 px)
    from a zoomed-in real FloorPlanCAD tile (already resized to 512x512).
    """
    gray = cv2.cvtColor(tile_bgr, cv2.COLOR_BGR2GRAY)
    if np.mean(gray) < 127:
        gray = 255 - gray

    # Suppress tiny text characters via slight morphological opening on binary ink
    ink = (gray < 215).astype(np.uint8) * 255
    # Keep strokes that are part of continuous structures
    edges = cv2.Canny(gray, 50, 150, apertureSize=3)

    raw_lines = cv2.HoughLinesP(
        edges,
        rho=1.0,
        theta=np.pi / 180.0,
        threshold=28,
        minLineLength=int(min_line_len),
        maxLineGap=6,
    )

    segs = []
    if raw_lines is not None:
        for l in raw_lines[:, 0]:
            x1, y1, x2, y2 = float(l[0]), float(l[1]), float(l[2]), float(l[3])
            if math.hypot(x2 - x1, y2 - y1) >= min_line_len:
                # Snap near-orthogonal lines within 1.5 deg
                if abs(y2 - y1) <= 2.0 and abs(x2 - x1) > 15.0:
                    ym = 0.5 * (y1 + y2)
                    y1 = y2 = ym
                elif abs(x2 - x1) <= 2.0 and abs(y2 - y1) > 15.0:
                    xm = 0.5 * (x1 + x2)
                    x1 = x2 = xm
                segs.append((x1, y1, x2, y2))

    merged_segs = merge_collinear_segments(segs)
    primitives = []

    for x1, y1, x2, y2 in merged_segs:
        if math.hypot(x2 - x1, y2 - y1) < min_line_len:
            continue
        layer = estimate_stroke_layer(gray, (x1, y1), (x2, y2))
        primitives.append(("<LINE>", layer, [x1, y1, x2, y2, 0.0, 0.0]))

    # Detect structural circles (columns / axis bubbles)
    blurred = cv2.GaussianBlur(gray, (5, 5), 1.2)
    circles = cv2.HoughCircles(
        blurred,
        cv2.HOUGH_GRADIENT,
        dp=1.2,
        minDist=28,
        param1=100,
        param2=28,
        minRadius=8,
        maxRadius=55,
    )
    if circles is not None:
        for c in circles[0, :6]:
            cx, cy, r = float(c[0]), float(c[1]), float(c[2])
            if 8 <= cx - r and cx + r < GRID_SIZE - 8 and 8 <= cy - r and cy + r < GRID_SIZE - 8:
                # Verify ink around perimeter
                angs = np.linspace(0, 2 * math.pi, 24, endpoint=False)
                hits = sum(
                    1
                    for a in angs
                    if ink[int(round(cy + r * math.sin(a))), int(round(cx + r * math.cos(a)))] > 0
                )
                if hits / 24.0 >= 0.55:
                    layer = estimate_stroke_layer(gray, (cx + r, cy), (cx + r, cy + 4))
                    primitives.append(("<CIRCLE>", layer, [cx, cy, cx + r, cy, 0.0, 0.0]))

    return primitives


def generate_real_floorplancad_tiles(raw_dirs, num_samples):
    """Samples multi-scale zoomed tiles (256x256, 320x320, 384x384) from real FloorPlanCAD images."""
    img_paths = []
    for d in raw_dirs:
        if os.path.exists(d):
            img_paths.extend(glob.glob(os.path.join(d, "**", "*.png"), recursive=True))
            img_paths.extend(glob.glob(os.path.join(d, "**", "*.jpg"), recursive=True))
    img_paths = sorted(set(img_paths))

    if not img_paths:
        print("[WARN] Nie znaleziono surowych obrazów FloorPlanCAD — wygeneruję więcej próbek wieloskalowych.")
        return []

    print(f"[REAL DATA] Znaleziono {len(img_paths)} źródeł FloorPlanCAD. Ekstrakcja {num_samples} kafelków...")
    generated = []
    attempts = 0
    max_attempts = num_samples * 8

    while len(generated) < num_samples and attempts < max_attempts:
        attempts += 1
        src_path = random.choice(img_paths)
        img = cv2.imread(src_path)
        if img is None:
            continue

        h, w = img.shape[:2]
        crop_size = random.choice([256, 320, 384, min(h, w)])
        crop_size = min(crop_size, h, w)
        if crop_size < 128:
            continue

        x0 = random.randint(0, max(0, w - crop_size))
        y0 = random.randint(0, max(0, h - crop_size))
        crop = img[y0 : y0 + crop_size, x0 : x0 + crop_size]
        tile_512 = cv2.resize(crop, (GRID_SIZE, GRID_SIZE), interpolation=cv2.INTER_AREA)

        # Skip nearly empty margins
        gray = cv2.cvtColor(tile_512, cv2.COLOR_BGR2GRAY)
        ink_ratio = float(np.mean(gray < 225))
        if not (0.015 <= ink_ratio <= 0.35):
            continue

        prims = extract_primitives_from_real_tile(tile_512, min_line_len=16.0)
        if 4 <= len(prims) <= MAX_PRIMITIVES:
            generated.append((tile_512, prims, "fpcad_tile"))

    return generated


# ==============================================================================
# PART 2: MULTI-SCALE SYNTHETIC CAD GENERATOR (FULL PLANS + ZOOMED DETAILS)
# ==============================================================================
def draw_iso_primitive(canvas, cmd, layer, coords):
    if layer == "<CUT_030>":
        color, thick = (15, 15, 15), 4
    elif layer == "<NORM_009>":
        color, thick = (45, 45, 45), 2
    else:  # <THIN_005>
        color, thick = (135, 135, 135), 1

    if cmd == "<LINE>":
        x1, y1, x2, y2 = [int(round(v)) for v in coords[:4]]
        cv2.line(canvas, (x1, y1), (x2, y2), color, thickness=thick, lineType=cv2.LINE_AA)
    elif cmd == "<CIRCLE>":
        cx, cy, px, py = [int(round(v)) for v in coords[:4]]
        r = max(1, int(round(math.hypot(px - cx, py - cy))))
        cv2.circle(canvas, (cx, cy), r, color, thickness=thick, lineType=cv2.LINE_AA)
    elif cmd == "<ARC>":
        x1, y1, xm, ym, x2, y2 = coords
        # Reconstruct circle through 3 points for crisp rendering
        d = 2.0 * (x1 * (y2 - ym) + x2 * (ym - y1) + xm * (y1 - y2))
        if abs(d) > 1e-4:
            ux = ((x1**2 + y1**2) * (y2 - ym) + (x2**2 + y2**2) * (ym - y1) + (xm**2 + ym**2) * (y1 - y2)) / d
            uy = ((x1**2 + y1**2) * (xm - x2) + (x2**2 + y2**2) * (x1 - xm) + (xm**2 + ym**2) * (x2 - x1)) / d
            r = math.hypot(x1 - ux, y1 - uy)
            a1 = math.degrees(math.atan2(y1 - uy, x1 - ux)) % 360.0
            a2 = math.degrees(math.atan2(y2 - uy, x2 - ux)) % 360.0
            am = math.degrees(math.atan2(ym - uy, xm - ux)) % 360.0
            span = (a2 - a1) % 360.0
            if not ((am - a1) % 360.0 <= span):
                a1, a2 = a2, a1
                span = (a2 - a1) % 360.0
            angs = np.radians(np.linspace(a1, a1 + span, 24))
            pts = np.column_stack([ux + r * np.cos(angs), uy + r * np.sin(angs)]).astype(np.int32)
            cv2.polylines(canvas, [pts.reshape((-1, 1, 2))], False, color, thickness=thick, lineType=cv2.LINE_AA)


def add_door_to_primitives(prims, hx, hy, leaf_len, orientation="right_up"):
    """Adds door leaf (<NORM_009>) + 90-deg swing arc (<THIN_005>)."""
    if orientation == "right_up":
        tx, ty = hx, hy - leaf_len
        ex, ey = hx + leaf_len, hy
        mx = hx + leaf_len * math.cos(math.radians(45))
        my = hy - leaf_len * math.sin(math.radians(45))
    elif orientation == "left_up":
        tx, ty = hx, hy - leaf_len
        ex, ey = hx - leaf_len, hy
        mx = hx - leaf_len * math.cos(math.radians(45))
        my = hy - leaf_len * math.sin(math.radians(45))
    elif orientation == "right_down":
        tx, ty = hx, hy + leaf_len
        ex, ey = hx + leaf_len, hy
        mx = hx + leaf_len * math.cos(math.radians(45))
        my = hy + leaf_len * math.sin(math.radians(45))
    else:  # left_down
        tx, ty = hx, hy + leaf_len
        ex, ey = hx - leaf_len, hy
        mx = hx - leaf_len * math.cos(math.radians(45))
        my = hy + leaf_len * math.sin(math.radians(45))

    prims.append(("<LINE>", "<NORM_009>", [hx, hy, tx, ty, 0.0, 0.0]))
    prims.append(("<ARC>", "<THIN_005>", [tx, ty, mx, my, ex, ey]))


def generate_synthetic_sample(mode="full"):
    """
    Generates synthetic architectural CAD drawings in 3 distinct scale modes:
      - 'full': complete floorplan with load-bearing perimeter, partitions, doors, stairs, axes, columns
      - 'corner_detail': zoomed-in wall junction / doorway / angled leader + callout bubble
      - 'sparse_tile': zoomed-in tile with just 1-2 walls and axes (prevents hallucinating stairs on empty crops!)
    """
    prims = []

    if mode == "sparse_tile":
        # Teaches the network NOT to hallucinate stairs/rooms when a tile only shows 1-2 walls!
        if random.random() < 0.65:
            # Horizontal or vertical double load-bearing wall
            if random.random() < 0.5:
                y = random.randint(120, 380)
                t = random.randint(14, 24)
                x_start = random.choice([0, random.randint(40, 140)])
                x_end = random.choice([511, random.randint(360, 480)])
                prims.append(("<LINE>", "<CUT_030>", [x_start, y, x_end, y, 0.0, 0.0]))
                prims.append(("<LINE>", "<CUT_030>", [x_start, y + t, x_end, y + t, 0.0, 0.0]))
                if random.random() < 0.5:
                    prims.append(("<LINE>", "<THIN_005>", [0, y + t / 2.0, 511, y + t / 2.0, 0.0, 0.0]))
            else:
                x = random.randint(120, 380)
                t = random.randint(14, 24)
                y_start = random.choice([0, random.randint(40, 140)])
                y_end = random.choice([511, random.randint(360, 480)])
                prims.append(("<LINE>", "<CUT_030>", [x, y_start, x, y_end, 0.0, 0.0]))
                prims.append(("<LINE>", "<CUT_030>", [x + t, y_start, x + t, y_end, 0.0, 0.0]))
                if random.random() < 0.5:
                    prims.append(("<LINE>", "<THIN_005>", [x + t / 2.0, 0, x + t / 2.0, 511, 0.0, 0.0]))
        else:
            # Single partition wall + optional door
            x = random.randint(140, 360)
            prims.append(("<LINE>", "<NORM_009>", [x, 40, x, 240, 0.0, 0.0]))
            prims.append(("<LINE>", "<NORM_009>", [x, 310, x, 480, 0.0, 0.0]))
            add_door_to_primitives(prims, x, 310, leaf_len=65, orientation=random.choice(["right_up", "left_up"]))

    elif mode == "corner_detail":
        # Zoomed-in T-junction or L-corner + angled callout leader + circle + stairs
        cx, cy = random.randint(180, 320), random.randint(180, 320)
        t = random.randint(16, 24)
        # Outer L-corner load-bearing wall
        prims.extend([
            ("<LINE>", "<CUT_030>", [60, cy, 460, cy, 0.0, 0.0]),
            ("<LINE>", "<CUT_030>", [60, cy + t, cx, cy + t, 0.0, 0.0]),
            ("<LINE>", "<CUT_030>", [cx + t, cy + t, 460, cy + t, 0.0, 0.0]),
            ("<LINE>", "<CUT_030>", [cx, cy + t, cx, 470, 0.0, 0.0]),
            ("<LINE>", "<CUT_030>", [cx + t, cy + t, cx + t, 470, 0.0, 0.0]),
        ])
        # Diagonal callout leader + circle bubble (teaches non-orthogonal lines!)
        lx1, ly1 = cx + 40, cy - 20
        lx2, ly2 = lx1 + 70, ly1 - 70
        lx3 = lx2 + 60
        prims.append(("<LINE>", "<NORM_009>", [lx1, ly1, lx2, ly2, 0.0, 0.0]))
        prims.append(("<LINE>", "<NORM_009>", [lx2, ly2, lx3, ly2, 0.0, 0.0]))
        prims.append(("<CIRCLE>", "<NORM_009>", [lx3 + 22, ly2, lx3 + 44, ly2, 0.0, 0.0]))
        # Doorway in partition
        add_door_to_primitives(prims, cx + 110, cy + t + 80, leaf_len=55, orientation=random.choice(["right_down", "left_down"]))

    else:
        # Full floorplan (similar to IDX 3500, with richer variety)
        x0, y0 = random.randint(75, 115), random.randint(75, 115)
        x1, y1 = random.randint(395, 445), random.randint(395, 445)
        t = random.randint(12, 18)

        # Outer & inner CUT_030 walls
        prims.extend([
            ("<LINE>", "<CUT_030>", [x0, y0, x1, y0, 0.0, 0.0]),
            ("<LINE>", "<CUT_030>", [x1, y0, x1, y1, 0.0, 0.0]),
            ("<LINE>", "<CUT_030>", [x1, y1, x0, y1, 0.0, 0.0]),
            ("<LINE>", "<CUT_030>", [x0, y1, x0, y0, 0.0, 0.0]),
            ("<LINE>", "<CUT_030>", [x0 + t, y0 + t, x1 - t, y0 + t, 0.0, 0.0]),
            ("<LINE>", "<CUT_030>", [x1 - t, y0 + t, x1 - t, y1 - t, 0.0, 0.0]),
            ("<LINE>", "<CUT_030>", [x1 - t, y1 - t, x0 + t, y1 - t, 0.0, 0.0]),
            ("<LINE>", "<CUT_030>", [x0 + t, y1 - t, x0 + t, y0 + t, 0.0, 0.0]),
        ])

        # Structural grid axes + bubbles
        vx_axes = sorted(random.sample(range(x0 - 25, x1 + 25, 25), k=random.randint(3, 4)))
        hy_axes = sorted(random.sample(range(y0 - 25, y1 + 25, 25), k=random.randint(3, 4)))
        for ax in vx_axes:
            prims.append(("<LINE>", "<THIN_005>", [ax, 42, ax, 485, 0.0, 0.0]))
            prims.append(("<CIRCLE>", "<THIN_005>", [ax, 30, ax + 11, 30, 0.0, 0.0]))
        for ay in hy_axes:
            prims.append(("<LINE>", "<THIN_005>", [42, ay, 485, ay, 0.0, 0.0]))
            prims.append(("<CIRCLE>", "<THIN_005>", [30, ay, 41, ay, 0.0, 0.0]))

        # Interior partitions + door
        split_x = random.randint(x0 + 95, x1 - 95)
        split_y = random.randint(y0 + 130, y1 - 80)
        door_w = random.randint(34, 46)
        prims.append(("<LINE>", "<NORM_009>", [split_x, y0 + t, split_x, split_y - door_w, 0.0, 0.0]))
        prims.append(("<LINE>", "<NORM_009>", [split_x, split_y, split_x, y1 - t, 0.0, 0.0]))
        prims.append(("<LINE>", "<NORM_009>", [x0 + t, split_y, split_x + 45, split_y, 0.0, 0.0]))
        add_door_to_primitives(prims, split_x, split_y, leaf_len=door_w, orientation=random.choice(["right_up", "left_up"]))

        # Stairs block
        sx0, sy0 = x0 + t + 25, y0 + t + 28
        sw, sh = 55, 64
        prims.extend([
            ("<LINE>", "<NORM_009>", [sx0, sy0, sx0 + sw, sy0, 0.0, 0.0]),
            ("<LINE>", "<NORM_009>", [sx0, sy0 + sh, sx0 + sw, sy0 + sh, 0.0, 0.0]),
            ("<LINE>", "<NORM_009>", [sx0, sy0, sx0, sy0 + sh, 0.0, 0.0]),
            ("<LINE>", "<NORM_009>", [sx0 + sw, sy0, sx0 + sw, sy0 + sh, 0.0, 0.0]),
        ])
        for step_y in range(sy0 + 8, sy0 + sh, 8):
            prims.append(("<LINE>", "<NORM_009>", [sx0, step_y, sx0 + sw, step_y, 0.0, 0.0]))

        # Circular column
        col_x_min = split_x + 42
        col_x_max = x1 - t - 32
        col_y_min = y0 + t + 45
        col_y_max = split_y - 38

        if col_x_min <= col_x_max and col_y_min <= col_y_max:
            col_x = random.randint(col_x_min, col_x_max)
            col_y = random.randint(col_y_min, col_y_max)
            col_r = random.randint(15, 24)
            prims.append(("<CIRCLE>", "<NORM_009>", [col_x, col_y, col_x + col_r, col_y, 0.0, 0.0]))

    canvas = np.ones((GRID_SIZE, GRID_SIZE, 3), dtype=np.uint8) * 255
    for cmd, layer, coords in prims:
        draw_iso_primitive(canvas, cmd, layer, coords)

    # Optional scan/print noise augmentation (25% of samples)
    if random.random() < 0.25:
        noise = np.random.normal(0, 4.5, canvas.shape).astype(np.int16)
        canvas = np.clip(canvas.astype(np.int16) + noise, 0, 255).astype(np.uint8)

    return canvas, prims


# ==============================================================================
# MAIN BUILDER: SAVES UNIFIED DATASET FOR FINE-TUNING V2
# ==============================================================================
def build_v2_dataset(out_dir="cad_seq_dataset_v2", total_samples=4500, real_ratio=0.55):
    img_dir = os.path.join(out_dir, "images")
    seq_dir = os.path.join(out_dir, "sequences")
    os.makedirs(img_dir, exist_ok=True)
    os.makedirs(seq_dir, exist_ok=True)

    n_real_target = int(total_samples * real_ratio)
    real_dirs = [
        "data/raw_cad_dataset/hf_floorplancad",
        "data/raw_cad_dataset",
        "cad_seq_dataset/images",
    ]
    real_samples = generate_real_floorplancad_tiles(real_dirs, n_real_target)

    n_synth = total_samples - len(real_samples)
    print(f"[SYNTH DATA] Generowanie {n_synth} próbek wieloskalowych (full + corner_detail + sparse_tile)...")
    synth_samples = []
    for i in range(n_synth):
        r = random.random()
        if r < 0.45:
            mode = "full"
        elif r < 0.75:
            mode = "corner_detail"
        else:
            mode = "sparse_tile"
        img, prims = generate_synthetic_sample(mode=mode)
        synth_samples.append((img, prims, f"synth_{mode}"))

    all_items = real_samples + synth_samples
    random.shuffle(all_items)

    manifest = []
    for idx, (img, prims, tag) in enumerate(all_items):
        tokens = encode_primitives_to_tokens(prims)
        stem = f"{tag}_{idx:05d}"
        img_path = os.path.join(img_dir, f"{stem}.png")
        seq_path = os.path.join(seq_dir, f"{stem}.npy")

        cv2.imwrite(img_path, img)
        np.save(seq_path, np.array(tokens, dtype=np.int64))
        manifest.append({"id": stem, "tag": tag, "num_prims": len(prims), "seq_len": len(tokens)})

    with open(os.path.join(out_dir, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    print(f"[SUCCESS] Zbudowano zbiór treningowy v2 w '{out_dir}':")
    print(f" -> Kafelki rzeczywiste FloorPlanCAD: {len(real_samples)}")
    print(f" -> Próbki syntetyczne wieloskalowe: {len(synth_samples)}")
    print(f" -> Łącznie próbek: {len(all_items)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generator wieloskalowego zbioru treningowego v2 (Real Tiles + Synthetic)")
    parser.add_argument("--out-dir", default="cad_seq_dataset_v2", help="Katalog wyjściowy zbioru v2")
    parser.add_argument("--samples", type=int, default=4500, help="Łączna liczba próbek treningowych")
    parser.add_argument("--real-ratio", type=float, default=0.55, help="Udział rzeczywistych kafelków FloorPlanCAD (0.0-1.0)")
    args = parser.parse_args()

    random.seed(42)
    np.random.seed(42)
    build_v2_dataset(out_dir=args.out_dir, total_samples=args.samples, real_ratio=args.real_ratio)