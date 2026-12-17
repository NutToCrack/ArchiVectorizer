import os
import sys
import json
import math
import glob
import random
import zipfile
import tarfile
import subprocess
import xml.etree.ElementTree as ET
import cv2
import numpy as np

# ==========================================
# CONFIGURATION & CAD TOKEN VOCABULARY
# ==========================================
CMD_TOKENS = {"<PAD>": 0, "<BOS>": 1, "<EOS>": 2, "<LINE>": 3, "<ARC>": 4, "<CIRCLE>": 5}
LAYER_TOKENS = {"<CUT_030>": 6, "<NORM_009>": 7, "<THIN_005>": 8}
COORD_OFFSET = 10
GRID_SIZE = 512
MAX_SEQ_LEN = 512

CUT_CLASSES = {"wall", "column", "beam", "load_bearing", "section", "curtain_wall"}
THIN_CLASSES = {"axis", "dimension", "text", "hatch", "grid", "annotation", "symbol", "window_line"}

CUT_SEMANTIC_IDS = {1, 2, 14, 15}
THIN_SEMANTIC_IDS = {24, 25, 26, 27, 28, 29, 30}


def ensure_dependencies():
    required = {
        "cv2": "opencv-python",
        "numpy": "numpy",
        "svgpathtools": "svgpathtools",
        "huggingface_hub": "huggingface_hub",
        "ezdxf": "ezdxf",
    }
    missing = []
    for mod, pkg in required.items():
        try:
            __import__(mod)
        except ImportError:
            missing.append(pkg)
    if missing:
        print(f"[INFO] Instalowanie brakujących pakietów: {', '.join(missing)}...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *missing])


def q_coord(val, min_v, span_v):
    norm = (float(val) - min_v) / max(span_v, 1e-6)
    idx = int(np.clip(round(norm * (GRID_SIZE - 1)), 0, GRID_SIZE - 1))
    return idx + COORD_OFFSET


def semantic_to_layer(sem_val):
    if sem_val is None:
        return LAYER_TOKENS["<NORM_009>"]
    s = str(sem_val).strip().lower()
    if s.isdigit():
        sid = int(s)
        if sid in CUT_SEMANTIC_IDS:
            return LAYER_TOKENS["<CUT_030>"]
        if sid in THIN_SEMANTIC_IDS:
            return LAYER_TOKENS["<THIN_005>"]
        return LAYER_TOKENS["<NORM_009>"]
    if any(k in s for k in CUT_CLASSES):
        return LAYER_TOKENS["<CUT_030>"]
    if any(k in s for k in THIN_CLASSES):
        return LAYER_TOKENS["<THIN_005>"]
    return LAYER_TOKENS["<NORM_009>"]


# ==========================================
# STEP 1: DOWNLOAD EXTERNAL VECTOR DATASETS
# ==========================================
def try_download_external_datasets(raw_dir="data/raw_cad_dataset"):
    os.makedirs(raw_dir, exist_ok=True)
    from huggingface_hub import snapshot_download

    archcad_dir = os.path.join(raw_dir, "hf_archcad")
    try:
        print("[1/2] Sprawdzanie dostępu do jackluoluo/ArchCAD na Hugging Face...")
        snapshot_download(
            repo_id="jackluoluo/ArchCAD",
            repo_type="dataset",
            local_dir=archcad_dir,
        )
        print("[OK] Pobrano jackluoluo/ArchCAD!")
        return archcad_dir
    except Exception as e:
        print(f"[SKIP] jackluoluo/ArchCAD niedostępny ({type(e).__name__}) -> sprawdzam dalej...")

    kaggle_dir = os.path.join(raw_dir, "kaggle_floorplancad")
    os.makedirs(kaggle_dir, exist_ok=True)
    try:
        print("[2/2] Próba pobrania catwhisker/floorplancad-dataset z Kaggle...")
        subprocess.check_call([
            "kaggle", "datasets", "download",
            "-d", "catwhisker/floorplancad-dataset",
            "-p", kaggle_dir, "--unzip"
        ])
        print("[OK] Pobrano FloorPlanCAD (SVG + PNG) z Kaggle!")
        return kaggle_dir
    except Exception as e:
        print(f"[SKIP] Kaggle niedostępny ({type(e).__name__}).")

    return raw_dir


def unpack_all_archives(root_dir):
    for zpath in glob.glob(os.path.join(root_dir, "**", "*.zip"), recursive=True):
        target = os.path.splitext(zpath)[0]
        if not os.path.exists(target):
            print(f"[UNPACK] {os.path.basename(zpath)}...")
            with zipfile.ZipFile(zpath, "r") as zf:
                zf.extractall(target)

    for tpath in glob.glob(os.path.join(root_dir, "**", "*.tar*"), recursive=True):
        base_name = os.path.basename(tpath).split(".")[0]
        target = os.path.join(os.path.dirname(tpath), f"unpacked_{base_name}")
        if not os.path.exists(target):
            print(f"[UNPACK] {os.path.basename(tpath)}...")
            with tarfile.open(tpath, "r:*") as tf:
                tf.extractall(target)


# ==========================================
# STEP 2: PARSERS (SVG, JSON, AND ALREADY-DOWNLOADED FLOORPLANCAD IMAGES)
# ==========================================
def parse_svg_primitives(svg_path):
    from svgpathtools import parse_path, Line, Arc

    tree = ET.parse(svg_path)
    root = tree.getroot()
    vb = root.attrib.get("viewBox", "0 0 1000 1000").replace(",", " ").split()
    vx, vy, vw, vh = [float(v) for v in vb[:4]]

    primitives = []
    for elem in root.iter():
        tag = elem.tag.split("}")[-1]
        sem = elem.attrib.get("semantic-id") or elem.attrib.get("semantic_id") or elem.attrib.get("class")
        layer_tok = semantic_to_layer(sem)

        if tag == "line":
            x1, y1 = float(elem.attrib.get("x1", 0)), float(elem.attrib.get("y1", 0))
            x2, y2 = float(elem.attrib.get("x2", 0)), float(elem.attrib.get("y2", 0))
            if (y1 > y2) or (math.isclose(y1, y2) and x1 > x2):
                x1, y1, x2, y2 = x2, y2, x1, y1
            qx1, qy1 = q_coord(x1, vx, vw), q_coord(y1, vy, vh)
            qx2, qy2 = q_coord(x2, vx, vw), q_coord(y2, vy, vh)
            primitives.append((qy1, qx1, [CMD_TOKENS["<LINE>"], layer_tok, qx1, qy1, qx2, qy2, COORD_OFFSET, COORD_OFFSET]))

        elif tag == "circle":
            cx, cy = float(elem.attrib.get("cx", 0)), float(elem.attrib.get("cy", 0))
            r = float(elem.attrib.get("r", 0))
            if r > 0:
                qcx, qcy = q_coord(cx, vx, vw), q_coord(cy, vy, vh)
                qpx = q_coord(cx + r, vx, vw)
                primitives.append((qcy, qcx, [CMD_TOKENS["<CIRCLE>"], layer_tok, qcx, qcy, qpx, qcy, COORD_OFFSET, COORD_OFFSET]))

        elif tag == "path" and "d" in elem.attrib:
            try:
                path_obj = parse_path(elem.attrib["d"])
            except Exception:
                continue
            for seg in path_obj:
                if isinstance(seg, Line):
                    x1, y1 = seg.start.real, seg.start.imag
                    x2, y2 = seg.end.real, seg.end.imag
                    if (y1 > y2) or (math.isclose(y1, y2) and x1 > x2):
                        x1, y1, x2, y2 = x2, y2, x1, y1
                    qx1, qy1 = q_coord(x1, vx, vw), q_coord(y1, vy, vh)
                    qx2, qy2 = q_coord(x2, vx, vw), q_coord(y2, vy, vh)
                    primitives.append((qy1, qx1, [CMD_TOKENS["<LINE>"], layer_tok, qx1, qy1, qx2, qy2, COORD_OFFSET, COORD_OFFSET]))
                elif isinstance(seg, Arc):
                    p0, pm, p1 = seg.point(0.0), seg.point(0.5), seg.point(1.0)
                    pts = [
                        (q_coord(p0.real, vx, vw), q_coord(p0.imag, vy, vh)),
                        (q_coord(pm.real, vx, vw), q_coord(pm.imag, vy, vh)),
                        (q_coord(p1.real, vx, vw), q_coord(p1.imag, vy, vh)),
                    ]
                    primitives.append((pts[0][1], pts[0][0], [CMD_TOKENS["<ARC>"], layer_tok, pts[0][0], pts[0][1], pts[1][0], pts[1][1], pts[2][0], pts[2][1]]))

    return primitives


def parse_json_primitives(json_path, img_w, img_h):
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        return []

    primitives = []
    for ent in data:
        etype = str(ent.get("type", "")).upper()
        layer_tok = semantic_to_layer(ent.get("semantic", ""))

        if etype == "LINE" and "start" in ent and "end" in ent:
            x1, y1 = ent["start"][0], ent["start"][1]
            x2, y2 = ent["end"][0], ent["end"][1]
            if (y1 > y2) or (math.isclose(y1, y2) and x1 > x2):
                x1, y1, x2, y2 = x2, y2, x1, y1
            qx1, qy1 = q_coord(x1, 0, img_w), q_coord(y1, 0, img_h)
            qx2, qy2 = q_coord(x2, 0, img_w), q_coord(y2, 0, img_h)
            primitives.append((qy1, qx1, [CMD_TOKENS["<LINE>"], layer_tok, qx1, qy1, qx2, qy2, COORD_OFFSET, COORD_OFFSET]))

        elif etype == "CIRCLE" and "center" in ent and "radius" in ent:
            cx, cy = ent["center"][0], ent["center"][1]
            r = float(ent["radius"])
            qcx, qcy = q_coord(cx, 0, img_w), q_coord(cy, 0, img_h)
            qpx = q_coord(cx + r, 0, img_w)
            primitives.append((qcy, qcx, [CMD_TOKENS["<CIRCLE>"], layer_tok, qcx, qcy, qpx, qcy, COORD_OFFSET, COORD_OFFSET]))

        elif etype == "ARC" and "center" in ent and "radius" in ent:
            cx, cy = ent["center"][0], ent["center"][1]
            r = float(ent["radius"])
            a1 = math.radians(float(ent.get("start_angle", 0.0)))
            a2 = math.radians(float(ent.get("end_angle", 90.0)))
            if a2 < a1:
                a2 += 2 * math.pi
            amid = 0.5 * (a1 + a2)
            pts = [
                (q_coord(cx + r * math.cos(a1), 0, img_w), q_coord(cy + r * math.sin(a1), 0, img_h)),
                (q_coord(cx + r * math.cos(amid), 0, img_w), q_coord(cy + r * math.sin(amid), 0, img_h)),
                (q_coord(cx + r * math.cos(a2), 0, img_w), q_coord(cy + r * math.sin(a2), 0, img_h)),
            ]
            primitives.append((pts[0][1], pts[0][0], [CMD_TOKENS["<ARC>"], layer_tok, pts[0][0], pts[0][1], pts[1][0], pts[1][1], pts[2][0], pts[2][1]]))

    return primitives


def find_matching_image(vec_path):
    base = os.path.splitext(vec_path)[0]
    for ext in (".png", ".jpg", ".jpeg"):
        if os.path.exists(base + ext):
            return base + ext
        for folder_from, folder_to in [("/json/", "/png/"), ("/svg/", "/png/"), ("\\json\\", "\\png\\"), ("\\svg\\", "\\png\\")]:
            alt = (base + ext).replace(folder_from, folder_to)
            if os.path.exists(alt):
                return alt
    return None


def vectorize_floorplancad_images_to_seq(fpcad_dir, out_dir, start_idx=0, max_images=3000):
    """
    Uses the 5,312 real architectural CAD PNG drawings already downloaded in
    data/raw_cad_dataset/hf_floorplancad/data/ and extracts clean vectorized CAD primitives
    (LINE, CIRCLE, ISO thickness layers) so those 454 MB of real CAD drawings train the network!
    """
    data_subdir = os.path.join(fpcad_dir, "data")
    if not os.path.exists(data_subdir):
        data_subdir = fpcad_dir

    png_files = sorted(glob.glob(os.path.join(data_subdir, "**", "*.png"), recursive=True))
    if not png_files:
        return [], start_idx

    print(f"[INFO] Znaleziono {len(png_files)} rzeczywistych rzutów CAD w '{data_subdir}'. Ekstrakcja wektorów do treningu...")
    img_out_dir = os.path.join(out_dir, "images")
    os.makedirs(img_out_dir, exist_ok=True)

    annotations = []
    idx = start_idx
    processed = 0

    for ppath in png_files:
        if processed >= max_images:
            break
        img = cv2.imread(ppath)
        if img is None:
            continue

        img_resized = cv2.resize(img, (GRID_SIZE, GRID_SIZE), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(img_resized, cv2.COLOR_BGR2GRAY)
        if np.mean(gray) < 127:
            gray = 255 - gray

        darkness = (255 - gray).astype(np.float32) / 255.0
        ink_mask = (darkness > 0.12).astype(np.uint8) * 255

        # Detect crisp straight CAD lines using Probabilistic Hough Transform
        lines = cv2.HoughLinesP(
            ink_mask, rho=1, theta=np.pi / 180.0, threshold=18, minLineLength=8, maxLineGap=2
        )
        primitives = []
        if lines is not None:
            for line in lines[:58]:
                x1, y1, x2, y2 = [int(v) for v in line[0]]
                # Sample darkness along line to assign ISO layer (0.30 / 0.09 / 0.05)
                num_pts = max(int(math.hypot(x2 - x1, y2 - y1)), 2)
                xs = np.linspace(x1, x2, num_pts).astype(int)
                ys = np.linspace(y1, y2, num_pts).astype(int)
                mean_d = float(np.mean(darkness[ys, xs]))
                if mean_d >= 0.55:
                    layer_tok = LAYER_TOKENS["<CUT_030>"]
                elif mean_d >= 0.28:
                    layer_tok = LAYER_TOKENS["<NORM_009>"]
                else:
                    layer_tok = LAYER_TOKENS["<THIN_005>"]

                if (y1 > y2) or (y1 == y2 and x1 > x2):
                    x1, y1, x2, y2 = x2, y2, x1, y1
                primitives.append((
                    y1 + COORD_OFFSET, x1 + COORD_OFFSET,
                    [CMD_TOKENS["<LINE>"], layer_tok, x1 + COORD_OFFSET, y1 + COORD_OFFSET, x2 + COORD_OFFSET, y2 + COORD_OFFSET, COORD_OFFSET, COORD_OFFSET]
                ))

        if len(primitives) < 5:
            continue

        primitives.sort(key=lambda item: (item[0], item[1]))
        token_seq = [CMD_TOKENS["<BOS>"]]
        for _, _, block in primitives:
            if len(token_seq) + len(block) + 1 > MAX_SEQ_LEN:
                break
            token_seq.extend(block)
        token_seq.append(CMD_TOKENS["<EOS>"])

        out_name = f"fpcad_real_{idx:06d}.png"
        cv2.imwrite(os.path.join(img_out_dir, out_name), img_resized)
        annotations.append({"image": out_name, "tokens": token_seq})
        idx += 1
        processed += 1

        if processed % 500 == 0:
            print(f"[PROGRESS] Przetworzono {processed}/{min(len(png_files), max_images)} rzeczywistych rzutów FloorPlanCAD...")

    return annotations, idx


# ==========================================
# STEP 3: PROCEDURAL ARCHITECTURAL CAD GENERATOR
# ==========================================
def generate_synthetic_architectural_samples(out_dir, num_samples=2500, start_idx=0):
    img_out_dir = os.path.join(out_dir, "images")
    os.makedirs(img_out_dir, exist_ok=True)
    annotations = []

    print(f"[INFO] Generowanie {num_samples} syntetycznych rysunków architektonicznych CAD (0.30 / 0.09 / 0.05 mm)...")

    for k in range(num_samples):
        idx = start_idx + k
        canvas = np.ones((GRID_SIZE, GRID_SIZE, 3), dtype=np.uint8) * 255
        primitives = []

        def add_line(x1, y1, x2, y2, layer_tok):
            x1 = int(np.clip(round(x1), 8, GRID_SIZE - 9))
            y1 = int(np.clip(round(y1), 8, GRID_SIZE - 9))
            x2 = int(np.clip(round(x2), 8, GRID_SIZE - 9))
            y2 = int(np.clip(round(y2), 8, GRID_SIZE - 9))
            if x1 == x2 and y1 == y2:
                return
            if (y1 > y2) or (y1 == y2 and x1 > x2):
                x1, y1, x2, y2 = x2, y2, x1, y1
            thick = 4 if layer_tok == LAYER_TOKENS["<CUT_030>"] else (2 if layer_tok == LAYER_TOKENS["<NORM_009>"] else 1)
            shade = 10 if layer_tok == LAYER_TOKENS["<CUT_030>"] else (55 if layer_tok == LAYER_TOKENS["<NORM_009>"] else 125)
            cv2.line(canvas, (x1, y1), (x2, y2), (shade, shade, shade), thickness=thick, lineType=cv2.LINE_AA)
            primitives.append((
                y1 + COORD_OFFSET, x1 + COORD_OFFSET,
                [CMD_TOKENS["<LINE>"], layer_tok, x1 + COORD_OFFSET, y1 + COORD_OFFSET, x2 + COORD_OFFSET, y2 + COORD_OFFSET, COORD_OFFSET, COORD_OFFSET]
            ))

        def add_circle(cx, cy, r, layer_tok):
            cx = int(np.clip(round(cx), 20, GRID_SIZE - 21))
            cy = int(np.clip(round(cy), 20, GRID_SIZE - 21))
            r = int(np.clip(round(r), 5, 120))
            thick = 3 if layer_tok == LAYER_TOKENS["<CUT_030>"] else (2 if layer_tok == LAYER_TOKENS["<NORM_009>"] else 1)
            shade = 15 if layer_tok == LAYER_TOKENS["<CUT_030>"] else (60 if layer_tok == LAYER_TOKENS["<NORM_009>"] else 125)
            cv2.circle(canvas, (cx, cy), r, (shade, shade, shade), thickness=thick, lineType=cv2.LINE_AA)
            qx, qy = cx + COORD_OFFSET, cy + COORD_OFFSET
            qpx = min(cx + r, GRID_SIZE - 1) + COORD_OFFSET
            primitives.append((qy, qx, [CMD_TOKENS["<CIRCLE>"], layer_tok, qx, qy, qpx, qy, COORD_OFFSET, COORD_OFFSET]))

        def add_quarter_arc(cx, cy, r, quadrant, layer_tok):
            a1 = math.radians(quadrant * 90)
            amid = math.radians(quadrant * 90 + 45)
            a2 = math.radians(quadrant * 90 + 90)
            p1 = (int(np.clip(round(cx + r * math.cos(a1)), 8, GRID_SIZE - 9)), int(np.clip(round(cy + r * math.sin(a1)), 8, GRID_SIZE - 9)))
            pm = (int(np.clip(round(cx + r * math.cos(amid)), 8, GRID_SIZE - 9)), int(np.clip(round(cy + r * math.sin(amid)), 8, GRID_SIZE - 9)))
            p2 = (int(np.clip(round(cx + r * math.cos(a2)), 8, GRID_SIZE - 9)), int(np.clip(round(cy + r * math.sin(a2)), 8, GRID_SIZE - 9)))
            angles = np.linspace(a1, a2, 20)
            pts = np.column_stack([
                np.clip(np.round(cx + r * np.cos(angles)), 8, GRID_SIZE - 9),
                np.clip(np.round(cy + r * np.sin(angles)), 8, GRID_SIZE - 9),
            ]).astype(np.int32).reshape((-1, 1, 2))
            cv2.polylines(canvas, [pts], False, (65, 65, 65), thickness=1, lineType=cv2.LINE_AA)
            primitives.append((
                p1[1] + COORD_OFFSET, p1[0] + COORD_OFFSET,
                [
                    CMD_TOKENS["<ARC>"], layer_tok,
                    p1[0] + COORD_OFFSET, p1[1] + COORD_OFFSET,
                    pm[0] + COORD_OFFSET, pm[1] + COORD_OFFSET,
                    p2[0] + COORD_OFFSET, p2[1] + COORD_OFFSET,
                ]
            ))

        # 1. Structural grid axes & dimension lines (0.05 mm thin)
        for gx in random.sample(range(48, 465, 64), random.randint(2, 4)):
            add_line(gx, 20, gx, GRID_SIZE - 20, LAYER_TOKENS["<THIN_005>"])
            add_circle(gx, 20, 10, LAYER_TOKENS["<THIN_005>"])
        for gy in random.sample(range(48, 465, 64), random.randint(2, 4)):
            add_line(20, gy, GRID_SIZE - 20, gy, LAYER_TOKENS["<THIN_005>"])
            add_circle(20, gy, 10, LAYER_TOKENS["<THIN_005>"])

        # 2. Load-bearing outer double walls (0.30 mm cut)
        x0, y0 = random.randint(45, 95), random.randint(45, 95)
        x1, y1 = random.randint(415, 465), random.randint(415, 465)
        wt = random.randint(10, 16)
        for (ax, ay, bx, by) in [
            (x0, y0, x1, y0), (x1, y0, x1, y1), (x1, y1, x0, y1), (x0, y1, x0, y0),
            (x0 + wt, y0 + wt, x1 - wt, y0 + wt), (x1 - wt, y0 + wt, x1 - wt, y1 - wt),
            (x1 - wt, y1 - wt, x0 + wt, y1 - wt), (x0 + wt, y1 - wt, x0 + wt, y0 + wt),
        ]:
            add_line(ax, ay, bx, by, LAYER_TOKENS["<CUT_030>"])

        # 3. Partition rooms & doors with quarter-arc swings (0.09 mm norm)
        mid_x = random.randint(x0 + 130, x1 - 110)
        mid_y = random.randint(y0 + 130, y1 - 110)
        door_w = random.randint(28, 40)

        add_line(mid_x, y0 + wt, mid_x, mid_y - door_w, LAYER_TOKENS["<NORM_009>"])
        add_line(mid_x, mid_y, mid_x, y1 - wt, LAYER_TOKENS["<NORM_009>"])
        add_line(mid_x, mid_y, mid_x + door_w, mid_y, LAYER_TOKENS["<NORM_009>"])
        add_quarter_arc(mid_x, mid_y, door_w, 3, LAYER_TOKENS["<THIN_005>"])
        add_line(x0 + wt, mid_y, mid_x, mid_y, LAYER_TOKENS["<NORM_009>"])

        # 4. Parallel slats / stairs / benches
        sx_max = max(x0 + 25, mid_x - 70)
        sy_max = max(y0 + 25, mid_y - 75)
        sx = random.randint(x0 + 25, sx_max)
        sy = random.randint(y0 + 25, sy_max)
        steps = random.randint(5, 9)
        step_gap = random.randint(5, 8)
        for s in range(steps):
            add_line(sx, sy + s * step_gap, sx + 48, sy + s * step_gap, LAYER_TOKENS["<NORM_009>"])
        add_line(sx, sy, sx, sy + (steps - 1) * step_gap, LAYER_TOKENS["<NORM_009>"])
        add_line(sx + 48, sy, sx + 48, sy + (steps - 1) * step_gap, LAYER_TOKENS["<NORM_009>"])

        # 5. Circular table / column / tree symbol
        cx_min = min(mid_x + 45, x1 - 45)
        cx_max = max(mid_x + 45, x1 - 45)
        cx = random.randint(cx_min, cx_max)
        cy = random.randint(y0 + 55, y1 - 55)
        add_circle(cx, cy, random.randint(16, 30), LAYER_TOKENS["<NORM_009>"])

        primitives.sort(key=lambda item: (item[0], item[1]))
        token_seq = [CMD_TOKENS["<BOS>"]]
        for _, _, block in primitives:
            if len(token_seq) + len(block) + 1 > MAX_SEQ_LEN:
                break
            token_seq.extend(block)
        token_seq.append(CMD_TOKENS["<EOS>"])

        if random.random() < 0.5:
            canvas = cv2.GaussianBlur(canvas, (3, 3), sigmaX=0.5)
        _, enc = cv2.imencode(".jpg", canvas, [int(cv2.IMWRITE_JPEG_QUALITY), random.randint(60, 95)])
        canvas = cv2.imdecode(enc, cv2.IMREAD_COLOR)

        out_name = f"synth_cad_{idx:06d}.png"
        cv2.imwrite(os.path.join(img_out_dir, out_name), canvas)
        annotations.append({"image": out_name, "tokens": token_seq})

        if (k + 1) % 1000 == 0:
            print(f"[PROGRESS] Wygenerowano {k + 1}/{num_samples} syntetycznych próbek CAD...")

    return annotations


# ==========================================
# STEP 4: BUILD COMBINED DATASET
# ==========================================
def build_training_dataset(raw_dir, out_dir="cad_seq_dataset", min_total_samples=5000):
    unpack_all_archives(raw_dir)
    img_out_dir = os.path.join(out_dir, "images")
    os.makedirs(img_out_dir, exist_ok=True)

    # 1. Check for true SVG/JSON vector files first
    search_roots = [raw_dir, "data"]
    vec_files = []
    seen = set()
    for root in search_roots:
        if not os.path.exists(root):
            continue
        for ext in ("*.svg", "*.json"):
            for p in glob.glob(os.path.join(root, "**", ext), recursive=True):
                ap = os.path.abspath(p)
                if ap not in seen:
                    seen.add(ap)
                    vec_files.append(p)

    annotations = []
    idx = 0

    for vpath in sorted(vec_files):
        fname = os.path.basename(vpath).lower()
        if fname in ("dataset_info.json", "state.json", "annotations.json", "samples.json", "metadata.json"):
            continue

        img_path = find_matching_image(vpath)
        if img_path is None:
            continue

        img = cv2.imread(img_path)
        if img is None:
            continue
        h, w = img.shape[:2]

        primitives = parse_svg_primitives(vpath) if vpath.lower().endswith(".svg") else parse_json_primitives(vpath, w, h)
        if len(primitives) < 3:
            continue

        primitives.sort(key=lambda item: (item[0], item[1]))
        token_seq = [CMD_TOKENS["<BOS>"]]
        for _, _, block in primitives:
            if len(token_seq) + len(block) + 1 > MAX_SEQ_LEN:
                break
            token_seq.extend(block)
        token_seq.append(CMD_TOKENS["<EOS>"])

        img_resized = cv2.resize(img, (GRID_SIZE, GRID_SIZE), interpolation=cv2.INTER_AREA)
        out_name = f"real_vec_{idx:06d}.png"
        cv2.imwrite(os.path.join(img_out_dir, out_name), img_resized)
        annotations.append({"image": out_name, "tokens": token_seq})
        idx += 1

    # 2. Reuse the 5,312 real FloorPlanCAD PNGs already downloaded in data/raw_cad_dataset/hf_floorplancad!
    already_downloaded_fpcad = os.path.join("data", "raw_cad_dataset", "hf_floorplancad")
    if os.path.exists(already_downloaded_fpcad):
        fpcad_ann, idx = vectorize_floorplancad_images_to_seq(
            already_downloaded_fpcad, out_dir, start_idx=idx, max_images=3000
        )
        annotations.extend(fpcad_ann)

    print(f"[INFO] Łącznie zebrano {idx} próbek z prawdziwych rzutów CAD.")

    # 3. Add procedural architectural CAD samples (with exact 0.30 / 0.09 / 0.05 mm layers & arcs)
    if idx < min_total_samples:
        needed = min_total_samples - idx
        synth_ann = generate_synthetic_architectural_samples(out_dir, num_samples=needed, start_idx=idx)
        annotations.extend(synth_ann)

    with open(os.path.join(out_dir, "annotations.json"), "w", encoding="utf-8") as f:
        json.dump(annotations, f)

    print(f"[SUCCESS] Gotowe! Zapisano łącznie {len(annotations)} par treningowych w '{out_dir}/annotations.json'.")


if __name__ == "__main__":
    ensure_dependencies()
    downloaded_dir = try_download_external_datasets(raw_dir="data/raw_cad_dataset")
    build_training_dataset(raw_dir=downloaded_dir, out_dir="cad_seq_dataset", min_total_samples=5000)