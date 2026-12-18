# Vectorizer: 2D drawings to CAD lines

Reads architectural drawings (scans, screenshots, image or vector PDFs) and writes
DXF with lines, arcs, circles and polylines (freehand strokes) on one layer per pen
weight (LW-030, LW-009, LW-005), plus the text as TEXT entities.

## How it works

```
vector PDF page ──► read paths, pen widths and text directly ─────────────────────────────► DXF
image / scan ─► U-Net (ConvNeXt) ─► centerline map ─► skeleton graph ─► fit lines/arcs/circles/polylines ─► clean-up ─┐
                                    endpoint map    ─┘ (splits)              ▲                                         │
                                    line weight map ──────────────────────────┘                                        ▼
             └► text detector (EasyOCR, sliding window) ─► word boxes + strings ─► remove strokes in boxes, add TEXT ─► DXF
```

1. **Network** ([vec_model.py](vec_model.py)): one value per pixel, so there is no
   limit on lines per tile and tiles join without seams. Three outputs: centerline,
   endpoints, and ink class (background, 0.05, 0.09, 0.30, fill). It traces **every**
   stroke, letters, hatching and freehand symbols included; it is never asked what
   text is. Fill marks solid poche and hatching too dense to trace line by line
   (insulation cross-hatch in a small section, for example).
2. **Extraction** ([vec_extract.py](vec_extract.py)): skeleton of the centerline
   map, traced into a graph; strokes that continue smoothly through a junction are
   joined; each stroke is fitted with lines and arcs (circles when closed). Smooth
   or wobbly strokes (trees, people, splines) become one polyline instead of many
   short pieces; strokes whose turns are mostly right angles stay lines. The weight
   map votes one line weight per stroke.
3. **Clean-up**: collinear pieces merged, lines snapped to the drawing's dominant
   direction (works for rotated plans too). Then the drawing is made connected:
   every joint of the traced graph has an id, so pieces that were one vertex meet
   at exactly one point again after fitting (the corner of two lines is their
   intersection); a dropped short piece joins its neighbours; small gaps and
   overshoots at corners and between pieces of one stroke close (ends side by side,
   like deck boards, stay apart); free line ends are extended or trimmed onto the
   line they touch. Dashed lines: the network traces them solid, so the image is
   read along every line, and a regular on/off pattern of ink makes it dashed
   (dash-dot when short dots alternate with dashes), with the measured dash and gap;
   a row of separate short strokes on one line becomes one dashed line too.
   Fill areas become outlines, and strokes inside them are dropped. A thin hatched
   layer often gets a low fill probability pixel by pixel, so grey texture read from
   the image joins it where the network backs the area as a whole (dense line art,
   which the network reads as lines, stays out). Bands become strips of one width
   along the drawing's axes, and fill edges that run along a traced line within a few
   px move onto it, if the image is inked on the fill side of that line: the hatch
   meets its boundary lines as a CAD hatch would. Short rungs between two close
   parallel lines (a thin layer traced as a ladder) become a fill strip too.
   On enlarged drawings (resize 2x and up) a narrow solid black band, such as a web
   image's roof edge, is read from the image as well: dark ink much wider than the
   drawing's strokes, long and with no paper inside, becomes one clean strip fill
   instead of two edge lines with fill specks between them.
   Each stroke then gets its ink tone sampled from the image: drawings use grey pens
   for background, beyond-the-cut lines and entourage, and that survives as DXF
   colour (black draws ByLayer, grey colour 8, light grey colour 9; hatch objects
   keep the tone of their lines). A drawing whose strokes are all equally dark stays
   all black, so scan noise cannot grey out faint lines.
   Pale grey washes (poche over slabs, stands or rooms, too light to count as ink)
   are read from the image where nothing else claimed the area, and written as solid
   grey hatches with holes on their own `VEC-TONE` layer, under the linework; small
   patches and areas flecked with paper (hatching, texture) stay out.
   Hatching traced as loose parallel lines becomes hatch objects
   ([vec_hatch.py](vec_hatch.py)): lines are grouped by direction, and where lines of
   one direction sit side by side at an even spacing and fill an area closed by the
   other lines (or, at an open edge, the area their own extent covers), the area
   becomes one hatch whose angle, spacing and position are fitted to all its lines;
   those lines leave the drawing. Two directions at right angles over one area make a
   cross hatch, and a narrow band (a wall in plan) counts when its short lines run
   from side to side. Left as lines: batt insulation, earth and other patterns
   of alternating blocks, grey bands traced as stacked lines (no paper between them),
   lines running along a band, and short strokes in clutter.
4. **DXF**: pieces of one weight that meet end to end (and nothing else meets
   there) are written as one LWPOLYLINE, arcs as bulge segments, so an outline is
   one object, not dozens of loose segments. Dashed lines get linetypes
   `VEC-DASHED` / `VEC-DASHDOT` made from the measured pattern; fills are HATCH on
   layer `VEC-FILL` (solid for dark areas, ANSI37 cross-hatch for grey ones). Hatched
   areas are HATCH on layer `VEC-HATCH`: ANSI31 (ANSI37 when cross-hatched) at the
   measured angle, scaled to the measured spacing, with the pattern's base point on a
   traced line, so the pattern lines fall where the drawing's lines were. The
   file opens zoomed to the drawing.
5. **Text** ([vec_text.py](vec_text.py)): a pretrained scene-text detector (CRAFT
   in EasyOCR) runs in overlapping windows over the image. Strokes lying mostly
   inside a word box are removed from the lines; the recognized strings go to the
   DXF as TEXT (layer `TEXT`, box outlines on `VEC-TEXT-REGION`, which is off). Vertical words
   are read bottom to top, as drawings run them. Small or uncertain words are read
   again from their own crop enlarged to ~30 px glyph height, so 8 px labels and
   their decimal points survive the recognizer.

Training data is **rendered from vector drawings** ([vec_render.py](vec_render.py)),
so every target is exact: no labels traced by OpenCV. Sources
([vec_sources.py](vec_sources.py)): a procedural floor-plan generator (walls with
openings, doors, windows, axes, dimensions, text, furniture, stairs, hatching), a
procedural site-plan generator ([vec_site.py](vec_site.py): freehand and cloud
trees, shrubs, people, animals, rocks, leaves, ponds, paths, umbrellas, benches,
decks, nets, courts; `--site-p`, default 35% of procedural drawings) and your own
DXF, vector PDF and SVG files (splines and Bezier curves load as smooth curves).
Text strokes get centerline targets from the skeleton of the rendered glyphs;
hatching too dense to show single lines, and solid fills, get the fill class and
no centerlines. Plans have hatched, cross-hatched or solid walls and, at random,
a thin insulation band along the outside walls (cross-hatched, hatched or solid). Tiles get
scan, print and compression damage at random, and a quarter of them
(`--screen-p`) are drawn like CAD screenshots: every pen 1 px wide, so their
line-weight targets are ignored.

## Requirements

Python 3.11+. The network is small (33 M parameters), so **no GPU is needed**
to vectorize. Measured with everything on (text, symbols, entourage):

| Input | RTX 4070 Ti | i7-13700K, CPU only |
|---|---|---|
| detail sheet, 1375 x 1000 px | - | 2.0 min |
| dense section, 2048 x 2048 px | 1.2 min | 5.1 min |

Peak memory: 4.2 GB RAM (CPU path), about 5 GB VRAM (GPU path, defaults).
8 GB of RAM is enough; on a smaller GPU lower `--batch` or run `--device cpu`.
Most of the CPU time is the entourage detector (people, cars, trees):
`--no-entourage` cuts the dense section to about 1 min, the tracing network
itself takes 24 s of it. On a mid-range laptop CPU expect 2-4x the times
above, so the heaviest sheet stays within 10-20 minutes. Training is another
matter: one epoch sweep (20 epochs, 500 steps) took 63 min on the RTX 4070 Ti,
and a day or more on CPU is realistic.

## Install

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu   # or the CUDA build
pip install "archivectorizer @ git+https://github.com/NutToCrack/ArchiVectorizer@v0.1.0"
```

torch is installed first so you choose the CPU or CUDA build; everything else
comes with the package. Add `[entourage]` to the second line for the OWLv2
detector that traces people, vehicles and trees (about 1.5 GB more); without it
that pass is skipped and the rest runs.

The **trained weights are not in the package**. The first run downloads the one
it needs (126 MB) from this repository's releases, checks it against a pinned
SHA-256 and keeps it in a cache (`%LOCALAPPDATA%\archivectorizer\weights` on
Windows, `~/.cache/archivectorizer` elsewhere; `ARCHIVECTORIZER_CACHE` moves it,
`ARCHIVECTORIZER_OFFLINE=1` forbids the download). The text and entourage
detectors fetch their own weights on first use in the same way.

Two models, both free of any non-commercial training data:

| `--ckpt` | What it is best at |
|---|---|
| `fill` (default) | scans, photos, web images; best recall on grey and faint ink |
| `clean` | sheets plotted from CAD, and low-resolution renders |

## Use

```bash
archivectorizer plan.png                        # DXF in pixels
archivectorizer scan.jpg --dpi 300 --scale 100  # DXF in real mm at 1:100
archivectorizer drawings.pdf --scale 50         # vector pages read exactly
archivectorizer sheet.jpg --ckpt clean          # the CAD-plotted-sheet model
```

From Python:

```python
from archivectorizer import vectorize_image

result = vectorize_image("section.jpg", out_dir="out", dpi=300, scale=50)
print(result.dxf, result.compare)
```

Every long option is a keyword with the same default (`ckpt="clean"`,
`device="cpu"`, `no_entourage=True`, ...); `vectorize()` takes a list or a
folder and returns one result per drawing. Importing the package does not load
torch, so a program can check that it is installed cheaply.

In a checkout of this repository the scripts run without installing anything,
and the `checkpoints_*` folders are used instead of the cache:

```bash
python vec_selftest.py                       # stage 2 on perfect maps + loader round trips
python train_vec.py --epochs 30              # procedural plans and sites only
python train_vec.py --sources data/vector_sources --procedural-p 0.5 --epochs 40
python vectorize.py plan.png                 # the same CLI, straight from the tree
```

Outputs go to `output_vec/`: `name.dxf`, `name.svg`, `name_compare.png` (input |
vectors as plotted, with pen widths and the DXF text | vectors in red over the faded
input, to spot misses) and `name_preview.png`
(input | network maps | vectors with text boxes and removed text strokes in gray |
coverage: green matched, blue missed, red extra, gray text left out).

Options worth knowing:
- `--resize auto` (default) shrinks scans whose strokes are much thicker than the
  0.6-4.5 px the network trained on, and enlarges drawings of 1 px lines 2x (small
  renders, screenshots), so details a few pixels across stay apart. The DXF stays
  in the input's pixels (or mm). Give a factor if it guesses wrong.
- `--center-thresh` (default 0.35): lower finds faint lines, higher drops noise.
- `--force-raster` vectorizes a PDF page from pixels even when it holds vectors.
- `--text-min-conf` (default 0.4): detected words read with lower confidence are
  not treated as text (the detector also fires on some small symbols; real words
  read at 0.6-1.0). `--no-text` keeps all text strokes as lines;
  `--keep-text-lines` keeps them on layer `VEC-TEXT-LINES` instead of dropping them.
- `--text-langs` (default `en,pl`): recognizer languages, only for the strings.
- `--no-hatch` keeps hatching as separate lines (by default hatched areas become
  HATCH objects on `VEC-HATCH`).
- `--no-symbols` skips the repeated-symbol pass (on by default for raster inputs:
  elements drawn many times over the page -- seats along a riser, truss panel
  nodes, feet -- are found by template matching on the ink, one copy is traced
  freehand, and the DXF gets one BLOCK with an INSERT per copy on `VEC-SYMBOL`,
  so fixing the block once fixes every copy; a placement is dropped when its
  strokes would not land on the drawn ink, and templates that repeat themselves
  a few pixels away are left to the hatch pass as texture).
- `--no-entourage` skips the entourage pass (on by default for raster inputs:
  people, vehicles, chairs and trees found by OWLv2 are traced freehand at 4x with
  their grey tones on `VEC-ENTOURAGE` / `VEC-ENTOURAGE-TONE`; without the
  transformers package the run goes on without it).

## Making it better

The biggest gain is **your own drawings as training data**. Put DXF exports from
Archicad/AutoCAD or PDFs plotted from CAD into `data/vector_sources/` and pass
`--sources data/vector_sources`. Pen widths come from DXF lineweights (or layer
lineweights) and PDF stroke widths: 0.2 mm and up counts as 0.30, 0.07 mm and up as
0.09, thinner as 0.05. Drawings are cached in `cache_sources/`.

Before training, check what the network would see from your files:

```bash
python gen_pairs.py data/vector_sources --out pairs_out --n 24
```

writes one panel per tile (degraded input | centerline + end targets | ink
classes | ground-truth vectors). Every drawn stroke should show a centerline
with the right weight class and dots on its visible ends; dense hatching should
be marked as fill. Missing strokes mean the loader skipped an entity; wrong
weight classes mean the DXF lineweights need setting. Then:

```bash
python train_vec.py --init checkpoints_fill/best.pth --sources data/vector_sources --out checkpoints_own
archivectorizer plan.jpg --ckpt checkpoints_own/best.pth   # --ckpt also takes a path
```

The original FloorPlanCAD release (floorplancad.github.io) has SVG vectors and
loads with `load_svg`; the Hugging Face copy in `data/raw_cad_dataset` has only
images and boxes, so it is useful only for eyeballing results on real plans.

Validation metrics (`checkpoints_fill/log.csv`), on rendered tiles with known vectors
(text areas left out, as they have no exact vectors):
- `geom_f1`: points along predicted and true primitives within 2 px of each other.
- `cls_f1`: the same, counting only matches with the right line weight.
- `end_f1`: endpoints matched one to one within 3 px (corners and line ends).
- `vend_f1`: like `end_f1`, but only for ends an image shows: free ends, corners and
  junctions. An end where its line runs on straight (a wall drawn as several
  segments, a line split where another crosses it) is not counted on either side.
- `frag`: predicted / true number of primitives; above 1 means lines are broken up.

**Real drawings.** `eval_real.py` renders held-out FloorPlanCAD SVGs
(`data/raw_cad_dataset/fpcad_svg/test_eval`, 1040 sheets of 225 plans; plans used
for training are in `test_train`) and scores the traced lines against the SVG
vectors. FloorPlanCAD gives every stroke the same width, so `cls_f1` means nothing
there. Doubled and split CAD lines are merged first, and dense hatch (3 or more
parallel lines closer than their width) is left out, because a raster cannot show
it. The fill model on 1000 tiles: geom 0.986, end 0.744, vend 0.818. Most of the
missed ends are within 3-6 px of a traced end, at details smaller than about 3 px
(short stubs, small caps, lines meeting at a very sharp angle).

Two experiments did not beat the fill model, so it stays the default (both
checkpoints deleted):
- Fine-tuning on the `test_train` plans: real geom 0.979 and vend
  0.770 on 400 tiles, against 0.987 / 0.772 for the fill model, both on the
  old `vend` definition.
- A junction head (END/L/T/X heatmaps from `vec_core.junction_points`) plus a
  clDice loss on the centre map (20 epochs from the fill model; the code stays,
  `train_vec.py` trains both). Compared tile by tile with the fill model: on 1000 real tiles,
  score (geom+vend)/2 +0.001 ± 0.001; on 256 procedural tiles, +0.005 ± 0.002.
  On the seating section it broke the insulation bands into more pieces (727
  lines instead of 629, ink precision 0.963 instead of 0.976). Snapping free
  ends to the junction peaks (`ExtractConfig.junc_snap`, off by default)
  changed no metric by more than 0.002.

`vec_selftest.py` runs the extraction on the rendered target maps; use it to catch
regressions when changing `vec_extract.py`. It is not a ceiling: the trained network's
maps are smoother than the rendered 1 px targets and extract better.

Current model (`checkpoints_fill/best.pth`, the `vectorize.py` default): fine-tuned for
20 epochs (66 min on an RTX 4070 Ti) from `checkpoints_lines/best.pth` with the fill
class and the cross-hatched walls and insulation bands added to the plans; best at
epoch 9. On 48 validation tiles (35% site plans):

| | geom F1 | cls F1 | end F1 | frag |
|---|---|---|---|---|
| trained network (fill model, its own harder val set) | 0.986 | 0.912 | 0.697 | 1.33 |
| previous model (`checkpoints_lines`, no fill, no cross-hatch) | 0.987 | 0.924 | 0.746 | 1.25 |
| extraction on rendered target maps | 0.971 | 0.940 | 0.698 | 1.17 |

The two sets differ (the fill model's plans hold dense cross-hatching), so the rows
are not a like-for-like comparison. On the seating section sample the old model traced
the insulation cross-hatch as broken 0.30 strokes; the fill model with the texture
join and edge snapping makes it 5 continuous HATCH strips bounded by the traced lines,
and finds no fills in the FloorPlanCAD plans.

Endpoint F1 and fragmentation are worse than for plans alone: freehand symbols
break at crossings into several polylines. On real images (FloorPlanCAD screenshots,
an entourage sheet with trees, people and courts) vectors cover 99-100% of the ink
outside text, and all dimension and room labels are found as text.

A second checkpoint, `clean`, is the fill model fine-tuned on
AEC-Bench bid sets (Apache 2.0, the only external data in its lineage) and is the
better pick for sheets plotted from CAD and rendered or scanned at low resolution:
on held-out bid-set pages it matches the fill model at 150 DPI ((geom+vend)/2
0.741 against 0.738) and clearly beats it at 77 DPI with 3x enlargement (0.698
against 0.646), and it matched or beat the fill model on six production web
images. Pass `--ckpt clean` to choose it.

The first model (text and hatch as classes, plans only; deleted, superseded)
scored 0.988 / 0.962 / 0.857 / 0.99 on its own, easier validation set; on
`data/samples/fpcad_tile_00011.png`, scored with the raster metric of the earlier
CAD-DETR v3 attempt (since deleted), it reached F1 0.996 and Chamfer 0.12 px, against
0.762 and 4.04 px for CAD-DETR v3.

Known weak spots: a circle touched by short ticks (stove burners) splits into arcs
at the ticks; strokes crossing a curve cut it into separate polylines; dense
hatching is traced line by line, or left out where lines are too close to see (a
frame around dense boards can go with it); weights of 1 px lines in small images
are guesses. Detail is limited by the input: a sheet 736 px wide (the entourage
sample) gives trees about 100 px across, so small blobs come out as rough polygons.
Scan or render at 300 dpi, or give the vector PDF, for CAD-quality results.

Hatch objects, measured with `eval_hatch.py` on 200 real-render tiles of 26 layered
PDF pages (hatch layers known; fill model; 2026-12-16):

| Input | hatches | replaced lines on hatch layer | pattern on drawn ink | straight-line hatch converted |
|---|---|---|---|---|
| 150 DPI | 105 | 0.89 | 0.99 | 0.40 |
| 100 DPI, 2x | 95 | 0.94 | 1.00 | 0.49 |
| 77 DPI, 3x | 72 | 0.88 | 1.00 | 0.25 |
| 77 DPI, 3x Real-ESRGAN | 93 | 0.88 | 0.99 | 0.34 |

The replaced lines not on a hatch layer are mostly louvres drawn as parallel lines,
which look the same as a pattern, and hatching on layers the test does not recognise. Batt insulation, stipple, gravel,
parquet and herringbone are not straight-line hatch and stay lines.

A next step, if needed: a graph network over the extracted primitives (nodes =
primitives, edges = shared endpoints and proximity) to decide weight and meaning
per primitive, as GAT-CADNet and SymPoint do on FloorPlanCAD.

## Files

The installed package is `archivectorizer/`; the research scripts stay at the
top of the tree and are not installed.

| File | What |
|---|---|
| `archivectorizer/api.py` | `vectorize_image()` / `vectorize()`, the API other programs call |
| `archivectorizer/weights.py` | finds the weights: source tree, cache, or pinned download |
| `archivectorizer/pipeline.py` | inference: the whole run, and the CLI |
| `archivectorizer/vec_core.py` | primitives, drawings, collinear merging, metrics, DXF/SVG export |
| `archivectorizer/vec_sources.py` | procedural plans; DXF, PDF, SVG loaders |
| `archivectorizer/vec_site.py` | procedural site plans with freehand symbols |
| `archivectorizer/vec_text.py` | text detection and removal (EasyOCR), DXF text |
| `archivectorizer/vec_render.py` | drawing to training tile with exact targets; degradations |
| `archivectorizer/vec_model.py` | U-Net and losses |
| `archivectorizer/vec_extract.py` | maps to primitives; clean-up |
| `archivectorizer/vec_hatch.py` | traced hatching to HATCH objects (direction, spacing, area) |
| `archivectorizer/vec_symbol.py`, `vec_entourage.py` | repeated symbols as blocks; people, vehicles, trees |
| `archivectorizer/vec_pre.py` | enlargement and line enhancement before the network |
| `train_vec.py` | training |
| `gen_pairs.py` | renders training pairs from your own drawings, to inspect before training |
| `vectorize.py` | the CLI, straight from a checkout |
| `vec_selftest.py` | checks without a trained network |
| `eval_real.py` | scores a checkpoint on real vector drawings (FloorPlanCAD SVG, DXF, PDF) |
| `eval_fill.py`, `eval_hatch.py` | fill and hatch-object tests on real renders of PDF pages that keep CAD layers |
| `get_dataset.py`, `prepare_tiled_dataset.py` | data scripts of the earlier token/DETR attempts (FloorPlanCAD download, tiling) |

## License

Apache License 2.0 (see [LICENSE](LICENSE)). Third-party code and models:
[THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md). Training data and trained
checkpoints are not part of this repository.

Checkpoint provenance, for anyone training their own: the default lineage
(`checkpoints_vec` → `checkpoints_lines` → `checkpoints_fill`) was trained
purely on the procedural plan and site generators in this repository — no
external dataset. Experimental checkpoints fine-tuned on FloorPlanCAD or
ArchCAD-400K (both CC BY-NC) are kept out of any distribution; AEC-Bench
(Apache 2.0) is the only external training source used for distributed
weights, so both `checkpoints_fill` and `checkpoints_clean` (the fill model
fine-tuned on AEC-Bench) can themselves be published under Apache 2.0.
