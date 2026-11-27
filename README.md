# Tactile-Artwork

[한국어](README.ko.md)

This repository is a step toward tactile graphics for a refreshable tactile display. The tactile graphic itself is not built yet. There is no outline drawing, SVG, or display image in the current output.

What works now is an annotation-backed flow for the steps before that graphic. It checks an artwork JSON, turns region polygons into a 60 × 40 grid of region IDs, builds semantic chunks from the annotations, looks up a touched point, and answers in Korean from those annotations. Answers include the region polygon so a UI can highlight it. The grid records which region occupies each cell, so a later tactile graphic can stay aligned with the same IDs.

## What you can run

From the repository root, with Python 3.10+:

Build the region-ID grid and semantic chunks, and write them to `output/demo-map.json`:

```powershell
python -m tacgen.cli examples/artwork.json --out output/demo-map.json
```

Ask about a point on the artwork. Coordinates are normalized to `[0, 1]`, with the origin at the top left:

```powershell
python -m tacgen.cli examples/artwork.json --point 0.5 0.6 --question "인물은 어디에 있나요?"
```

Run the tests:

```powershell
python -m unittest discover -s tests -v
```

## How to read a result

- The file holds a 60 × 40 grid of region IDs. `0` is background. This is not a tactile graphic.
- A point query names the region under that point and returns its polygon.
- SAM 3 regions are unreviewed candidates (`approval: "pending"`).
- Geometry relations such as `left_of` or `above` are included only when the question asks about relationships.

## What this version does not do

- It does not generate a tactile graphic. Outline drawings, SVG, black-and-white rasters, and refreshable-display images are still planned.
- The demo annotations in `examples/` are synthetic.
- SAM 3 outputs are stored as prompt-based candidates. The model package and checkpoint are not in this repository.
- Answers come from the annotations and a Korean template. This path does not call an LLM.

The proposal mapping, data contract, roadmap, and evaluation plan are in [docs/PROTOTYPE_PLAN.md](docs/PROTOTYPE_PLAN.md).

## Local web app

A small local app shows the existing SAM 3 results for *Sunflowers* and *Bedroom*. Choose an artwork, click a point or a region in the list, and ask a question. The answer and highlight come from the stored JSON. New segmentation from an upload needs the official `sam3` package, which this app does not require.

```powershell
python scripts/web_app.py
```

Open [http://127.0.0.1:8765](http://127.0.0.1:8765). The server listens on localhost only.

## Segment a new artwork with SAM 3

SAM 3 finds regions from text prompts and writes them to an artwork JSON with `approval: "pending"`, plus binary masks and a review overlay. Request checkpoint access on Hugging Face and sign in before running it.

Use a separate environment: Python 3.12+, a matching PyTorch build, the official SAM 3 package, and OpenCV.

```powershell
conda create -n tacgen-sam3 python=3.12
conda activate tacgen-sam3
python -m pip install torch==2.10.0 torchvision --index-url https://download.pytorch.org/whl/cu128
python -m pip install -U opencv-python-headless pillow numpy
hf auth login
```

Each `--prompt` is `English text|Korean label|priority`. Repeat the flag for more than one concept:

```powershell
python scripts/segment_sam3.py --image data/sunflower.jpeg --output data/artwork.json --title "해바라기" --artist "빈센트 반 고흐" --prompt "sunflower head|해바라기 꽃송이|5" --prompt "vase|꽃병|3"
```

Check `<image-stem>_sam3_overlay.png`, then merge, relabel, or drop candidates before treating them as approved.

The same prompts can live in a JSON file:

```json
{
  "prompts": [
    {"text": "sunflower head", "label_ko": "해바라기 꽃송이", "tactile_priority": 5}
  ]
}
```

```powershell
python scripts/segment_sam3.py --image data/sunflower.jpeg --output data/artwork.json --prompts-json data/sunflower.prompts.json
```

The command needs at least one prompt. `--score-threshold` (default `0.25`) and `--min-area-pixels` (default `32`) drop weak or tiny masks. It also adds relation candidates (`left_of`, `above`, `overlaps`, `contains`, and the other directions) from the masks. Those stay `approval: "pending"` until someone reviews them.
