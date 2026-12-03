# RouteGuard detector: record, label, train, quantize, deploy, threshold

Runbook for weeks 1-3 of the proposal (sections 5, 6, 8 and 9). It turns our own AI-Camera
images into `models/routeguard/network.rpk`, `labels.txt` and `thresholds.json` on the car
(paths from `picar_os/routeguard/contract.py`: `MODEL_RPK`, `MODEL_LABELS`, `THRESHOLDS_JSON`).

Where things run:

| Step | Machine |
|---|---|
| Record | Raspberry Pi (picar-os service stopped) |
| Label, thin, split, check, train, export, evaluate, thresholds | Course Linux workstation, Kaggle or Colab ([kaggle_or_colab.md](kaggle_or_colab.md)). **Never train on the Pi.** |
| `imx500-package`, on-car checks | Raspberry Pi |

No number in this folder is a result. mAP, latency, frame rate and per-class precision/recall are
**to be measured** and are only reported from the JSON/CSV files these scripts write.

## Files

| File | Purpose |
|---|---|
| `record_on_car.py` | Picamera2 capture from the IMX500 at car height; sessions.csv with scene/lighting/persons; interval or burst; optional `--rpk` detection log |
| `dataset_tools.py` | `thin`, `split`, `yaml`, `check`, `calib`, `review-sample`, `blur-faces` |
| `train_grid.py` | YOLO11n fine-tune, section 9 hyperparameters, lr0 x freeze grid -> `grid_summary.csv` |
| `export_imx500.py` | INT8 IMX export of best + runner-up, quantized val mAP, deploy choice -> `export_summary.json` |
| `evaluate.py` | predictions (`predict`) and the float vs INT8 table (`report`) -> `results/float_vs_int8.{json,md}` |
| `thresholds.py` | per-class thresholds from the quantized model's val PR curves -> `thresholds.json` + PR plots |
| `common.py` | dataset layout, label/manifest/prediction IO shared by all tools |

Dataset layout (default root `data/routeguard_dataset/`, git-ignored because it holds images of people):

```
images/<session_id>/<session>_<seq>_<t_ms>ms.jpg   labels/<session_id>/<same name>.txt   (YOLO txt)
sessions.csv   sources.csv   train.txt val.txt test.txt   test.frozen.json   routeguard.yaml   calib.{txt,yaml}
```

Commands below are run from the project root. `R=data/routeguard_dataset`.

## Week 1 - car, camera, props

1. Set the Pi up per the PiCar OS docs; fit the active cooler (the Pi idled at 82-86 °C without one).
2. `sudo apt install imx500-all imx500-tools` (camera firmware, stock models, `imx500-package`).
3. Run a stock detector to prove the camera works:
   `rpicam-hello -t 0s --post-process-file /usr/share/rpi-camera-assets/imx500_mobilenet_ssd.json`
4. Make props: toy figures, barrier, parcel box, printed markers A, B and junction. Print the
   markers with letters that are **not mirror-symmetric** (training uses `fliplr=0.0`).
5. Collect signed consent notes from every team member who will appear as a pedestrian; give
   each a short id (`p1`, `p2`, ...). Only those ids go into `--persons`.
6. Take demo-room photos (background, light, distance) for the presentation.

## Week 2 - pilot (400 images) end to end

### Record (on the Pi)

```bash
sudo systemctl stop picar-os                       # the camera is exclusive
cd ~/Documents/project
# Demo room FIRST, under demo conditions (course tip: plain-background models failed last term)
python3 training/record_on_car.py --scene demo_room_bg1 --lighting ceiling --location demo_room \
    --objects lego_ped,barrier,station_b --mode interval --interval-s 0.5 --count 120
# A team member as pedestrian (legs at car height), another background and light
python3 training/record_on_car.py --scene corridor_bg1 --lighting window --location floor \
    --persons p1 --objects person,parcel --mode burst --burst-size 10 --burst-fps 5
# Empty scenes and distractors (cables, cups, chair legs): about 10 % of the images
python3 training/record_on_car.py --scene desk_clutter --lighting dim --location desk --objects distractors \
    --mode interval --count 40
sudo systemctl start picar-os
```

- One session = one scene + one lighting + one set of people. **A scene id is a physical
  arrangement**: reuse the same id when you come back to it, because the split keeps every
  session of a scene (and every session of a person) in one split.
- Cover 10 cm to 2 m, image edges, partial occlusion, several objects per image. For motion
  blur push the car by hand while recording; the recorder never drives the motors.
- Set `--hflip/--vflip` to match the car's camera mounting so training images look like the
  live frames.

Copy to the workstation: `rsync -a pi@<car>:Documents/project/data/routeguard_dataset/ data/routeguard_dataset/`

### Thin near-duplicates (max 2 frames/s)

```bash
python training/dataset_tools.py thin --root $R --session <session_id> --dry-run
python training/dataset_tools.py thin --root $R --session <session_id>     # dropped frames -> $R/thinned/
# a phone/video clip instead of record_on_car.py:
python training/dataset_tools.py thin --root $R --session <session_id> --video clip.mp4
```

Thin **before labeling** so nobody labels frames that are thrown away.

### Label (YOLO txt)

- Classes and ids are `contract.CLASSES` in order: `0 pedestrian, 1 barrier, 2 parcel,
  3 station_a, 4 station_b, 5 junction`. One line per box: `cls cx cy w h`, normalised 0..1.
- Any YOLO-txt tool works (e.g. CVAT, Label Studio, X-AnyLabeling). Get box proposals from SAM
  (point/box prompt) or, from week 3 on, from the pilot model
  (`python training/evaluate.py predict --model <best.pt> --manifest <list of unlabeled images> --out proposals.jsonl --conf 0.25`
  and import as pre-annotations). **Every box is checked by a person.**
- Empty scenes get an **empty .txt** (an explicit negative), not a missing file.
- Pedestrian source tags in `$R/sources.csv` (`key,source`, source = `toy` or `person`):
  one row per session when the whole session is toy or person (`20261120_101500_demo,toy`),
  an image row `<session>/<stem>,person` or a box row `<session>/<stem>:<box index>,toy`
  for mixed images (most specific wins).
- Second review: `python training/dataset_tools.py review-sample --root $R` writes
  `review_sample.csv` (10 % per session). A second team member fills `agree / disagreement /
  resolution`; fix the labels; keep the sheet (it is evidence for the presentation).

### QA, split, YAML, calibration set

```bash
python training/dataset_tools.py check --root $R     # exit 1 on any bad label; writes qa_report.json
python training/dataset_tools.py split --root $R --seed 0
python training/dataset_tools.py yaml  --root $R     # --path /kaggle/input/... when the root moves
python training/dataset_tools.py calib --root $R --n 400
```

- `check` catches class ids out of range, unnormalised (pixel) boxes, zero-size boxes, boxes
  outside the image (xyxy written as cx,cy,w,h), duplicates, orphan labels, unlabeled images,
  and prints boxes per class (target about 150 per class) and pedestrian boxes per source.
- `split` is 70/15/15 by image count, whole session groups only: sessions that share a scene,
  a person or an explicit `group` are one group, so the same scene and the same person never
  appear in two splits. Deterministic for a seed (`split_manifest.json` records everything).
  It refuses to run if any image folder has no `sessions.csv` row.
- `calib` samples 400 images **from the training split** for INT8 calibration (course
  minimum 300) and writes `calib.yaml` whose `val` entry points at them (the IMX exporter
  calibrates on the YAML's val split).

### Pilot training, export, package, run on the car

```bash
pip install -r training/requirements.txt
python training/train_grid.py --data $R/routeguard.yaml --only 0.001:0          # one run
python training/export_imx500.py --summary runs/routeguard/grid_summary.csv --top 1 \
    --calib $R/calib.yaml --data $R/routeguard.yaml
```

Copy `runs/routeguard/<run>/weights/best_imx_model/packerOut.zip` and `labels.txt` to the Pi, then:

```bash
sudo apt install imx500-tools                       # if not done in week 1
imx500-package -i packerOut.zip -o rpk_out/         # writes rpk_out/network.rpk
mkdir -p models/routeguard
cp rpk_out/network.rpk models/routeguard/network.rpk
cp labels.txt          models/routeguard/labels.txt
cat models/routeguard/labels.txt                    # must be CLASSES order (export_imx500.py checks it too)
```

Measure the frame rate and check boxes (service stopped; uploading the network takes tens of seconds):

```bash
python3 training/record_on_car.py --scene fps_check --lighting ceiling --rpk models/routeguard/network.rpk \
    --mode interval --interval-s 0 --count 300 --size 640x480 --notes "week-2 fps measurement"
```

It prints the rate of new IMX500 results; record it with the session id (proposal section 9:
the frame counts of the track filter are converted from it).

### Checks from last term (do all of them in week 2)

1. **Box normalisation and coordinate order.** Ultralytics IMX exports give boxes in input
   pixels, x first, so the reader needs `bbox_normalization=True` and `bbox_order="xy"` (the
   recorder's defaults; the Picamera2 demo flags are `--bbox-normalization --bbox-order xy`).
   Put one object in the left third of the view, record a few frames with `--rpk`, and draw the
   logged box on the saved image:
   ```bash
   python3 - <<'EOF'
   import json, cv2
   row = [json.loads(l) for l in open("data/routeguard_dataset/images/<session>/detections.jsonl") if '"inference": true' in l][-1]
   img = cv2.imread("data/routeguard_dataset/images/" + row["image"]); h, w = img.shape[:2]
   for d in row["detections"]:
       if d["score"] >= 0.25:
           x0, y0, x1, y1 = d["box"]; cv2.rectangle(img, (int(x0*w), int(y0*h)), (int(x1*w), int(y1*h)), (0, 0, 255), 2)
   cv2.imwrite("/tmp/box_check.jpg", img)
   EOF
   ```
   The box must sit on the object, not mirrored or transposed. If it does not, flip one flag at a time.
2. **RGB vs BGR.** Picamera2 `RGB888` arrays are BGR in memory (what OpenCV expects); the
   recorder saves through the request, which handles it. Hold a red object in view and check
   it is red in the saved JPEG. Anywhere we process frames ourselves, convert explicitly.
3. **Demo-room recording**: the first sessions are in the demo room under demo conditions.
4. **Calibration with our own images**: always `data=$R/calib.yaml` (never coco8).
5. **End to end with the pilot model in week 2**, before the full dataset exists.

## Week 3 - bootstrap, grid, quantized choice, thresholds

1. **Bootstrap**: run the pilot model on new recordings, find the gaps (missed classes,
   distances, lighting), record +400, label (pilot-model proposals, human-checked), thin,
   `check`, then **re-split** with the same seed. Repeat to about 1,200 images.
2. **Grid** (six runs, section 9: imgsz 640, epochs 150, patience 30, batch 16, AdamW, cos_lr,
   warmup 3, fliplr 0.0, hsv_v 0.5, mosaic 1.0, close_mosaic 10, seed 0, deterministic;
   lr0 {0.0005, 0.001, 0.002} x freeze {0, 10}):
   ```bash
   python training/train_grid.py --data $R/routeguard.yaml
   # if YOLO11n cannot be exported for some reason: --model yolov8n.pt (fallback)
   ```
   Each finished run is re-validated on val; `runs/routeguard/grid_summary.csv` is rewritten
   after every run, so a killed session loses at most one run (`--skip-done` resumes).
3. **Quantize best + runner-up and pick by QUANTIZED val mAP@0.5:0.95**:
   ```bash
   python training/export_imx500.py --summary runs/routeguard/grid_summary.csv \
       --calib $R/calib.yaml --data $R/routeguard.yaml
   ```
   The quantized mAP is Ultralytics `val` on the `*_imx_model` directory (its ONNX-IMX backend
   runs the MCT-quantized model on the CPU). Needs Linux x86-64, Python 3.10-3.12 and Java >= 17.
   If the export environment conflicts with your training environment, make a separate
   Python 3.11 venv just for `export_imx500.py`.
4. **Predictions on val** for both models of the chosen run (conf 0.001 = the whole PR curve):
   ```bash
   RUN=runs/routeguard/<chosen run>/weights
   python training/evaluate.py predict --model $RUN/best.pt           --manifest $R/val.txt --out results/pred_float_val.jsonl
   python training/evaluate.py predict --model $RUN/best_imx_model    --manifest $R/val.txt --out results/pred_int8_val.jsonl
   ```
5. **Thresholds from the quantized model's val PR curves** (hazards: max F2 with recall >= 0.90;
   markers: max F0.5 with precision >= 0.90; never below 0.25; unmet constraints are flagged
   and the closest achievable point is kept):
   ```bash
   python training/thresholds.py --pred results/pred_int8_val.jsonl --manifest $R/val.txt \
       --detector-version "<chosen run>-int8-$(date +%Y%m%d)" --out results/thresholds.json --plots results/pr
   ```
   Writes `thresholds.json` (contract format), `thresholds_report.json` (P/R/F and flags per
   class) and `results/pr/pr_<class>.png`. The script refuses a `test*` manifest.
6. **Float vs INT8 table**:
   ```bash
   python training/evaluate.py report --pred float=results/pred_float_val.jsonl --pred int8=results/pred_int8_val.jsonl \
       --manifest $R/val.txt --thresholds results/thresholds.json --sources $R/sources.csv \
       --export-summary runs/routeguard/export_summary.json
   ```
   `results/float_vs_int8.md` has mAP@0.5 and mAP@0.5:0.95 for both models, per-class AP/P/R at
   the chosen thresholds, pedestrian recall for toy vs person, and the JSON lists boxes the
   INT8 model misses but the float model finds (presentation examples). The table is computed
   by our matcher (IoU 0.5 greedy, 101-point AP); the Ultralytics val number is shown beside it
   as a cross-check. Small differences between the two are expected (different matching details).
7. **Deploy** the chosen export as in week 2, plus `cp thresholds.json models/routeguard/thresholds.json`.
   The `detector_version` in thresholds.json must name the deployed .rpk.

## Week 5 - frozen test

Freeze the test split before the final evaluation, then never change it:

```bash
python training/dataset_tools.py split --root $R --seed 0 --freeze-test    # writes test.frozen.json
```

Later `split` runs keep `test.txt` byte for byte (they refuse if it was edited), re-split only
train/val, and **exclude** any new session that shares a scene or person with the test split.
The test split is evaluated once, with the thresholds chosen on val:
`evaluate.py predict ... --manifest $R/test.txt` then `evaluate.py report ... --manifest $R/test.txt --thresholds results/thresholds.json --out results/test_eval.json`.

## On-car INT8 evaluation (fallback when the workstation cannot evaluate the export)

The IMX500 cannot be fed image files, so the on-car path evaluates fresh labeled frames:

1. Package and copy each candidate's `.rpk` (best and runner-up) to the Pi.
2. Recreate the **val** scenes (never test scenes) and record with each network into a
   **separate root**, so these frames never enter the training split:
   `python3 training/record_on_car.py --out data/routeguard_oncar_eval --scene <val scene id> --lighting ... --rpk <candidate>.rpk --labels <its labels.txt>`
3. Label the saved frames like any others. Build a manifest (`./images/<session>/<file>.jpg`
   lines in `data/routeguard_oncar_eval/oncar_val.txt`) of the frames that carry a new IMX500
   result (`"inference": true` in `detections.jsonl`; `read_predictions` skips the rest).
4. `python training/evaluate.py report --pred int8=<session>/detections.jsonl --manifest <that manifest>`
   gives the on-car mAP@0.5:0.95. Finish the choice with
   `python training/export_imx500.py --skip-export --quant-map <run>=<value> <run2>=<value2> --calib ... --data ...`.
5. Limitation: the IMX500 result in a frame's metadata can belong to a slightly earlier frame,
   so boxes can lag a moving object. Record this path standing still or slowly and say so.

## Privacy

Images of people stay in `data/` (git-ignored) or the team's private storage and are deleted
after grading unless everyone agrees otherwise. Before sharing any image outside the team:
`python training/dataset_tools.py blur-faces --src <folder> --dst <new folder>` (Haar cascade
from `models/haarcascade_frontalface_default.xml`) and look at every output image: Haar misses
profile and small faces.

## Run tests

```bash
python -m pytest tests/test_training_tools.py -q      # no ultralytics or camera needed; data is synthetic
```
