"""Generate docs/RouteGuard_Complete_Project_Proposal.pdf (revision 3).

Run:  python3 docs/build/build_routeguard_pdf.py

Revision 3 is structured around the ASE-M-2 brief (docs/ASE_M100_project_work.pdf):
the core project is an object detector on the IMX500 with decisions over time, a
threshold justified by the precision/recall curve, a desktop-testable offline demo,
and the deliverables and presentation outline the brief lists. The cloud decision
comparison of revisions 1-2 is kept only as an optional extension.
Earlier revisions are in docs/archive/.
"""
import math
from pathlib import Path

from reportlab.graphics.shapes import Drawing, Line, Polygon, Rect, String
from reportlab.lib import colors
from reportlab.lib.fonts import addMapping
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (CondPageBreak, PageBreak, Paragraph, SimpleDocTemplate,
                                Spacer, Table, TableStyle)

ROOT = Path(__file__).resolve().parents[2]
OUT = str(ROOT / "docs" / "RouteGuard_Complete_Project_Proposal.pdf")
DATE = "12 November 2026"

# ── Fonts: Carlito (metric-compatible with Calibri, as in revision 1) ──
CF = "/usr/share/fonts/truetype/crosextra/"
for n, f in [("Carlito", "Carlito-Regular.ttf"), ("Carlito-Bold", "Carlito-Bold.ttf"),
             ("Carlito-Italic", "Carlito-Italic.ttf"), ("Carlito-BoldItalic", "Carlito-BoldItalic.ttf")]:
    pdfmetrics.registerFont(TTFont(n, CF + f))
pdfmetrics.registerFont(TTFont("Mono", "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"))
addMapping("Carlito", 0, 0, "Carlito"); addMapping("Carlito", 1, 0, "Carlito-Bold")
addMapping("Carlito", 0, 1, "Carlito-Italic"); addMapping("Carlito", 1, 1, "Carlito-BoldItalic")

INK = colors.HexColor("#1b1b1b")
HEAD = colors.HexColor("#dde6ef")
STRIPE = colors.HexColor("#f5f7f9")
RULE = colors.HexColor("#c4ccd4")
BOXF = colors.HexColor("#e8eef5")
BOXS = colors.HexColor("#8a9bb0")
ACC = colors.HexColor("#4b6584")
EXT = colors.HexColor("#9aa5b1")

W = A4[0] - 2 * 2.5 * cm


def st(name, **kw):
    d = dict(fontName="Carlito", fontSize=11, leading=14.5, textColor=INK, spaceAfter=5)
    d.update(kw)
    return ParagraphStyle(name, **d)


S = {
    "title": st("title", fontSize=30, leading=34, spaceAfter=6),
    "sub": st("sub", fontName="Carlito-Italic", fontSize=14, leading=18, spaceAfter=8),
    "h1": st("h1", fontName="Carlito-Bold", fontSize=19, leading=23, spaceBefore=4, spaceAfter=8),
    "h2": st("h2", fontName="Carlito-Bold", fontSize=12.5, leading=16, spaceBefore=8, spaceAfter=2),
    "body": st("body"),
    "small": st("small", fontSize=9.5, leading=12),
    "td": st("td", fontSize=9.5, leading=12, spaceAfter=0),
    "th": st("th", fontName="Carlito-Bold", fontSize=9.5, leading=12, spaceAfter=0),
    "bul": st("bul", leftIndent=18, bulletIndent=4, spaceAfter=2),
    "ref": st("ref", fontName="Carlito-Bold", fontSize=10, leading=12, spaceAfter=0, spaceBefore=3),
    "url": st("url", fontSize=8, leading=10, spaceAfter=1),
}


def P(t, s="body"):
    return Paragraph(t, S[s])


def H1(t):
    return [PageBreak(), P(t, "h1")]


def H2(t):
    return [CondPageBreak(2.5 * cm), P(t, "h2")]


def bullets(items):
    return [Paragraph(t, S["bul"], bulletText="•") for t in items]


def table(head, rows, widths):
    data = [[Paragraph(h, S["th"]) for h in head]]
    data += [[Paragraph(c, S["td"]) for c in r] for r in rows]
    t = Table(data, colWidths=[w * W for w in widths], repeatRows=1)
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), HEAD), ("GRID", (0, 0), (-1, -1), 0.5, RULE),
        ("VALIGN", (0, 0), (-1, -1), "TOP"), ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5), ("LEFTPADDING", (0, 0), (-1, -1), 5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 5),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, STRIPE])]))
    return [t, Spacer(1, 8)]


# ── System diagram: core path solid, optional extension dashed ─────
def diagram():
    d = Drawing(W, 112)

    def box(x, y, w, h, l1, l2, dashed=False):
        d.add(Rect(x, y, w, h, rx=8, ry=8, fillColor=colors.white if dashed else BOXF,
                   strokeColor=EXT if dashed else BOXS, strokeWidth=0.8,
                   strokeDashArray=[3, 2] if dashed else None))
        col = EXT if dashed else INK
        d.add(String(x + w / 2, y + h / 2 + 2, l1, fontName="Carlito-Bold", fontSize=9.5,
                     textAnchor="middle", fillColor=col))
        d.add(String(x + w / 2, y + h / 2 - 9, l2, fontName="Carlito", fontSize=9.5,
                     textAnchor="middle", fillColor=col))

    def arrow(x1, y1, x2, y2, dashed=False):
        c = EXT if dashed else ACC
        d.add(Line(x1, y1, x2, y2, strokeColor=c, strokeWidth=1,
                   strokeDashArray=[3, 2] if dashed else None))
        a = math.atan2(y2 - y1, x2 - x1)
        d.add(Polygon([x2, y2, x2 - 6 * math.cos(a - 0.4), y2 - 6 * math.sin(a - 0.4),
                       x2 - 6 * math.cos(a + 0.4), y2 - 6 * math.sin(a + 0.4)], fillColor=c, strokeColor=c))

    bw, bh = 82, 38
    gap = (W - 5 * bw) / 4
    x = [i * (bw + gap) for i in range(5)]
    y = 4
    box(x[0], y, bw, bh, "IMX500 camera", "YOLO11n, INT8")
    box(x[1], y, bw, bh, "Track filter", "k-of-n, cooldowns")
    box(x[2], y, bw, bh, "State machine", "yield, stop, arrive")
    box(x[3], y, bw, bh, "Safety layers", "PiCar OS, 20 Hz")
    box(x[4], y, bw, bh, "Motors", "steer, drive")
    for i in range(4):
        arrow(x[i] + bw, y + bh / 2, x[i + 1], y + bh / 2)
    box(x[2], 70, bw, bh, "Optional", "cloud decision", dashed=True)
    arrow(x[2] + bw / 2 - 12, y + bh, x[2] + bw / 2 - 12, 70, dashed=True)
    arrow(x[2] + bw / 2 + 12, 70, x[2] + bw / 2 + 12, y + bh, dashed=True)
    d.add(String(x[0], 92, "Runs offline on the car", fontName="Carlito-Italic", fontSize=9, fillColor=ACC))
    d.add(String(x[0], 80, "Detector on the sensor, logic on the Pi", fontName="Carlito-Italic", fontSize=9,
                 fillColor=ACC))
    return d


story = []

# ── Cover ───────────────────────────────────────────────────────────
story += [
    P("AI Powered RouteGuard", "title"),
    P("Project proposal · revision 3: on-camera hazard and marker detection for a PiCar-X courier robot", "sub"),
    P("RouteGuard is an object detection project for the Raspberry Pi AI Camera. We train YOLO11n on images we "
      "record ourselves to detect six small physical objects: toy pedestrians, parcels, barriers, two station "
      "markers and a junction marker. We quantize it and deploy it on the Sony IMX500. The detections drive a "
      "small courier robot: decisions are made over several frames, not frame by frame, so the car yields, "
      "stops at a junction and recognises its destination reliably. Everything required for the demo runs "
      "offline on the car and can be tested on a desk."),
]
story += table(["Proposal detail", "Description"], [
    ["Course", "ASE-M-2 Artificial Intelligence and Software Development (Prof. Dr. Thomas Ewender), "
               "Winter Term 2026/27"],
    ["Task", "Object detection, six classes, deployed on the IMX500 (core requirement)"],
    ["Model", "YOLO11n (Ultralytics), fine-tuned from COCO weights; YOLOv8n as fallback"],
    ["Dataset", "Recorded and labeled by the team: at least 300 images, target 1,000–1,500, YOLO format; "
                "the same images calibrate the INT8 quantization"],
    ["Hardware", "SunFounder PiCar-X v2.0, Raspberry Pi 5 (8 GB), 32 GB microSD, Raspberry Pi AI Camera "
                 "(IMX500), all confirmed on the car"],
    ["Software base", "PiCar OS 3.0.0 on the same car: hardware wrapper, calibration, 20 Hz safety layers"],
    ["Demo", "Offline, on a desk (wheels lifted) and on a tabletop route; dry run in the demo room beforehand"],
    ["Optional extension", "Compare the local decision rules with cloud AI decisions, only after the core is complete"],
    ["Status and date", f"Revised proposal for instructor review | {DATE}. Replaces revisions 1 and 2"],
], [0.24, 0.76])
story += [diagram(), Spacer(1, 2),
          P("Core path in solid boxes: detection on the IMX500, temporal logic and safety on the Pi. The dashed "
            "box is the optional extension and is not needed for the demo.", "small")]

# ── 1 Motivation ────────────────────────────────────────────────────
story += H1("1 Motivation and concept")
story += H2("Problem")
story.append(P("A line-following robot can react to a distance threshold, but it cannot tell a parcel from a "
               "pedestrian, recognise a junction, or know that it has reached the right station. A camera "
               "detector adds that context. Two practical problems come with it: single-frame detections "
               "flicker, and the detector must be quantized to run on an on-sensor accelerator, which costs "
               "accuracy. RouteGuard addresses both on a real robot, with all inference on the IMX500 so the "
               "Raspberry Pi's CPU stays free for control."))
story += H2("Concept")
story.append(P("The car delivers a small parcel from Station A to Station B along a taped route. The IMX500 "
               "detects route objects at camera frame rate. A track filter on the Pi confirms each object over "
               "several frames, and a state machine turns confirmed tracks into actions: yield to a toy "
               "pedestrian, wait at a barrier, stop and look at a junction, and stop at the destination marker. "
               "The existing PiCar OS safety layers stay underneath, so an ultrasonic stop never depends on the "
               "detector."))
story += H2("Questions the project answers")
story += bullets([
    "<b>Q1 Quantization:</b> how much mAP does INT8 quantization for the IMX500 cost on our validation set?",
    "<b>Q2 Decisions over time:</b> how many false and missed events does multi-frame confirmation remove "
    "compared with acting on single frames?",
    "<b>Q3 Precision or recall:</b> which matters more for each class, and which confidence threshold follows "
    "from the precision/recall curve?",
    "<b>Q4 System:</b> does the detector make the courier mission reliable in the demo room?",
])
story.append(P("Each question is answered with measurements in the presentation; none of the answers is assumed "
               "in advance."))

# ── 2 Course requirements ───────────────────────────────────────────
story += H1("2 Course requirements and how RouteGuard meets them")
story.append(P("The table follows the ASE-M-2 brief [6] point by point."))
story += table(["Course requirement", "How RouteGuard meets it", "Section"], [
    ["Build an object detection network and deploy it on the IMX500",
     "Six-class YOLO11n detector, exported for the IMX500 and run on the sensor of the car's AI Camera", "6"],
    ["Use YOLOv8n, YOLO11n or a Sony notebook model", "YOLO11n; YOLOv8n if export problems appear", "6"],
    ["Collect at least part of the dataset yourself",
     "All labeled images are recorded by the team with the car's own camera; only the starting weights are public", "5"],
    ["Testable in a desktop environment",
     "Small physical objects (toy figures, small boxes, toy barriers, printed markers); desk mode with the "
     "wheels lifted and a tabletop route", "3"],
    ["At least 300 labeled images, also used as quantization calibration images",
     "300–500 image pilot, growing to 1,000–1,500; own training images are the calibration set", "5, 6"],
    ["Standard annotation format", "YOLO txt labels with a dataset YAML", "5"],
    ["Decisions over time: smoothing, states, cooldown",
     "k-of-n track confirmation, a state machine with entry and exit conditions, and cooldowns", "7"],
    ["Justify the confidence threshold with the precision/recall curve",
     "Per-class PR curves; recall first for hazards, precision first for markers", "8"],
    ["Train on the workstation, Kaggle or Colab, not on the RasPi",
     "Training on the course Linux workstation, Kaggle or Colab; the Pi only runs the deployed model", "6"],
    ["Deliverables and presentation contents", "Listed one to one", "12"],
], [0.32, 0.56, 0.12])
story += H2("Grading criteria")
story += table(["Criterion", "How we prepare for it"], [
    ["Presentation quality: structure, clarity, visuals, timing",
     "Follows the course's seven-part outline; visuals are PR curves, a float vs quantized table, the state "
     "diagram, sample detections and a short demo video; timed rehearsal in week 8"],
    ["Depth of discussion and reflection",
     "Constraints and limitations (one forward sonar, quantization loss, lighting, small markers), the precision "
     "vs recall decision per class, and what we would do differently, all backed by measured results"],
    ["Project: technical functionality and creativity",
     "An on-sensor detector that controls a real robot mission through temporal decisions, on top of an existing "
     "safety stack"],
    ["Quality of the demo: runs live and works in the demo room",
     "Offline demo, images recorded in the demo room, a dry run there, desk mode as fallback, and a backup video"],
], [0.34, 0.66])

# ── 3 Scope ─────────────────────────────────────────────────────────
story += H1("3 Scope, desktop testability and demo")
story += H2("Desktop setup")
story += bullets([
    "<b>Desk mode:</b> the car stands on a block with its wheels lifted. Objects are placed and moved in front of "
    "the camera; the console shows boxes, confirmed tracks, the current state and the action, and the wheels "
    "respond. This tests detection and decision logic without driving.",
    "<b>Tabletop route:</b> a taped loop of about 1.5–2 m with Station A, Station B and one junction, on a table "
    "or a bounded floor area. The car drives at low speed.",
    "<b>Objects:</b> LEGO or Playmobil figures as pedestrians, small cardboard boxes as parcels, toy barriers or "
    "LEGO blocks as barriers, and printed station and junction markers.",
])
story += H2("Demo")
story.append(P("The demo mission: the operator selects Station B, the car leaves Station A, yields to a toy "
               "pedestrian placed on the route, waits at a barrier until it is removed, stops and looks at the "
               "junction, and stops at Station B. The demo runs offline, so it does not depend on the room's "
               "network. If the floor space is unsuitable, the same scenarios run in desk mode. A recorded video "
               "is kept as a backup."))
story += H2("Scope")
story += table(["Included", "Outside the scope"], [
    ["Six-class detector on the IMX500, trained on our own images", "Learned inference on the Pi CPU; training on the Pi"],
    ["Temporal decision logic and a mission state machine", "Real roads, unrestricted building navigation, certification"],
    ["Tabletop route, fixed stations, controlled lighting variations", "Obstacle detours or autonomous mapping"],
    ["Low-speed, supervised trials", "Real people as pedestrians in the dataset (avoids faces and consent issues)"],
    ["Optional cloud decision comparison after the core is done", "Continuous cloud control of steering or motor timing"],
], [0.5, 0.5])
story += H2("Assumptions")
story.append(P(f"Confirmed on the car on {DATE}: Raspberry Pi 5 Model B with 8 GB RAM, a 32 GB microSD card, the "
               "IMX500 AI Camera detected by rpicam-hello, and Sony's IMX500 model packages installed. PiCar OS "
               "3.0.0 [7] already runs on this car and provides the hardware wrapper, calibration, phone console "
               "and safety layers. Its CPU detector (SSD-MobileNet) is replaced by the IMX500 detector. Team size "
               "and the course deadline remain to be confirmed. The detailed IMX500 pipeline follows the "
               "instructions the course provides."))

# ── 4 Classes ───────────────────────────────────────────────────────
story += H1("4 Detection classes and system components")
story += H2("Classes")
story += table(["Class", "Physical object", "Role in the mission", "Cost of an error"], [
    ["pedestrian", "LEGO or Playmobil figure", "Yield while on the route", "Missed: car drives on (worst case)"],
    ["barrier", "Toy barrier or LEGO block wall", "Wait until removed, then request help", "Missed: car relies on sonar only"],
    ["parcel", "Small cardboard box", "Treated as an obstacle on the route; logged", "Missed: as barrier, less likely to matter"],
    ["station_a", "Printed marker A", "Start position check", "False: wrong start state"],
    ["station_b", "Printed marker B", "Destination: stop and report arrival", "False: mission ends early"],
    ["junction", "Printed junction marker", "Stop, look left and right, continue", "False: unnecessary stop"],
], [0.14, 0.24, 0.32, 0.30])
story.append(P("Empty scenes and distractor objects (other toys, cables, cups) are recorded as negatives."))
story += H2("Components")
story += table(["Component", "What it does"], [
    ["IMX500 detector", "Runs YOLO11n on the camera sensor; the Pi receives boxes, classes and scores in the frame metadata."],
    ["Track filter", "Matches detections across frames and confirms or drops tracks (section 7)."],
    ["Mission state machine", "Turns confirmed tracks, line state and range into actions (section 7)."],
    ["Line following", "Three grayscale channels follow the tape at a bounded low speed; route loss stops the car."],
    ["PiCar OS safety layers", "Collision guard (stopping distance and time-to-collision), edge guard, emergency stop "
                               "and watchdogs; they override every decision."],
    ["CornerWatch", "At a junction: stop, pan left and right, require no confirmed hazard, then continue."],
    ["YieldSense", "Waits while a pedestrian track is confirmed in the route region and for a cooldown after it leaves."],
    ["StopLine Inspector", "Logs every event with image, time, tracks, sensor values, state and model version."],
    ["Operator console", "PiCar OS phone app: start mission, show detections and state, emergency stop."],
], [0.26, 0.74])

# ── 5 Dataset ───────────────────────────────────────────────────────
story += H1("5 Dataset and annotation")
story += H2("Collection plan")
story.append(P("All images are recorded with the car's own AI Camera at the car's viewing height, so training "
               "images match what the deployed model sees. Recording starts in the demo room under demo "
               "conditions (background, light, distance), as the course recommends, and also covers mixed "
               "backgrounds: models trained on plain backgrounds were the most common failure last term."))
story += table(["Stage", "Images", "Purpose"], [
    ["Pilot", "300–500", "Course minimum, first training run, first IMX500 export end to end"],
    ["Bootstrap", "+ 300–600", "Train, find the gaps (missed classes, distances, lighting), record more"],
    ["Final", "1,000–1,500", "Final training, validation and frozen test split"],
], [0.18, 0.18, 0.64])
story += H2("Variation")
story += bullets([
    "Distances from about 10 cm to 1.5 m, so small markers far away and close-up figures are both covered.",
    "Several backgrounds (demo room, desk, floor, cluttered shelf), lighting levels and times of day.",
    "Partial occlusion, several objects in one image, objects at the image edge, and empty scenes.",
    "Images recorded while driving (motion blur) as well as standing still.",
])
story += H2("Annotation and quality control")
story.append(P("Boxes are labeled in YOLO txt format with a dataset YAML. To label faster, box proposals come from "
               "SAM [8] or from an early model, and every box is checked and corrected by a person. A second team "
               "member reviews a sample of the labels; disagreements are recorded and resolved. Adjacent video "
               "frames are thinned so near-duplicates do not inflate the dataset."))
story += H2("Splits")
story.append(P("About 70 percent training, 15 percent validation and 15 percent test, split by recording session "
               "and scene so the same scene never appears in two splits. The test split is frozen before the final "
               "evaluation and never used for tuning. The quantization calibration set is drawn from the training "
               "split. Synthetic augmentation is used in training only."))

# ── 6 Model ─────────────────────────────────────────────────────────
story += H1("6 Training, quantization and IMX500 deployment")
story += H2("Training")
story.append(P("YOLO11n is one of the two Ultralytics models that can be exported to the IMX500; YOLOv8n is the "
               "fallback. [4] We use two-stage training as the course recommends: start from COCO-pretrained "
               "weights, then fine-tune on our own images. Input size is the export default of 640 × 640; we check "
               "that distant markers stay detectable. Seeds, augmentation, class mapping, optimizer, learning-rate "
               "schedule, checkpoints and software versions are recorded. Training runs on the course Linux "
               "workstation, Kaggle or Colab, never on the Raspberry Pi."))
story += H2("Quantization and export")
story.append(P("IMX500 export is INT8 post-training quantization only, built on Sony's Model Compression Toolkit. "
               "[4, 5] Our own training images are passed as the calibration data (the export's data= argument), "
               "so the quantization ranges match the demo scenes. The export produces packerOut.zip and "
               "labels.txt; imx500-package on the Raspberry Pi turns them into an .rpk file that Picamera2's IMX500 "
               "helper loads onto the camera. Detections come back in each frame's metadata. [3]"))
story += H2("Float vs quantized evaluation")
story.append(P("Both the float model and the quantized model are evaluated on the same validation set. The "
               "presentation reports mAP@0.5 and mAP@0.5:0.95 for each, per-class precision and recall at the "
               "chosen thresholds, and examples the quantized model misses but the float model finds."))
story += table(["Model", "mAP@0.5", "mAP@0.5:0.95", "Notes"], [
    ["YOLO11n float (PyTorch)", "measured", "measured", "Upper bound"],
    ["YOLO11n INT8 on the IMX500", "measured", "measured", "Deployed model; difference is the quantization cost"],
], [0.30, 0.15, 0.17, 0.38])
story += H2("Checks from last term")
story += bullets([
    "Boxes in the wrong place: check the demo flags for box normalization and coordinate order.",
    "Check the colour order (RGB or BGR) wherever we process frames ourselves.",
    "Run the whole pipeline end to end with the pilot model in week 2, before the full dataset exists.",
])

# ── 7 Decisions over time ───────────────────────────────────────────
story += H1("7 System logic: decisions over time")
story += H2("Track filter")
story.append(P("Detections of the same class are matched across frames by box overlap. A track is <b>confirmed</b> "
               "after it appears in k of the last n frames (initially 3 of 5) and <b>dropped</b> after m missed "
               "frames (initially 5). Only confirmed tracks can change the car's state. A short hold after a drop "
               "stops the state from flickering when a detection blinks out for one frame. k, n and m are tuned on "
               "validation recordings."))
story += H2("Mission state machine")
story += table(["State", "Entered when", "Behaviour", "Left when"], [
    ["SELF_CHECK", "Mission starts", "Check sensors, calibration, IMX500 model loaded and producing detections",
     "All checks pass (else FAULT)"],
    ["FOLLOW_ROUTE", "Checks pass, or a wait ends", "Follow the tape at low speed", "A confirmed track or route loss"],
    ["YIELD", "Confirmed pedestrian in the route region", "Stop", "Pedestrian absent for the cooldown (initially 1.5 s)"],
    ["BLOCKED", "Confirmed barrier or parcel on the route", "Stop and wait",
     "Object gone for the cooldown; after 20 s, REQUEST_HELP"],
    ["JUNCTION", "Confirmed junction marker close enough (box size)", "Stop, pan left and right, look for hazards",
     "No confirmed hazard; marker ignored for 5 s afterwards"],
    ["ARRIVED", "Station B marker confirmed for 1 s and close enough", "Stop, announce, log", "Operator ends the mission"],
    ["FAULT / REQUEST_HELP", "Sensor or detector failure, route lost, or a wait times out", "Stop and notify the operator",
     "Operator action"],
], [0.17, 0.27, 0.29, 0.27])
story.append(P("Cooldowns stop the same marker or figure from triggering again immediately. All times are initial "
               "values that are tuned on validation recordings."))
story += H2("Safety underneath")
story.append(P("The state machine can only slow or stop the car more than the safety layers allow, never less. "
               "PiCar OS blocks forward motion inside danger_distance + 0.3 × speed cm and brakes when "
               "time-to-collision falls below 0.7 s. These are uncalibrated defaults. We measure command-to-stop "
               "distance on the demo surface at the speeds we use and set the threshold from "
               "d_stop ≥ v × t_local + d_brake + margin. A software stop cannot guarantee power removal if the Pi "
               "freezes, so the battery switch stays within reach. Tests start with the wheels lifted, then on a "
               "bounded table or floor area away from edges and stairs. The Pi 5 on this car idled at 82–86 °C "
               "without a fan; an active cooler is fitted before trials."))

# ── 8 Threshold ─────────────────────────────────────────────────────
story += H1("8 Confidence threshold: precision or recall?")
story.append(P("The answer differs by class, so RouteGuard uses per-class thresholds chosen on the validation PR "
               "curves of the <b>quantized</b> model, because that is the model that runs in the demo."))
story += table(["Classes", "What matters more", "Why", "How the threshold is chosen"], [
    ["pedestrian, barrier, parcel", "Recall",
     "A missed pedestrian means the car drives on. A false alarm only costs a short stop, and the k-of-n filter "
     "removes most single-frame false positives.",
     "Lowest threshold that still gives acceptable precision, at an initial target recall of 0.95 on validation"],
    ["station_a, station_b, junction", "Precision",
     "A false Station B ends the mission early; a false junction causes an unnecessary stop. A missed marker is "
     "seen again a few frames later as the car approaches.",
     "Threshold with an initial target precision of 0.95 on validation"],
], [0.20, 0.13, 0.40, 0.27])
story.append(P("The presentation shows the PR curve for each class with the chosen operating point marked, and "
               "the precision and recall at that point on the test set. We do not run the demo with a very low "
               "threshold: the k-of-n filter is the tool for recall, not a near-zero threshold. If the targets "
               "cannot be reached, we report the achieved values and the trade-off we chose."))

# ── 9 Evaluation ────────────────────────────────────────────────────
story += H1("9 Evaluation plan")
story += table(["Level", "Measures"], [
    ["Detector", "Per-class precision, recall, mAP@0.5 and mAP@0.5:0.95 for the float and the quantized model; PR "
                 "curves; confusion between classes; failure cases such as distant markers and occluded figures."],
    ["Decisions over time", "False events per minute and missed events with and without the track filter, on the same "
                            "recordings; delay from an object appearing to a confirmed track."],
    ["Scenarios", "At least 10 trials each: pedestrian crosses, pedestrian stands on the route, barrier placed and "
                  "removed, junction, arrival, empty route (no false stops). Success rate with denominators."],
    ["Mission and demo", "At least 9 successful deliveries out of 10 nominal trials, with no collisions, on the "
                         "tabletop route in demo-room conditions. This is a target to be measured, not a promise."],
    ["Runtime", "IMX500 detection rate, Pi CPU load and temperature compared with PiCar OS's CPU detector, "
                "detection-to-action latency."],
], [0.22, 0.78])
story.append(P("Results from repeated runs on the same route are not independent environments, so we report the "
               "number of trials with every figure. Low collision counts on a tabletop route do not establish "
               "real-world safety."))

# ── 10 Constraints ──────────────────────────────────────────────────
story += H1("10 Constraints, limitations and risks")
story += H2("Known constraints")
story += bullets([
    "<b>Sensing:</b> one forward ultrasonic beam (about ±15°) and a camera with a limited field of view; nothing "
    "covers the sides or rear.",
    "<b>Quantization:</b> INT8 on the IMX500 costs some accuracy, especially on small, distant markers.",
    "<b>Data:</b> a toy-scale scene with a few hundred to about 1,500 images; the model will not generalise to "
    "objects or rooms it has not seen.",
    "<b>Monocular camera:</b> distance to a detected object is only estimated from box size.",
    "<b>Safety:</b> an educational prototype on a toy car, not a certified system.",
])
story += H2("Risks")
story += table(["Risk", "Mitigation"], [
    ["Demo-room conditions differ from training data", "Record in the demo room from the start; dry run before the demo"],
    ["Too little data for small or rare classes", "Bootstrap from the gaps; report per-class results honestly"],
    ["Large quantization loss", "Own images as calibration set; adjust input size or merge classes; report the gap"],
    ["IMX500 export or box-format errors", "End-to-end export in week 2; check box flags and RGB or BGR order"],
    ["Pi overheating", "Active cooler; detection on the IMX500 removes the main CPU load"],
    ["Robot does not stop in time", "Calibrated stopping distance, low speed, wheels-lifted tests, battery switch in reach"],
    ["Evaluation leakage", "Split by session and scene; freeze the test split; report all failed runs"],
    ["Time runs out", "The optional extension starts only after the core is complete"],
], [0.38, 0.62])
story += H2("What we would expect to do differently")
story.append(P("This section of the presentation is written from the measured results. Candidates we already "
               "expect to discuss: more distant and low-light images, fewer or merged marker classes if they are "
               "confused, and a second ultrasonic or a scanning sonar for side coverage."))

# ── 11 Optional extension ───────────────────────────────────────────
story += H1("11 Optional extension: cloud decision comparison")
story.append(P("This extension keeps the research idea of revisions 1 and 2. It starts only after the core "
               "(sections 4–9) meets its targets, it is not needed for the demo, and the course grade does not "
               "depend on it."))
story += H2("Idea")
story.append(P("Replace the local state machine's decision at junction and ambiguous events with a cloud decision "
               "and compare three modes on the same frozen event recordings: <b>A</b> local rules (the core), "
               "<b>B</b> an external multimodal AI API (the existing Azure OpenAI gpt-5.4-mini deployment of "
               "PiCar OS), and <b>C</b> a small fusion MLP trained from scratch on our track and sensor features and "
               "served from an Azure ML managed online endpoint. [9]"))
story += H2("Rules that keep it safe")
story += bullets([
    "The robot is stopped while it waits for a cloud decision; the cloud never controls speed, steering or motor timing.",
    "Responses may only contain allow-listed actions: FOLLOW_ROUTE, STOP, WAIT_AND_RECHECK, SCAN_LEFT, SCAN_RIGHT, "
    "REACQUIRE_ROUTE, ARRIVED, REQUEST_HELP.",
    "Each request carries a request ID and mission epoch; late, duplicate, stale or malformed responses are rejected. "
    "The initial deadline is 3 s.",
    "Local safety layers and confirmed hazards override every cloud decision.",
])
story += H2("Measures and cost")
story.append(P("Macro F1 and per-action recall on frozen event packets, decision latency (p50 and p95), timeout "
               "rate, and cost per mission. Cost is estimated as training hours × rate + serving hours × rate + "
               "API usage; managed endpoints cost money while idle, so they are created only for test windows and "
               "deleted afterwards. [10] The Azure for Students subscription that PiCar OS already uses is "
               "sufficient; no paid resource is created until the extension starts."))

# ── 12 Plan and deliverables ────────────────────────────────────────
story += H1("12 Work plan, deliverables and presentation")
story.append(P("Eight weeks, mapped to the course deadline once it is confirmed. Weeks 1–5 deliver the complete "
               "course project; weeks 6–7 are the optional extension or more data and robustness."))
story += table(["Week", "Work", "Exit evidence"], [
    ["1", "Car setup and calibration; stock IMX500 model via Picamera2; props and markers; demo-room photos",
     "Stock detector on the IMX500; props ready"],
    ["2", "Record and label a 300–500 image pilot; first YOLO11n fine-tune; first export and run on the IMX500",
     "Own model running on the car"],
    ["3", "Bootstrap data; float vs quantized evaluation; PR curves and thresholds", "Versioned dataset, mAP table, thresholds"],
    ["4", "Track filter, state machine, desk mode, tabletop route, stopping-distance calibration",
     "Full mission in desk mode and on the route"],
    ["5", "Scenario trials, frozen test evaluation, results", "Results tables; core complete"],
    ["6–7", "Optional extension, or more data and robustness if core targets are not met", "Extension results or improved core"],
    ["8", "Dry run in the demo room, presentation, AI tool statement, documentation, rehearsal", "Submission and demo"],
], [0.09, 0.61, 0.30])
story += H2("Deliverables (as listed in the course brief)")
story += bullets([
    "Trained model and deployment files for the IMX500: packerOut.zip, labels.txt and the .rpk package, plus the "
    "float checkpoint.",
    "Source code and documentation (GitHub or ZIP): IMX500 reader, track filter, state machine, logging, "
    "training and export scripts, and the labeled dataset with its YAML and split manifests.",
    "Statement on AI tool use: which tools we used and for what. Every team member can explain the system and code.",
    "Presentation (PPT or PDF) as outlined below, and the system demo after a dry run in the demo room.",
])
story += H2("Presentation outline (the seven parts the brief requires)")
story += table(["Part", "Content"], [
    ["1 Motivation and concept", "Why a courier robot needs detection; the concept and the system diagram"],
    ["2 Dataset and training setup", "Classes, props, recording plan, numbers per class, labeling, splits, training settings"],
    ["3 Technical pipeline", "Training → INT8 quantization → IMX500 package → Picamera2 → track filter → state machine → safety"],
    ["4 Evaluation and results", "Detector metrics, temporal-filter results, scenario success rates, runtime"],
    ["5 Float vs quantized and the threshold", "mAP table, PR curves with operating points, precision vs recall decision"],
    ["6 Constraints and limitations", "Sensing, quantization, data, monocular distance, safety"],
    ["7 Improvements and outlook", "What we would do differently; the extension results if done"],
], [0.32, 0.68])

# ── 13 Responsible operation + references ───────────────────────────
story += H1("13 Responsible operation and references")
story += H2("Images and data")
story.append(P("The dataset uses toy figures, not people, so it contains no faces or personal data. If a person "
               "appears in the background by accident, the image is removed. Credentials for the optional "
               "extension stay outside source control."))
story += H2("AI tool use")
story.append(P("We record which AI tools assisted coding, labeling, writing or debugging and what we checked "
               "ourselves; this record becomes the course's AI tool statement. Results are reported only when "
               "run logs support them."))
story += H2("References")
refs = [
    ("SunFounder PiCar-X documentation", "Hardware, Python examples, ultrasonic sensing, line tracking, camera control.",
     "https://docs.sunfounder.com/projects/picar-x-v20/en/latest/"),
    ("SunFounder PiCar-X calibration", "Floor-line and cliff calibration procedure.",
     "https://docs.sunfounder.com/projects/picar-x-v20/en/latest/python/python_calibrate.html"),
    ("Raspberry Pi AI Camera documentation", "IMX500 on-sensor inference, imx500-package (.rpk), Picamera2 IMX500 helper.",
     "https://www.raspberrypi.com/documentation/accessories/ai-camera.html"),
    ("Ultralytics: Sony IMX500 export", "YOLOv8n and YOLO11n export with format=\"imx\", INT8 quantization, "
     "calibration data, output files.", "https://docs.ultralytics.com/integrations/sony-imx500/"),
    ("Sony Model Compression Toolkit", "Quantization library used for IMX500 export.",
     "https://github.com/sony/model_optimization"),
    ("ASE-M-2 project examples and requirements", "Course brief, Prof. Dr. Thomas Ewender, Winter Term 2026/27.",
     "docs/ASE_M100_project_work.pdf"),
    ("PiCar OS 3.0.0 documentation", "Software base on the same car: safety layers, hardware wrapper, calibration.",
     "docs/PiCar_OS_Documentation.pdf and docs/RESEARCH.md"),
    ("Kirillov et al., Segment Anything", "ICCV 2023; used for box proposals during labeling.",
     "https://arxiv.org/abs/2304.02643"),
    ("Microsoft Learn: managed online endpoints", "Optional extension: deploying a custom model with scoring code.",
     "https://learn.microsoft.com/en-us/azure/machine-learning/how-to-deploy-managed-online-endpoints"),
    ("Microsoft Learn: online endpoint costs", "Optional extension: costs of provisioned deployments.",
     "https://learn.microsoft.com/en-us/azure/machine-learning/how-to-view-online-endpoints-costs?view=azureml-api-2"),
]
for i, (t, d, u) in enumerate(refs, 1):
    story += [P(f"[{i}] {t}", "ref"), P(d, "small"), P(u, "url")]
story.append(Spacer(1, 6))
story.append(P("Dataset sizes, thresholds, timings and targets in this proposal are initial plans and are "
               "confirmed through pilot experiments before the final evaluation.", "small"))


def on_page(c, doc):
    c.saveState()
    c.setFont("Carlito-Bold", 8.5)
    c.setFillColor(INK)
    c.drawString(2.5 * cm, A4[1] - 1.5 * cm, "ROUTEGUARD  |  PROJECT PROPOSAL  ·  REVISION 3")
    c.setFont("Carlito", 8.5)
    c.drawString(2.5 * cm, 1.4 * cm, "ASE-M-2  |  Winter Term 2026/27")
    c.setFont("Carlito", 10)
    c.drawRightString(A4[0] - 2.5 * cm, 1.4 * cm, f"Object detection on the IMX500    {doc.page}")
    c.restoreState()


doc = SimpleDocTemplate(OUT, pagesize=A4, leftMargin=2.5 * cm, rightMargin=2.5 * cm,
                        topMargin=2.1 * cm, bottomMargin=2.2 * cm,
                        title="AI Powered RouteGuard - Project Proposal (revision 3)",
                        author="RouteGuard team", subject="ASE-M-2 project proposal")
doc.build(story, onFirstPage=on_page, onLaterPages=on_page)
print(f"PDF written to {OUT}")
