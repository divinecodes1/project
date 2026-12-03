"""Generate docs/RouteGuard_Complete_Project_Proposal.pdf (revision 2).

Run:  python3 docs/build/build_routeguard_pdf.py

Revision 2 aligns the proposal with the ASE-M-2 brief (docs/ASE_M100_project_work.pdf):
object detector deployed on the IMX500, self-collected dataset (>= 300 images),
float vs quantized mAP, decisions over time, threshold from the precision/recall curve.
It also aligns facts with PiCar OS (docs/PiCar_OS_Documentation.pdf, README.md).
Revision 1 is kept in docs/archive/.
"""
from pathlib import Path

from reportlab.graphics.shapes import Drawing, Line, Polygon, Rect, String
from reportlab.lib import colors
from reportlab.lib.fonts import addMapping
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (CondPageBreak, KeepTogether, PageBreak, Paragraph,
                                SimpleDocTemplate, Spacer, Table, TableStyle)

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
NEW = colors.HexColor("#eef6ee")

W = A4[0] - 2 * 2.5 * cm


def st(name, **kw):
    d = dict(fontName="Carlito", fontSize=11, leading=14.5, textColor=INK, spaceAfter=5)
    d.update(kw)
    return ParagraphStyle(name, **d)


S = {
    "title": st("title", fontSize=30, leading=34, spaceBefore=0, spaceAfter=6),
    "sub": st("sub", fontName="Carlito-Italic", fontSize=14, leading=18, spaceAfter=6),
    "h1": st("h1", fontName="Carlito-Bold", fontSize=19, leading=23, spaceBefore=4, spaceAfter=8),
    "h2": st("h2", fontName="Carlito-Bold", fontSize=12.5, leading=16, spaceBefore=8, spaceAfter=2),
    "body": st("body"),
    "small": st("small", fontSize=9.5, leading=12),
    "td": st("td", fontSize=9.5, leading=12, spaceAfter=0),
    "th": st("th", fontName="Carlito-Bold", fontSize=9.5, leading=12, spaceAfter=0),
    "bul": st("bul", leftIndent=18, bulletIndent=4, spaceAfter=2),
    "code": st("code", fontName="Mono", fontSize=8.6, leading=11, spaceAfter=6),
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


def code(text):
    esc = text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    return Paragraph(esc.replace(" ", "&nbsp;").replace("\n", "<br/>"), S["code"])


def table(head, rows, widths, highlight=()):
    data = [[Paragraph(h, S["th"]) for h in head]]
    data += [[Paragraph(c, S["td"]) for c in r] for r in rows]
    t = Table(data, colWidths=[w * W for w in widths], repeatRows=1)
    cmds = [("BACKGROUND", (0, 0), (-1, 0), HEAD), ("GRID", (0, 0), (-1, -1), 0.5, RULE),
            ("VALIGN", (0, 0), (-1, -1), "TOP"), ("TOPPADDING", (0, 0), (-1, -1), 4),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 5), ("LEFTPADDING", (0, 0), (-1, -1), 5),
            ("RIGHTPADDING", (0, 0), (-1, -1), 5),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, STRIPE])]
    for r in highlight:
        cmds.append(("BACKGROUND", (0, r + 1), (-1, r + 1), NEW))
    t.setStyle(TableStyle(cmds))
    return [t, Spacer(1, 8)]


# ── Architecture diagram ────────────────────────────────────────────
def diagram():
    d = Drawing(W, 128)

    def box(x, y, w, h, l1, l2):
        d.add(Rect(x, y, w, h, rx=8, ry=8, fillColor=BOXF, strokeColor=BOXS, strokeWidth=0.8))
        d.add(String(x + w / 2, y + h / 2 + 2, l1, fontName="Carlito-Bold", fontSize=9.5, textAnchor="middle"))
        d.add(String(x + w / 2, y + h / 2 - 9, l2, fontName="Carlito", fontSize=9.5, textAnchor="middle"))

    def arrow(x1, y1, x2, y2, label=None):
        d.add(Line(x1, y1, x2, y2, strokeColor=ACC, strokeWidth=1))
        import math
        a = math.atan2(y2 - y1, x2 - x1)
        p = [x2, y2, x2 - 6 * math.cos(a - 0.4), y2 - 6 * math.sin(a - 0.4),
             x2 - 6 * math.cos(a + 0.4), y2 - 6 * math.sin(a + 0.4)]
        d.add(Polygon(p, fillColor=ACC, strokeColor=ACC))
        if label:
            d.add(String((x1 + x2) / 2, (y1 + y2) / 2 + 4, label, fontName="Carlito", fontSize=8.5,
                         textAnchor="middle", fillColor=ACC))

    bw, bh = 80, 36
    gap = (W - 5 * bw) / 4
    x = [i * (bw + gap) for i in range(5)]
    box(x[0], 47, bw, bh, "IMX500 camera", "YOLO11n detector")
    box(x[1], 47, bw, bh, "Raspberry Pi 5", "tracks, sensors")
    box(x[2], 47, bw, bh, "Decision mode", "A · B · C")
    box(x[3], 92, bw, bh, "B External", "AI API")
    box(x[3], 2, bw, bh, "C Custom fusion", "API, Azure ML")
    box(x[4], 47, bw, bh, "Pi validator", "local safety")
    arrow(x[0] + bw, 65, x[1], 65)
    arrow(x[1] + bw, 65, x[2], 65)
    arrow(x[2] + bw, 75, x[3], 104)
    arrow(x[2] + bw, 55, x[3], 26)
    arrow(x[2] + bw, 65, x[4], 65)
    arrow(x[3] + bw, 104, x[4], 75)
    arrow(x[3] + bw, 26, x[4], 55)
    return d


story = []

# ── Cover ───────────────────────────────────────────────────────────
story += [
    P("AI Powered RouteGuard", "title"),
    P("Complete project proposal · revision 2: on-camera detection and cloud AI decisions "
      "for a PiCar-X indoor courier robot", "sub"),
    P("We propose an indoor robot car that uses camera images, ultrasonic distance, floor-line sensors, and "
      "mission context to complete a marked route between stations. A YOLO11n object detector, fine-tuned on "
      "images we record ourselves and quantized to INT8, runs on the Sony IMX500 inside the Raspberry Pi AI "
      "Camera. Its detections, smoothed over several frames, feed one of three decision modes: local rules, "
      "an external AI API, or a custom fusion model served from Azure. The Raspberry Pi runs no learned model "
      "on its CPU; it gathers evidence and executes only validated behavior."),
]
story += table(["Proposal detail", "Description"], [
    ["Course", "ASE-M-2 Artificial Intelligence and Software Development (Prof. Dr. Thomas Ewender), "
               "Winter Term 2026/27"],
    ["Platform", "SunFounder PiCar-X v2.0 with a Raspberry Pi 5 Model B, 8 GB RAM (confirmed on the car)"],
    ["Storage", "32 GB microSD card, 29 GB usable (confirmed on the car)"],
    ["Camera", "Raspberry Pi AI Camera with Sony IMX500 (detected by rpicam-hello as imx500, 4056 × 3040). "
               "Runs the project detector on the sensor"],
    ["Software base", "PiCar OS 3.0.0 on the same car: hardware wrapper, calibration and 20 Hz safety layers"],
    ["Operating domain", "Low-speed, supervised indoor route between Station A and Station B"],
    ["AI deployment", "Detector: YOLO11n on the IMX500 (course requirement). Decisions: local rules, external "
                      "AI API, or custom Azure-hosted fusion API"],
    ["Status and date", f"Revised proposal for instructor review | {DATE}. Revision 2 replaces the "
                        "cloud-only revision 1 of the same date"],
], [0.24, 0.76])
story += [diagram(), Spacer(1, 2),
          P("Detections come from the IMX500, not the Pi CPU. Mode A decides on the Pi; modes B and C are "
            "called over HTTPS only at events. Every decision passes the Pi validator and the local safety layers.",
            "small"), Spacer(1, 4)]
story.append(P("The research contribution has two parts. The first is the course core: a self-collected "
               "dataset, a detector deployed on the IMX500, a float versus quantized comparison, decisions "
               "over time, and a confidence threshold chosen from the precision/recall curve. The second is a "
               "controlled comparison of three decision systems that share the same detector, sensors, route, "
               "action contract and safety controller. The proposal makes no claim of human-level intelligence "
               "or road-vehicle safety."))

# ── 1 Rationale ─────────────────────────────────────────────────────
story += H1("1 Project rationale and objectives")
story += H2("Problem")
story.append(P("A line-following robot can react to distance thresholds but cannot reliably distinguish a "
               "parcel from a person, interpret a junction, or resolve conflicting evidence. A camera-based "
               "detector adds that context, but single-frame detections flicker, and quantizing a detector for "
               "an on-sensor accelerator costs accuracy. Cloud AI can add higher-level judgement, but its "
               "recommendations may be wrong or delayed. RouteGuard investigates how far on-sensor detection "
               "and cloud decisions improve mission behavior while immediate stopping remains independent of "
               "network responses."))
story += H2("Project goal")
story.append(P("Build and evaluate a robot that delivers a lightweight parcel along a marked indoor route, "
               "detects route objects on the IMX500, pauses at uncertain events, combines detections with "
               "sensor evidence through one of three decision modes, and executes only locally permitted "
               "actions."))
story += bullets([
    "Integrate on-sensor detection, ultrasonic ranging, three grayscale channels, camera pan and tilt, "
    "steering and drive control, reusing the PiCar OS hardware layer and calibration. [1, 2, 11]",
    "Record and label our own dataset (at least 300 images, YOLO format) under demo-room conditions.",
    "Fine-tune YOLO11n from COCO-pretrained weights, quantize it with our own images as the calibration set, "
    "and deploy it on the IMX500. [4, 8]",
    "Make decisions over time: multi-frame track confirmation, a mission state machine, and cooldowns.",
    "Choose per-class confidence thresholds from the precision/recall curve and justify the trade-off.",
    "Implement two interchangeable cloud adapters with a common request and response schema; train the fusion "
    "action classifier from random initialization and serve it from Azure ML behind an authenticated API.",
    "Implement CornerWatch, YieldSense, RouteHealth recovery, and StopLine Inspector.",
    "Measure detection quality (float and quantized), decision quality, mission completion, latency, "
    "availability, and cost.",
])
story += H2("Research questions")
story.append(P("RQ1: How much detection accuracy does INT8 quantization for the IMX500 cost on our validation "
               "set, and how much of it does multi-frame smoothing recover at the event level? RQ2: How do local "
               "rules, external API AI and custom API AI differ in action quality and mission success on the same "
               "held-out scenarios? RQ3: Does synchronized sensor context improve decisions over detections "
               "alone? RQ4: What latency, data, and hosting trade-offs arise for the two cloud modes?"))
story += H2("Hypotheses")
story.append(P("H1: Quantization lowers mAP measurably but slightly, and multi-frame confirmation reduces spurious "
               "and missed events compared with single-frame decisions. H2: Adding sensor context improves action "
               "accuracy on ambiguous scenes. H3: An event-triggered design reduces cloud calls relative to a fixed "
               "polling reference. H4: The local controller rejects stale or invalid outputs in all injected "
               "protocol-failure tests. These are testable hypotheses, not promised outcomes."))

# ── 2 Course alignment ──────────────────────────────────────────────
story += H1("2 Course requirements and how RouteGuard meets them")
story.append(P("Revision 1 ran all learned inference in the cloud and did not deploy a model on the IMX500. "
               "Revision 2 makes the course requirements the core of the project and keeps the cloud comparison "
               "as the extension. The table maps each requirement of the ASE-M-2 brief [10] to this proposal."))
story += table(["Course requirement", "How RouteGuard meets it", "Section"], [
    ["Build an object detection network and deploy it on the IMX500",
     "YOLO11n detector exported to the IMX500 format, packaged as an .rpk and run on the sensor; "
     "the Pi reads detections from the camera metadata", "9"],
    ["Use YOLOv8n, YOLO11n or a Sony notebook model",
     "YOLO11n (Ultralytics); YOLOv8n is the fallback if export problems appear", "9"],
    ["Collect at least part of the dataset yourself",
     "All labeled training and validation images are recorded by the team on the route; public COCO "
     "weights are only the starting point", "8"],
    ["At least 300 labeled images, standard annotation format",
     "300–500 image pilot, growing to about 1,000–1,500; YOLO txt labels; own images are also the "
     "quantization calibration set", "8"],
    ["Testable in a desktop environment",
     "Toy figures, small parcels, barrier blocks and printed station and junction markers on a tabletop "
     "or floor route; the detector can be shown on a desk without driving", "3"],
    ["Decisions over time, not boxes frame by frame",
     "k-of-n track confirmation, mission state machine, stop-line and yield cooldowns, YieldSense "
     "multi-frame approach check", "7, 9"],
    ["Justify the confidence threshold with the precision/recall curve",
     "Per-class PR curves on validation; recall-first for person and barrier, precision-first for markers", "9, 12"],
    ["Deliverables: model and IMX500 files, code and documentation, AI tool statement, presentation, demo",
     "Listed one to one in the deliverables, including float vs quantized mAP and a demo-room dry run", "13"],
    ["Train off the Raspberry Pi",
     "Detector on the course Linux workstation, Kaggle or Colab; fusion model on Azure ML or the same", "9, 10"],
], [0.30, 0.58, 0.12])

# ── 3 Scope ─────────────────────────────────────────────────────────
story += H1("3 Scope and operating scenario")
story += H2("Demonstration mission")
story.append(P("An operator selects Station B and one decision mode while the robot is stationary. After "
               "self-checks, the car follows the taped route from Station A while the IMX500 reports detections "
               "continuously. It stops at a marked junction, captures left and right views where the mount "
               "permits, asks the selected decision system for a high-level action, and proceeds only after "
               "local clearance checks. It yields to a person or toy figure, waits for a blocked route, and "
               "stops at the destination marker."))
story += table(["Included", "Outside the proposed scope"], [
    ["Fixed route, predefined stations, controlled lighting variations",
     "Public roads, unrestricted building navigation, and production safety certification"],
    ["Object detection on the IMX500; fusion inference in the cloud for the custom mode",
     "Learned inference on the Pi CPU, or model training on the Pi"],
    ["YOLO11n fine-tuned from COCO weights; fusion classifier trained from scratch",
     "Training a general-purpose language or vision-language foundation model"],
    ["Bounded line reacquisition and operator help", "Unverified obstacle detours or autonomous mapping"],
    ["API reliability tests and low-speed supervised trials",
     "Continuous cloud control of steering, PWM, or motor timing"],
], [0.5, 0.5])
story += H2("Meaning of custom model")
story.append(P("Two learned components are the team's own. The detector is YOLO11n fine-tuned from "
               "COCO-pretrained weights on our images, as the course recommends (start from public data, "
               "fine-tune on your own), and it runs on the IMX500. The fusion network uses the detector's "
               "tracks, recent sensor values and mission state to predict an allow-listed action; it starts from "
               "randomly initialized weights and is served from Azure. The external provider model is used "
               "through its API without claiming that the team trained it."))
story += H2("Assumptions and software base")
story.append(P(f"Confirmed on the car on {DATE}: Raspberry Pi 5 Model B with 8 GB RAM, a 32 GB microSD card, the "
               "IMX500 AI Camera detected by rpicam-hello, and Sony's IMX500 model packages installed. Team size, "
               "course deadline and Azure subscription limits remain to be confirmed. RouteGuard builds on PiCar "
               "OS 3.0.0 [11], which already runs on this car: its hardware wrapper, calibration, phone console "
               "and 20 Hz safety layers (collision guard with speed-dependent stopping distance and "
               "time-to-collision braking, edge guard, emergency stop, watchdogs). PiCar OS's CPU detector "
               "(SSD-MobileNet) is replaced by the IMX500 detector for this project."))

# ── 4 Components ────────────────────────────────────────────────────
story += H1("4 Project components")
story += table(["Part of the project", "What it does"], [
    ["Indoor courier mission", "Travels from Station A to Station B along a marked route with a lightweight parcel."],
    ["On-camera detection", "YOLO11n on the IMX500 detects person or toy figure, parcel, barrier, Station A and B "
                            "markers, and junction markers. The Pi receives boxes and scores, not inference work."],
    ["Temporal tracking", "Confirms a detection after k of the last n frames, keeps it briefly after loss, and "
                          "applies cooldowns, so single-frame flicker does not cause stops or restarts."],
    ["Route sensing", "Three grayscale channels read the floor line and flag route loss or invalid floor readings."],
    ["Obstacle sensing", "The ultrasonic sensor measures forward range; it does not identify an object or provide "
                         "full surround coverage."],
    ["Decision layer", "Local rules, the external AI API or the custom fusion API proposes a high-level action from "
                       "tracks, recent sensor history, freshness, and mission context."],
    ["CornerWatch", "Stops at a marked junction and captures left and right views before requesting a decision."],
    ["YieldSense", "Waits while a person track is confirmed in a relevant region or successive observations "
                   "indicate possible approach; resumes only after the cooldown and rechecks."],
    ["RouteHealth and recovery", "Stops on route loss or blockage, logs the event, then permits only a short "
                                 "calibrated reacquisition or requests help."],
    ["StopLine Inspector", "Logs hazards with images, timestamps, sensor readings, chosen mode, detector and "
                           "decision model versions, proposed action, and actual controller action."],
    ["Operator console", "Built on the PiCar OS phone app: selects mission and mode, shows status and evidence, "
                         "and provides a stop command."],
], [0.27, 0.73], highlight=(1, 2))
story.append(P("A single image does not establish that a person is approaching. YieldSense uses successive "
               "timestamped tracks and conservatively waits when motion is unclear. CornerWatch scans are "
               "sequential views, not simultaneous proof that an intersection is safe."))

# ── 5 Architecture ──────────────────────────────────────────────────
story += H1("5 Architecture and mode comparison")
story.append(P("Data flow: IMX500 detections, camera frames and sensors → Pi tracker and timestamped event "
               "packet → local rules (mode A) or authenticated cloud gateway → selected AI adapter (modes B, C) "
               "→ common decision response → Pi action validator → mission state machine → bounded local motor "
               "behavior. A separate Pi-local stop path, the PiCar OS safety layers, can interrupt motion "
               "regardless of any decision."))
story += table(["Attribute", "A Local rules", "B External AI API", "C Custom model API"], [
    ["Detector", "IMX500 YOLO11n", "IMX500 YOLO11n", "IMX500 YOLO11n"],
    ["Decision engine", "Hand-written rules on tracks and sensors", "Existing multimodal AI provider",
     "Project fusion network hosted on Azure ML"],
    ["Inputs", "Tracks, sensors, mission state", "Selected images, tracks, sensor history, mission and route context",
     "Tracks and telemetry, preprocessed by the custom service"],
    ["Training responsibility", "None; rule thresholds tuned on validation", "Provider training is outside project scope",
     "Team trains the fusion network from scratch"],
    ["Decision output", "Allow-listed action and rule ID", "Schema-constrained action and evidence fields",
     "Action scores, uncertainty, and schema fields"],
    ["Explanation", "Rule that fired", "Provider text is advisory and checked against evidence",
     "Template explanation from predicted action and measured evidence"],
    ["Network need", "None", "Required for AI decisions", "Required for AI decisions"],
    ["Primary costs", "None", "Provider requests and gateway resources",
     "Training, provisioned inference compute, storage, gateway, and transfer"],
    ["Robot interface", "Same validator and safety rules", "Same validator and safety rules",
     "Same validator and safety rules"],
], [0.19, 0.24, 0.285, 0.285])
story += H2("Cloud routing")
story.append(P("A thin Python service authenticates the robot, checks payloads, enforces size and rate limits, "
               "and routes requests according to the selected mode. External provider credentials stay on the "
               "server. The custom adapter invokes an Azure ML managed online endpoint containing preprocessing, "
               "the fusion model, and a response formatter. Azure supports custom model serving with an "
               "environment and scoring code. [3]"))
story += H2("Mode transitions")
story.append(P("Mode changes occur only while stopped. The supervisor increments a mission epoch and discards "
               "outstanding responses from the previous mode. Automatic cross-mode fallback is disabled in "
               "evaluation so failures remain attributable. During normal demonstrations, endpoint failure in "
               "mode B or C leads to a stop and operator notification; changing mode requires an explicit "
               "operator selection."))

# ── 6 API contract ──────────────────────────────────────────────────
story += H1("6 Robot control and API contract")
story += H2("Local responsibilities")
story.append(P("The Raspberry Pi 5 (8 GB) loads the detector package onto the IMX500, reads detections from the "
               "camera metadata, tracks them over frames, captures and compresses images at events, timestamps "
               "sensor samples, keeps a bounded recent history, communicates with the API, and runs the "
               "deterministic mission controller. It runs no learned model on its CPU. The 32 GB card holds the "
               "operating system, application, detector package, and capped logs; full datasets and long "
               "recordings stay off the robot. [4]"))
story += H2("Request and response fields")
story += table(["Message", "Required contents"], [
    ["Request identity", "schema_version, robot_id, mission_id, request_id, mission_epoch, selected_mode, route_state"],
    ["Detection evidence", "Confirmed tracks from the IMX500: class, confidence, normalized box, frames seen, first "
                           "and last seen time, detector model version"],
    ["Visual evidence", "One forward view or a labeled scan sequence; each image has a frame ID, capture time, pan "
                        "position, and encoding (required in mode B, logged in modes A and C)"],
    ["Sensor evidence", "Timestamped ultrasonic distance with validity flag; raw and calibrated grayscale values; "
                        "derived line state; recent history"],
    ["Response identity", "Matching request_id, mission_epoch, model or provider version, schema_version"],
    ["Decision", "Allow-listed action, predicted confidence or action scores, evidence references, and reason code"],
    ["Provenance", "Server processing time and deployment version; local receipt time recorded by the Pi"],
], [0.24, 0.76], highlight=(1,))
story += H2("Allowed actions")
story.append(P("FOLLOW_ROUTE, STOP, WAIT_AND_RECHECK, SCAN_LEFT, SCAN_RIGHT, REACQUIRE_ROUTE, ARRIVED, and "
               "REQUEST_HELP. No decision mode can specify raw motor speed, steering angle, PWM, arbitrary code, "
               "or an unverified trajectory. The local controller maps a permitted action to a calibrated behavior."))
story += H2("Freshness and concurrency")
story.append(P("Use monotonic Pi timestamps to measure request age from capture through response receipt; do not "
               "rely on synchronized cloud clocks. Permit one active event request per robot, replace obsolete "
               "queued evidence, and reject duplicates, mismatched IDs, prior mission epochs, and stale packets. "
               "A configurable initial total deadline of 3 seconds is a pilot setting, not a safety guarantee. The "
               "robot remains stopped while awaiting event decisions. Retries must fit inside the same deadline."))

# ── 7 Safety ────────────────────────────────────────────────────────
story += H1("7 Safety behavior and failure handling")
story.append(P("Priority is manual stop, sensor validity, close obstacle or floor hazard, route validity, decision "
               "validation, and normal mission behavior. A valid AI response is advisory until current local "
               "checks permit its action. Cloud latency never determines emergency stopping distance."))
story += table(["State or trigger", "Required behavior"], [
    ["SELF_CHECK", "Check sensors, IMX500 model loaded and producing detections, camera capture, calibration, "
                   "network status, and motor stop path before starting."],
    ["FOLLOW_ROUTE", "Use calibrated line following at a bounded low speed; local obstacles, confirmed person tracks "
                     "ahead or invalid floor data interrupt immediately."],
    ["SCAN_JUNCTION", "Stop, pan where supported, capture views, and request a decision."],
    ["WAIT_FOR_AI", "Keep motors stopped; reject expired responses and request help on persistent failure."],
    ["YIELD_OR_BLOCKED", "Remain stopped and collect fresh evidence. Resume only after the person or blocking track "
                         "has been absent for the cooldown and local checks and the selected mode allow it."],
    ["REACQUIRE_ROUTE", "Run a short predefined search only when range and floor checks permit; stop after a bounded "
                        "time or unsuccessful attempt."],
    ["ARRIVED", "Require a confirmed destination-marker track and the expected route state; stop and record completion."],
    ["FAULT_OR_HELP", "Stop on sensor or detector failure, exception, watchdog expiry, network loss, malformed "
                      "output, or persistent uncertainty."],
], [0.24, 0.76])
story += H2("Calibration and stopping distance")
story.append(P("PiCar OS currently blocks forward motion inside danger_distance + 0.3 × speed cm (20 cm at "
               "standstill by default) and brakes when time-to-collision falls below 0.7 s. These are uncalibrated "
               "defaults. RouteGuard measures command-to-stop behavior on the actual surface at several low speeds "
               "and selects the obstacle threshold from observed worst-case local detection delay, braking "
               "distance, sensor uncertainty, and an additional margin, using the planning expression "
               "d_stop ≥ v × t_local + d_brake + margin with measured speed rather than the PWM setting. The "
               "result replaces the PiCar OS defaults for this project. No universal distance threshold is claimed."))
story += H2("Hardware limits")
story.append(P("A software stop cannot guarantee power removal if the Pi freezes. Use an accessible physical motor "
               "power cut-off and a separate watchdog where the hardware permits; document any remaining "
               "limitation. Test first with wheels lifted, then on a soft, bounded floor course away from stairs. "
               "One forward ultrasonic sensor cannot prove side clearance or detect every material. The robot stops "
               "instead of attempting an unsupported bypass. The Pi 5 on this car idled at 82–86 °C without a fan; "
               "moving detection to the IMX500 removes the main CPU load, and an active cooler is fitted before trials."))

# ── 8 Dataset ───────────────────────────────────────────────────────
story += H1("8 Dataset collection and labeling")
story += H2("Data plan")
story.append(P("The course minimum is 300 labeled images collected by the team. We start with a 300 to 500 image "
               "pilot recorded with the car's own camera in the demo room under demo conditions (background, light, "
               "distance), then bootstrap: train, find the gaps, record more, towards about 1,000 to 1,500 labeled "
               "images. Starting from COCO-pretrained weights means the detector does not need the 3,000 to 8,000 "
               "images that revision 1 planned for from-scratch training. Boxes are proposed with AI assistance "
               "(for example SAM) and every box is checked by a person. Labels use the YOLO txt format. Capture "
               "around 1,000 to 3,000 labeled event sequences for fusion experiments if feasible. Repeated adjacent "
               "frames do not count as independent scene diversity."))
story += table(["Dataset", "Labels and coverage"], [
    ["Detection images", "Bounding boxes for person or toy figure, parcel, barrier, Station A marker, Station B "
                         "marker, and junction marker; include empty scenes. Record on mixed backgrounds as well as "
                         "the demo route: plain-background training was the most common failure last term."],
    ["Calibration set", "Drawn from our own training images only; used for INT8 quantization of the detector."],
    ["Sensor sequences", "Monotonic timestamps, detector tracks, ultrasonic validity and trend, all grayscale "
                         "channels, route state, pan position, and matching frame IDs."],
    ["Decision events", "Expected safe action, visible hazards, line state, target station, uncertainty, and whether "
                        "operator assistance is required."],
    ["Variation", "Different recording sessions, backgrounds, lighting, object positions, partial occlusions, "
                  "distances, and blocked or missing route sections."],
    ["Unknown-object evaluation", "Hold out selected physical object types. Use range conflicts and uncertainty to "
                                  "trigger stopping; do not promise open-world recognition."],
], [0.24, 0.76], highlight=(1,))
story += H2("Split and quality control")
story.append(P("Split approximately 70 percent training, 15 percent validation, and 15 percent test by complete "
               "recording run and scene setup. Keep physical objects and backgrounds separate where possible. Fit "
               "normalization and thresholds using training and validation only. Freeze the test manifest before "
               "final comparisons. Use validation and held-out test data to check calibration; never tune to test "
               "outcomes."))
story.append(P("A second team member reviews a sample of boxes and all ambiguous action labels. Record "
               "disagreements and adjudication. Prioritize rare hazards and safe-stop examples instead of allowing "
               "FOLLOW_ROUTE to dominate. Synthetic augmentation is training-only and must not substitute for real "
               "test scenes. External AI pseudo-labels, if explored, remain a separate reported experiment rather "
               "than hidden ground truth."))

# ── 9 Detector ──────────────────────────────────────────────────────
story += H1("9 Detector training, quantization and IMX500 deployment")
story += H2("Model and training")
story.append(P("YOLO11n (Ultralytics) is one of the two architectures that can be exported to the IMX500; YOLOv8n "
               "is the fallback. [8] Fine-tune from COCO-pretrained weights at the export's default 640 × 640 "
               "input and check that small markers remain detectable. Record random seeds, augmentation, class "
               "mapping, optimizer, learning-rate schedule, checkpoints, and software versions. Select the "
               "checkpoint on validation results. Train on the course Linux workstation, Kaggle, or Colab, not on "
               "the Raspberry Pi."))
story += H2("Quantization and export")
story.append(P("IMX500 export is INT8 post-training quantization only; Ultralytics builds on Sony's Model "
               "Compression Toolkit. [8, 9] Pass our own images as the calibration data (the export's data= "
               "argument) so the quantization ranges match the demo scenes. The export produces packerOut.zip and "
               "labels.txt; imx500-package on the Raspberry Pi turns them into an .rpk that Picamera2's IMX500 "
               "helper loads onto the camera, with detections returned in each frame's metadata. [4] The exact "
               "pipeline follows the instructions the course provides. Evaluate the float model and the quantized "
               "model on the same validation set and report mAP@0.5 and mAP@0.5:0.95 for both."))
story += H2("Integration checks from last term")
story += bullets([
    "If boxes appear in the wrong place, check the model's demo flags for box normalization and coordinate order.",
    "Check the colour order (RGB or BGR) wherever we process frames ourselves.",
    "Run an end-to-end export with the week 2 pilot model, before the full dataset exists.",
])
story += H2("Confidence threshold from the precision/recall curve")
story.append(P("Plot per-class precision/recall curves for the quantized model on the validation set. For person "
               "or toy figure and barrier, a missed detection is worse than a false stop, so we choose a threshold "
               "that keeps recall high and accept lower precision; temporal confirmation then filters single-frame "
               "false positives. For station and junction markers, a false positive ends or diverts the mission, so "
               "we favor precision. The chosen thresholds and the reasoning are part of the presentation. The demo "
               "never runs with a very low threshold."))
story += H2("Decisions over time")
story.append(P("A track is confirmed after k of the last n frames (initially 3 of 5) and dropped after m missed "
               "frames. Stop-line and yield events have cooldowns so the same marker or person does not retrigger "
               "immediately. These parameters are tuned on validation recordings, never on the test set."))

# ── 10 Fusion + API ─────────────────────────────────────────────────
story += H1("10 Custom fusion model and cloud API")
story += H2("Sensor fusion model")
story.append(P("Construct a compact feature vector from confirmed detector tracks (class scores, normalized box "
               "geometry, frames seen), sensor values and validity masks, short-history trends, route state, "
               "destination, and scan availability. Use a small multilayer perceptron as the first fusion model. "
               "Train it from random initialization with supervised action labels. A recurrent model is an optional "
               "extension if temporal evidence improves held-out results. The system is not required to generate "
               "open-ended language."))
story += H2("Training procedure")
story += bullets([
    "Validate one small dataset and a complete training-to-endpoint cycle before collecting the full dataset.",
    "Train on detector outputs recorded from the quantized model on the IMX500, not on float-model outputs, to "
    "reduce train-to-serve mismatch.",
    "Measure action confusion matrices. Compare detections alone, sensors alone, and the combined model.",
    "Select confidence or abstention thresholds on validation data and permit REQUEST_HELP when evidence is inadequate.",
    "Package preprocessing, the model, class mapping, and scoring code in a versioned serving environment.",
    "Register the model and deploy the package to a managed online endpoint. Test request identity, latency, "
    "reproducibility, and malformed inputs before connecting motors. [3]",
])
story += H2("Feasibility gate")
story.append(P("After the pilot, review learning curves, rare-class recall, and training time. If targets are not "
               "met, report that result and expand data or reduce scope. By design the detector is fine-tuned from "
               "public weights and the fusion model is trained from scratch; any other variant is reported as a "
               "separate experiment."))
story += H2("Creating the custom model API")
story += table(["Step", "Work"], [
    ["1 Save and register", "Export the fusion checkpoint with feature normalization, action labels, and calibrated "
                            "thresholds. Register this versioned bundle in Azure ML with training run IDs and dataset "
                            "versions so each response can be traced to its training evidence."],
    ["2 Prediction entry point", "score.py with init() to load the model once and run() per request: validate JSON, "
                                 "build the feature vector exactly as in training, run the model, return JSON. Invalid "
                                 "or incomplete evidence produces an error or abstention, never a guessed motor "
                                 "command. [3]"],
    ["3 Reproducible environment", "Pinned Python environment with the inference runtime and dependencies; test the "
                                   "scoring code with saved request packets, including missing and invalid values."],
    ["4 Endpoint and deployment", "Managed online endpoint and a CPU deployment sized by benchmark (an MLP does not "
                                  "need a GPU). Verify readiness before sending robot requests. [3]"],
    ["5 Protect the interface", "Small FastAPI gateway on Azure App Service, route POST /v1/decision. Authenticate "
                                "the robot with a revocable device credential stored outside source code; keep the "
                                "endpoint key in a secret store or use managed identity. The robot holds no Azure "
                                "administrator credentials. [7]"],
], [0.25, 0.75])
story += H2("Request lifecycle")
story.append(P("When an event requires a decision, the Pi stops, gathers the confirmed tracks, an image where the "
               "mode needs one, and recent sensor history, and sends an authenticated HTTPS POST to the gateway. The "
               "Pi accepts the response only if the request identity, mode epoch, freshness, schema, and current "
               "sensor checks all pass."))
story += H2("Illustrative request and response")
story.append(KeepTogether([code('''{
  "request_id": "event-0042", "mission_epoch": 3,
  "mode": "custom", "target_station": "B",
  "detections": [{"cls": "person", "conf": 0.81,
                  "box": [0.42, 0.30, 0.18, 0.55], "frames": 5}],
  "detector_version": "yolo11n-imx500-v1",
  "ultrasonic_cm": 24.0, "ultrasonic_valid": true,
  "grayscale": [820, 210, 805],
  "line_state": "centered", "event": "possible_obstacle"
}'''), code('''{
  "request_id": "event-0042", "mission_epoch": 3,
  "action": "WAIT_AND_RECHECK", "model_version": "fusion-v1",
  "reason_code": "PERSON_IN_PATH",
  "evidence": ["track-0007", "range-sample-0188"],
  "server_processing_ms": 40
}''')]))
story.append(P("The values above are illustrative, not measured results or safety thresholds. Local obstacle "
               "checks would already stop the car if the measured range crosses its calibrated threshold. Neither a "
               "valid response nor a high model score overrides that stop."))
story += H2("Testing updates and operating costs")
story.append(P("Test the endpoint first with replay packets and the motors disabled. Measure network round trip "
               "separately from server inference. Handle invalid input, authentication failure, rate limiting, and "
               "unavailable deployments without moving. For a model update, create a new deployment version, "
               "validate it on the frozen replay suite, then change traffic; retain a known working version for "
               "rollback. Provisioned serving resources incur costs even when requests are infrequent: schedule "
               "demonstration windows, remove unused deployments, and recreate them from saved configuration. A "
               "deleted or unavailable endpoint must produce the documented stopped state. No deployment is created "
               "or paid resource started as part of writing this proposal."))

# ── 11 Azure ────────────────────────────────────────────────────────
story += H1("11 Azure resources and budget planning")
story += table(["Resource", "Initial proposal", "Role"], [
    ["Subscription", "Azure for Students subscription already used by PiCar OS; its region policy allows "
                     "francecentral, swedencentral, spaincentral, austriaeast and uaenorth",
     "Permission to provision serving compute and storage"],
    ["External AI API (mode B)", "Existing Azure OpenAI deployment picar-brain (gpt-5.4-mini) in picar-rg, or "
                                 "another multimodal provider", "Provider decisions through the common adapter"],
    ["Azure ML workspace", "One workspace and associated required resources",
     "Jobs, environments, model versions, and experiment records"],
    ["Training compute", "Small CPU cluster, minimum 0 nodes, maximum 1, for the fusion model only. The detector "
                         "trains on the course workstation, Kaggle, or Colab",
     "Release idle nodes; this does not scale the serving endpoint to zero [5]"],
    ["Persistent storage", "10 to 20 GB initial planning allowance",
     "Images, labels, sensor data, artifacts, and checkpoints; expand after measuring volume"],
    ["Custom inference", "One CPU deployment sized by benchmark", "Serves the fusion model for mode C"],
    ["Cloud gateway", "Small authenticated Python web service",
     "Mode routing, credential isolation, limits, and response normalization"],
    ["Development and logs", "Existing laptop, Git, MLflow, bounded monitoring",
     "Code, reproducible configuration, metrics, and diagnostics"],
], [0.22, 0.42, 0.36], highlight=(1,))
story += H2("Budget method")
story.append(P("Do not assume a fixed euro price without a region, subscription offer, and selected serving SKU. "
               "Estimate total cost as training node hours × training rate + inference instance hours × serving "
               "rate + external API usage + gateway, storage, transfer, and monitoring charges. For external "
               "requests, include image and text billing units according to the chosen provider. Record actual "
               "usage per completed mission."))
story.append(P("For illustration only, 5 CPU training hours and 15 scheduled inference hours require 5 × R_train + "
               "15 × R_serve before other charges. An inference deployment left provisioned for 30 days contributes "
               "approximately 720 × R_serve. These are arithmetic scenarios, not a resource reservation or price "
               "quote."))
story.append(P("Use training autoscale, job time limits, usage alerts, capped retries, and image size limits. Budget "
               "alerts are notifications, not guaranteed spending cutoffs. Managed online deployments use "
               "provisioned VMs and can incur charges while idle; remove unused deployments after experiments and "
               "preserve model artifacts for redeployment. [5, 6]"))

# ── 12 Evaluation ───────────────────────────────────────────────────
story += H1("12 Evaluation and acceptance criteria")
story += H2("Fair comparison")
story.append(P("Evaluate A: deterministic local rules; B: external AI API; C: custom model API. All systems share "
               "the same IMX500 detector and tracker, route controller, safety thresholds, speed, action set, and "
               "event triggers. First replay identical frozen event packets to compare decisions. Then perform live "
               "missions with randomized mode order and matched course conditions. Keep test scenes out of "
               "training and provider prompt tuning."))
story += table(["Area", "Measures and proposed acceptance"], [
    ["Detection", "Per-class precision, recall, mAP@0.5 and mAP@0.5:0.95 for the float and the quantized model on "
                  "the validation set; PR curves and chosen thresholds; held-out failure cases, including small "
                  "markers."],
    ["Temporal logic", "Spurious and missed events per minute with and without multi-frame confirmation; delay from "
                       "an object appearing to a confirmed track."],
    ["Action quality", "Macro F1, per-action recall, confusion matrix, unsafe suggestions, abstentions, and local "
                       "rejection rate."],
    ["Mission outcome", "Completion rate, elapsed time, operator interventions, line recovery success, false stops, "
                        "and collisions."],
    ["Latency and availability", "Detection rate on the IMX500; capture-to-decision and capture-to-action p50 and "
                                 "p95; timeout rate; network fault outcomes; serving warm-up behavior."],
    ["Resource and cost", "Pi CPU load and temperature compared with PiCar OS's CPU detector, RAM, log storage growth, "
                          "request size, cloud processing time, call count, and cost per completed mission."],
    ["Protocol robustness", "All injected stale, malformed, duplicated, wrong-mission, and disallowed-action responses "
                            "rejected in the defined test suite."],
    ["Demo targets", "At least 9 successful deliveries out of 10 nominal trials per mode, and no collisions in the "
                     "defined supervised course, after a dry run in the demo room. Targets require measurement."],
], [0.24, 0.76], highlight=(0, 1))
story += H2("Test matrix and ablations")
story.append(P("Use at least five repeats per mode for each scenario: clear route, stationary parcel, person "
               "crossing, ambiguous junction, missing line, sensor disagreement, unseen obstacle, and API or "
               "network failure. Report denominators and uncertainty; repeated runs are not independent "
               "environments. Add ten nominal missions per mode for the demonstration target. Replay ablations "
               "remove images, remove selected sensor fields, disable temporal confirmation, and replace learned "
               "fusion with rules."))
story.append(P("Measure safe stopping during an outstanding request, late responses after mode change, endpoint "
               "unavailability, invalid sensor data, and exception paths. Low collision counts do not establish "
               "real-world safety. A successful result may be evidence of limits rather than an improvement over "
               "the baseline."))

# ── 13 Plan ─────────────────────────────────────────────────────────
story += H1("13 Work plan and deliverables")
story.append(P("The following eight-week sequence is indicative. Map it to the actual course deadline and team "
               "capacity. Each phase has a reviewable output. The IMX500 path comes first because it is the course "
               "core; the cloud work follows."))
story += table(["Phase", "Work", "Exit evidence"], [
    ["Week 1", "Hardware setup, sensor calibration, local stop path, stock IMX500 model running on the car, rule "
               "baseline", "Stable sensor logger, stock detector on the IMX500, recorded baseline route"],
    ["Week 2", "Record and label a 300–500 image pilot in the demo room; first YOLO11n fine-tune; first IMX500 export "
               "end to end", "Pilot dataset; own model running on the IMX500"],
    ["Week 3", "Bootstrap data; float vs quantized evaluation; PR curves; tracker and cooldowns",
     "Versioned dataset, mAP table, chosen thresholds"],
    ["Week 4", "Cloud gateway, common contract, external adapter, network failure tests",
     "Stopped-robot API demonstration with validated responses"],
    ["Week 5", "Record event sequences; train the fusion model; deploy the custom API",
     "Reproducible training runs and a working authenticated endpoint"],
    ["Week 6", "Integrate all three modes, CornerWatch, YieldSense, recovery, and evidence logs",
     "Complete nominal mission in each mode"],
    ["Week 7", "Frozen replay tests, live comparisons, ablations, and injected failures",
     "Results tables, metrics, cost report, and error analysis"],
    ["Week 8", "Demo-room dry run (background, light, distance), document limitations, rehearse, present",
     "Final report, source, presentation, and demo"],
], [0.12, 0.50, 0.38])
story += H2("Final deliverables (as required by the course brief)")
story += bullets([
    "Trained YOLO11n model and IMX500 deployment files (packerOut.zip, labels.txt, .rpk), plus the float checkpoint.",
    "Source code and documentation (GitHub or ZIP): robot software with the IMX500 reader, tracker, deterministic "
    "controller, sensor logger, cloud client, mode selector and capped evidence logs; the cloud gateway with both "
    "adapters and API contracts; training code, configurations, seeds, and the Azure serving package.",
    "Labeled dataset in YOLO format with data dictionary, recording metadata, review log, and frozen split manifests.",
    "Statement on AI tool use: which tools were used and for what (coding, labeling, writing, debugging). Every team "
    "member must be able to explain the system and the code.",
    "Presentation (PPT or PDF): motivation and concept; dataset and training setup; technical pipeline; evaluation "
    "and results; float vs quantized mAP and the chosen confidence threshold; constraints and limitations; "
    "improvements and outlook.",
    "Live system demo, after a dry run in the demo room.",
])

# ── 14 Risks ────────────────────────────────────────────────────────
story += H1("14 Risks and responsible operation")
story += table(["Risk", "Mitigation and remaining limitation"], [
    ["Too little own data or demo-condition mismatch", "Record in the demo room and on mixed backgrounds, bootstrap "
     "from the gaps, and report shortfalls honestly."],
    ["Quantization accuracy loss", "Use our own images as the calibration set, compare float and quantized mAP, "
     "adjust classes or input size if needed, and report the measured gap."],
    ["IMX500 export or box-format errors", "Export end to end in week 2; check box normalization and order flags and "
     "RGB or BGR order."],
    ["Cloud delay or network loss", "Stop during unresolved events, enforce deadlines, discard stale responses, and "
     "request help. Cloud may be slower than local rules."],
    ["Unsafe or unsupported suggestion", "Enforce the action allow-list, current local checks, mission identity, and "
     "state-specific permissions."],
    ["Pi or controller failure", "Test stop-on-exception and heartbeat handling; provide an accessible motor power "
     "cut-off. Software alone does not guarantee a stop."],
    ["Ultrasonic or floor sensing gaps", "Calibrate, track validity, stop on disagreement, and use bounded low-speed "
     "course conditions."],
    ["Camera mount or scan issue", "Verify camera cable clearance and settled captures; disable unsupported motion and "
     "report the narrower scan capability."],
    ["Pi overheating", "Fit an active cooler; with detection on the IMX500 the CPU load is far lower than with "
     "PiCar OS's CPU detector."],
    ["Unexpected cloud cost or quota", "Check regional capacity, benchmark first, cap usage, remove unused inference "
     "deployments, and retain artifacts."],
    ["Evaluation leakage or bias", "Split by run and setup, freeze test data, review labels, and report all "
     "unsuccessful runs."],
], [0.28, 0.72], highlight=(0, 1, 2))
story += H2("Images and access")
story.append(P("Collect in a controlled lab with consenting participants or toy figures. Avoid unnecessary "
               "identifiable faces, minimize uploaded image resolution, document the selected provider retention "
               "terms, and set a retention period before collection. Keep secrets outside source control. Use TLS "
               "and authenticated robot requests, restrict cloud permissions, and redact credentials from logs. "
               "Test payload size limits and invalid inputs."))
story += H2("Evidence and attribution")
story.append(P("Record which AI tools assisted coding, labeling, writing, or debugging and what the team reviewed; "
               "this becomes the course's AI tool statement. Store model and provider versions with results. "
               "Provider explanations are not ground truth; custom explanations describe measured features and "
               "prediction outputs. No experiment should be reported as completed until run logs support it."))

# ── 15 Outcome + references ─────────────────────────────────────────
story += H1("15 Expected outcome and references")
story += H2("Expected outcome")
story.append(P("RouteGuard will provide a YOLO11n detector trained on our own images and running on the IMX500, "
               "with a documented float versus quantized comparison and a justified confidence threshold; "
               "decision logic that works over time rather than frame by frame; and a working comparison of "
               "local rules, an external multimodal AI service, and a project-trained cloud fusion model for a "
               "bounded indoor courier task. The Pi runs no learned model on its CPU."))
story.append(P("The project is successful when the detector runs on the IMX500 in the demo room, all three modes "
               "are integrated, their behavior is traceable, failure handling is demonstrated, and held-out "
               "comparisons are reported honestly. General-purpose conversation, unrestricted navigation, and "
               "foundation-model training are not prerequisites for this result."))
story += H2("Technical references")
refs = [
    ("SunFounder PiCar-X documentation", "Hardware, Python examples, ultrasonic sensing, line tracking, and camera control.",
     "https://docs.sunfounder.com/projects/picar-x-v20/en/latest/"),
    ("SunFounder PiCar-X calibration", "Floor-line and cliff calibration procedure.",
     "https://docs.sunfounder.com/projects/picar-x-v20/en/latest/python/python_calibrate.html"),
    ("Microsoft Learn managed online endpoints", "Custom model deployment, scoring code, environments, authentication, and deletion.",
     "https://learn.microsoft.com/en-us/azure/machine-learning/how-to-deploy-managed-online-endpoints"),
    ("Raspberry Pi AI Camera documentation", "IMX500 on-sensor inference, model packaging with imx500-package (.rpk), "
     "and the Picamera2 IMX500 helper.", "https://www.raspberrypi.com/documentation/accessories/ai-camera.html"),
    ("Microsoft Learn compute clusters", "Autoscaling training clusters and zero minimum node count.",
     "https://learn.microsoft.com/en-us/azure/machine-learning/how-to-create-attach-compute-cluster"),
    ("Microsoft Learn endpoint costs", "Provisioned deployment compute costs and removal of unused deployments.",
     "https://learn.microsoft.com/en-us/azure/machine-learning/how-to-view-online-endpoints-costs?view=azureml-api-2"),
    ("Microsoft Learn online endpoint authentication", "Key and token authentication, including Microsoft Entra permissions for scoring.",
     "https://learn.microsoft.com/en-us/azure/machine-learning/how-to-authenticate-online-endpoint?view=azureml-api-2"),
    ("Ultralytics: Sony IMX500 export", "Export of YOLOv8n and YOLO11n with format=\"imx\", INT8 post-training "
     "quantization, calibration data, and output files.", "https://docs.ultralytics.com/integrations/sony-imx500/"),
    ("Sony Model Compression Toolkit", "Quantization library used for IMX500 export.",
     "https://github.com/sony/model_optimization"),
    ("ASE-M-2 project examples and requirements", "Course brief, Prof. Dr. Thomas Ewender, Winter Term 2026/27.",
     "docs/ASE_M100_project_work.pdf"),
    ("PiCar OS 3.0.0 documentation", "Software base on the same car: safety layers, hardware wrapper, calibration, Azure setup.",
     "docs/PiCar_OS_Documentation.pdf and docs/RESEARCH.md"),
]
for i, (t, d, u) in enumerate(refs, 1):
    story += [P(f"[{i}] {t}", "ref"), P(d, "small"), P(u, "url")]
story.append(Spacer(1, 6))
story.append(P(f"References 1–7 were checked on {DATE} for revision 1; references 4 and 8 were checked for "
               "revision 2. Dataset sizes, timing settings, schedule, and acceptance thresholds in this proposal "
               "are initial project plans. Confirm them through calibration and pilot experiments before final "
               "evaluation.", "small"))


def on_page(c, doc):
    c.saveState()
    c.setFont("Carlito-Bold", 8.5)
    c.setFillColor(INK)
    c.drawString(2.5 * cm, A4[1] - 1.5 * cm, "ROUTEGUARD  |  PROJECT PROPOSAL  ·  REVISION 2")
    c.setFont("Carlito", 8.5)
    c.drawString(2.5 * cm, 1.4 * cm, "ASE-M-2  |  Winter Term 2026/27")
    c.setFont("Carlito", 10)
    c.drawRightString(A4[0] - 2.5 * cm, 1.4 * cm, f"On-camera and cloud AI robotics    {doc.page}")
    c.restoreState()


doc = SimpleDocTemplate(OUT, pagesize=A4, leftMargin=2.5 * cm, rightMargin=2.5 * cm,
                        topMargin=2.1 * cm, bottomMargin=2.2 * cm,
                        title="AI Powered RouteGuard - Complete Project Proposal (revision 2)",
                        author="RouteGuard team", subject="ASE-M-2 project proposal")
doc.build(story, onFirstPage=on_page, onLaterPages=on_page)
print(f"PDF written to {OUT}")
