"""
Generates a PDF: "When You Upload an Image – 7 Steps with File Locations"
Run: python generate_steps_pdf.py
Output: upload_steps_explained.pdf
"""

import io
from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import cm
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer,
    HRFlowable, Table, TableStyle, KeepTogether
)
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_JUSTIFY
from pathlib import Path

OUT = Path(__file__).parent / "upload_steps_explained.pdf"

W, H = A4

# ── Styles ─────────────────────────────────────────────────────────────────────
def styles():
    b = getSampleStyleSheet()
    return {
        "title": ParagraphStyle("T", parent=b["Title"],
            fontSize=20, textColor=colors.HexColor("#1a1a2e"),
            spaceAfter=4, alignment=TA_CENTER),
        "sub": ParagraphStyle("S", parent=b["Normal"],
            fontSize=10, textColor=colors.HexColor("#666680"),
            alignment=TA_CENTER, spaceAfter=14),
        "step_title": ParagraphStyle("ST", parent=b["Normal"],
            fontSize=13, textColor=colors.white,
            fontName="Helvetica-Bold", leading=16),
        "body": ParagraphStyle("B", parent=b["Normal"],
            fontSize=10, textColor=colors.HexColor("#2d2d2d"),
            leading=16, alignment=TA_JUSTIFY),
        "file_label": ParagraphStyle("FL", parent=b["Normal"],
            fontSize=9, textColor=colors.HexColor("#0a7a5e"),
            fontName="Helvetica-Bold", leading=13),
        "code": ParagraphStyle("C", parent=b["Normal"],
            fontSize=8.5, fontName="Courier",
            textColor=colors.HexColor("#1a1a2e"),
            leading=13, leftIndent=8),
        "footer": ParagraphStyle("F", parent=b["Normal"],
            fontSize=8, textColor=colors.HexColor("#aaaaaa"),
            alignment=TA_CENTER),
        "map_h": ParagraphStyle("MH", parent=b["Normal"],
            fontSize=10, textColor=colors.HexColor("#1a1a2e"),
            fontName="Helvetica-Bold", leading=14),
        "map_b": ParagraphStyle("MB", parent=b["Normal"],
            fontSize=9, textColor=colors.HexColor("#2d2d2d"),
            leading=13),
    }


STEP_COLOURS = [
    "#2980b9",  # 1 Upload
    "#8e44ad",  # 2 Clean
    "#16a085",  # 3 Focus
    "#2980b9",  # 4a CNN
    "#27ae60",  # 4b Swin
    "#c0392b",  # 4c nnUNet
    "#e67e22",  # 5 Combine
    "#2c3e50",  # 6 Visuals
    "#1a1a2e",  # 7 Save
]


def step_box(story, number, emoji, title, colour, explanation,
             file_lines, code_lines, s):
    """Render one step as a styled block."""
    # ── Header row ──────────────────────────────────────────────────────
    header_data = [[
        Paragraph(f"  {emoji}  Step {number} — {title}", s["step_title"])
    ]]
    ht = Table(header_data, colWidths=[16.6*cm])
    ht.setStyle(TableStyle([
        ("BACKGROUND", (0,0),(-1,-1), colors.HexColor(colour)),
        ("TOPPADDING",    (0,0),(-1,-1), 8),
        ("BOTTOMPADDING", (0,0),(-1,-1), 8),
        ("LEFTPADDING",   (0,0),(-1,-1), 10),
        ("ROUNDEDCORNERS", [4]),
    ]))

    # ── Content ─────────────────────────────────────────────────────────
    content_rows = []

    # Explanation
    content_rows.append([Paragraph("📌  What Happens", s["file_label"])])
    content_rows.append([Paragraph(explanation, s["body"])])
    content_rows.append([Spacer(1, 0.2*cm)])

    # Files
    content_rows.append([Paragraph("📁  Files Involved", s["file_label"])])
    for fl in file_lines:
        content_rows.append([Paragraph(f"  {fl}", s["body"])])
    content_rows.append([Spacer(1, 0.2*cm)])

    # Code snippets
    if code_lines:
        content_rows.append([Paragraph("💻  Key Code", s["file_label"])])
        for cl in code_lines:
            content_rows.append([Paragraph(cl, s["code"])])

    ct = Table(content_rows, colWidths=[16.6*cm])
    ct.setStyle(TableStyle([
        ("BACKGROUND",    (0,0),(-1,-1), colors.HexColor("#f8f9fb")),
        ("BOX",           (0,0),(-1,-1), 0.5, colors.HexColor("#cccccc")),
        ("LEFTPADDING",   (0,0),(-1,-1), 10),
        ("RIGHTPADDING",  (0,0),(-1,-1), 10),
        ("TOPPADDING",    (0,0),(-1,-1), 3),
        ("BOTTOMPADDING", (0,0),(-1,-1), 3),
    ]))

    story.append(KeepTogether([ht, ct]))
    story.append(Spacer(1, 0.45*cm))


def _build_into(target) -> None:
    doc = SimpleDocTemplate(target, pagesize=A4,
                            leftMargin=2*cm, rightMargin=2*cm,
                            topMargin=2.2*cm, bottomMargin=2.2*cm)
    s = styles()
    story = []

    # ── Title ──────────────────────────────────────────────────────────
    story.append(Paragraph("Pancreatic Tumor Detection System", s["title"]))
    story.append(Paragraph(
        "When You Upload an Image — 7 Steps with File Locations", s["sub"]))
    story.append(HRFlowable(width="100%", thickness=2,
                             color=colors.HexColor("#E63946")))
    story.append(Spacer(1, 0.5*cm))

    # ══════════════════════════════════════════════════════════════════
    #  STEP 1
    # ══════════════════════════════════════════════════════════════════
    step_box(story, 1, "📤", "You Upload the Image",
        STEP_COLOURS[0],
        "You open the website, select a CT scan file and click Upload. "
        "The browser sends the file to the server. The server checks it is a "
        "valid format (.dcm / .nii / .png / .jpg), then saves it to disk with a "
        "unique identifier so files never overwrite each other.",
        [
            "webapp/templates/upload.html  →  the page you see in your browser (file picker + Upload button)",
            "webapp/app.py  →  receives the file, validates the format, saves it to static/uploads/",
        ],
        [
            "# upload.html",
            '<input type="file" name="file" accept=".dcm,.nii,.gz,.png,.jpg,.jpeg"/>',
            "",
            "# app.py",
            "@app.route('/upload', methods=['POST'])",
            "def upload():",
            "    file = request.files['file']      # receive file",
            "    if not allowed(file.filename): return error",
            "    file_bytes = file.read()           # read into memory",
            "    with open(fpath, 'wb') as f: f.write(file_bytes)  # save to disk",
        ], s)

    # ══════════════════════════════════════════════════════════════════
    #  STEP 2
    # ══════════════════════════════════════════════════════════════════
    step_box(story, 2, "🧹", "The Image Gets Cleaned Up",
        STEP_COLOURS[1],
        "Before the AI sees the image, it is standardised. Every image — whether "
        "from a different hospital scanner or different patient — is resized to the "
        "same 256×256 size. Very dark and very bright scanner artefacts are removed. "
        "All pixel brightness values are scaled to be between 0 and 1 so that all "
        "images are comparable to each other.",
        [
            "inference/predict_pipeline.py  →  inline preprocessing inside predict() function (lines 457–461)",
            "preprocessing/preprocess.py    →  dedicated cleaner used during training (functions: clip_hounsfield, remove_noise, resize, normalize)",
        ],
        [
            "# predict_pipeline.py  (inference / live prediction)",
            "img   = cv2.resize(gray, (256, 256))          # resize to 256x256",
            "p2, p98 = np.percentile(valid, [2, 98])        # safe brightness range",
            "img_n = np.clip(img, p2, p98)                  # remove extremes",
            "img_n = (img_n - p2) / (p98 - p2 + 1e-8)      # scale to 0-1",
            "",
            "# preprocess.py  (training pipeline)",
            "img = clip_hounsfield(img)   # remove bone/air artefacts",
            "img = remove_noise(img)      # gaussian blur",
            "img = resize(img)            # 256x256",
            "img = normalize(img)         # 0-1 range",
        ], s)

    # ══════════════════════════════════════════════════════════════════
    #  STEP 3
    # ══════════════════════════════════════════════════════════════════
    step_box(story, 3, "🔍", "System Focuses on the Pancreas & Extracts 7 Clues",
        STEP_COLOURS[2],
        "The pancreas sits in the central area of an abdominal CT scan. The system "
        "crops to that region (roughly the middle 50% of the image) and measures "
        "7 characteristics: how many bright spots exist, how patchy the texture is, "
        "how bright the area is compared to surroundings, how many sharp edges there "
        "are, and more. These 7 clues give an initial suspicion score before any AI model runs.",
        [
            "inference/predict_pipeline.py  →  _extract_features() function (lines 224–276)",
        ],
        [
            "def _extract_features(gray_float):",
            "    roi = img_n[int(H*0.32):int(H*0.72),  # rows 32% to 72%",
            "                int(W*0.22):int(W*0.78)]  # cols 22% to 78%",
            "",
            "    n_blobs       = count bright focal blobs",
            "    heterogeneity = texture unevenness (patchy = suspicious)",
            "    intensity_dev = brightness vs rest of image",
            "    bright_pct    = % of very bright pixels",
            "    edge_density  = sharpness of boundaries",
            "    contrast      = bright spots vs average",
            "    roi_std       = spread of brightness values",
        ], s)

    # ══════════════════════════════════════════════════════════════════
    #  STEP 4a
    # ══════════════════════════════════════════════════════════════════
    step_box(story, "4a", "🔵", "AI Doctor 1 — ResNet-18 CNN (Yes / No?)",
        STEP_COLOURS[3],
        "The first AI model is called ResNet-18. It has been trained by studying "
        "thousands of CT scans — some with tumors and some without. It looks at your "
        "image and gives one answer: how confident it is (0–100%) that a tumor is present. "
        "It does not say where. Just YES or NO with a confidence number.",
        [
            "models/cnn_classifier.py          →  defines the ResNet-18 architecture",
            "inference/predict_pipeline.py      →  _load_cnn_model() loads the weights, _cnn_predict() runs prediction",
            "datasets/trained_models/resnet18_classifier.pth  →  the saved trained model file",
        ],
        [
            "def _cnn_predict(img_n):",
            "    # convert gray → 3 channels, normalize, resize to 224x224",
            "    prob = model(tensor).squeeze().item()",
            "    return float(prob)   # e.g. 0.73 = 73% sure it is a tumor",
        ], s)

    # ══════════════════════════════════════════════════════════════════
    #  STEP 4b
    # ══════════════════════════════════════════════════════════════════
    step_box(story, "4b", "🟢", "AI Doctor 2 — Swin Transformer (Where is it?)",
        STEP_COLOURS[4],
        "The second AI model is called Swin Transformer. Its job is NOT to say yes/no "
        "but to DRAW A RECTANGLE around where the tumor is. It divides the image into small "
        "tiles and lets each tile look at its neighbors to understand the full image context. "
        "It outputs 4 numbers — the left, top, right, and bottom edges of the rectangle.",
        [
            "models/swin_localizer.py          →  defines the Swin Transformer architecture",
            "inference/predict_pipeline.py      →  _load_swin_model() loads weights, _swin_predict_bbox() runs prediction",
            "datasets/trained_models/swin_localizer.pth  →  the saved trained model file",
        ],
        [
            "def _swin_predict_bbox(img_n):",
            "    # convert gray → 3 channels, normalize, resize to 224x224",
            "    bbox = model(tensor).squeeze().tolist()",
            "    return [x1, y1, x2, y2]   # e.g. [0.28, 0.38, 0.61, 0.66]",
            "    #  x1=28% from left  y1=38% from top",
            "    #  x2=61% from left  y2=66% from top",
        ], s)

    # ══════════════════════════════════════════════════════════════════
    #  STEP 4c
    # ══════════════════════════════════════════════════════════════════
    step_box(story, "4c", "🔴", "AI Doctor 3 — nnU-Net (Which exact pixels?)",
        STEP_COLOURS[5],
        "The third AI model is called nnU-Net. It is the most detailed. It goes through "
        "EVERY SINGLE PIXEL and decides — is this pixel part of a tumor or normal tissue? "
        "The output is a full 256×256 black-and-white map: white pixels = tumor, "
        "black pixels = normal. Like a doctor coloring in the exact tumor boundary.",
        [
            "models/nnunet_segmenter.py        →  defines the nnU-Net encoder-decoder architecture",
            "inference/predict_pipeline.py      →  _load_nnunet_model() loads weights, _nnunet_predict_mask() runs prediction",
            "datasets/trained_models/nnunet_segmenter.pth  →  the saved trained model file",
        ],
        [
            "def _nnunet_predict_mask(img_n):",
            "    tensor = torch.tensor(img_n).unsqueeze(0).unsqueeze(0).float()",
            "    pred = model(tensor)    # output: (1,1,256,256)",
            "    # pixels > 0.5 = tumor (white), rest = normal (black)",
            "    mask = (pred.squeeze().numpy() > 0.5).astype(np.uint8) * 255",
            "    return mask   # 256x256 white/black image",
        ], s)

    # ══════════════════════════════════════════════════════════════════
    #  STEP 5
    # ══════════════════════════════════════════════════════════════════
    step_box(story, 5, "⚖️", "Three Opinions Are Combined Into One Decision",
        STEP_COLOURS[6],
        "All three AI models give their opinion. These opinions are combined using "
        "a weighted voting system. The CNN (yes/no doctor) gets 45% of the vote because "
        "it directly answers the question. The Swin gets 25%, the nnU-Net gets 20%, "
        "and the 7 manual features get 10%. The combined score is compared to a threshold. "
        "Above the threshold = Tumour Present. Below = No Tumour Detected.",
        [
            "inference/predict_pipeline.py  →  lines 477–523 (weighted fusion + final decision)",
            "datasets/thresholds.json       →  stores the fine-tuned decision threshold value",
        ],
        [
            "# predict_pipeline.py lines 477-523",
            "weighted_score += 0.45 * cnn_prob        # CNN     → 45% vote",
            "weighted_score += 0.25 * swin_conf        # Swin    → 25% vote",
            "weighted_score += 0.20 * nnunet_conf      # nnUNet  → 20% vote",
            "weighted_score += 0.10 * feature_score    # 7 clues → 10% vote",
            "",
            "combined_score = weighted_score / total_weight",
            "is_tumour = combined_score >= decision_threshold  # True or False",
            "prediction = 'Tumour Present' if is_tumour else 'No Tumour Detected'",
        ], s)

    # ══════════════════════════════════════════════════════════════════
    #  STEP 6
    # ══════════════════════════════════════════════════════════════════
    step_box(story, 6, "🖼️", "4 Result Images Are Generated",
        STEP_COLOURS[7],
        "The system creates 4 images to show the doctor exactly what was found. "
        "Image 1: the original scan. Image 2: the scan with a colored rectangle drawn "
        "around the suspected tumor. Image 3: the scan with the tumor pixels colored in. "
        "Image 4: a heatmap showing which areas had unusual texture. All are converted "
        "to text (Base64) so they can be sent in one response to the browser.",
        [
            "inference/predict_pipeline.py  →  _vis_bbox() draws bounding box (line 382)",
            "inference/predict_pipeline.py  →  _vis_seg() draws segmentation overlay (line 391)",
            "inference/predict_pipeline.py  →  _vis_heatmap() draws heatmap (line 402)",
            "inference/predict_pipeline.py  →  _b64() converts image to Base64 text (line 378)",
            "webapp/templates/upload.html   →  displays the 4 images in the browser",
        ],
        [
            "# predict_pipeline.py",
            "'original_b64' = _b64(orig_rgb)              # raw uploaded image",
            "'bbox_b64'     = _vis_bbox(gray, bbox, ...)  # image + colored rectangle",
            "'seg_b64'      = _vis_seg(gray, seg_mask,..) # image + tumor colored overlay",
            "'heatmap_b64'  = _vis_heatmap(img_n,var_map) # CT + heterogeneity side by side",
        ], s)

    # ══════════════════════════════════════════════════════════════════
    #  STEP 7
    # ══════════════════════════════════════════════════════════════════
    step_box(story, 7, "💾", "Result Saved, Shown & PDF Available",
        STEP_COLOURS[8],
        "The final result is saved to the database so doctors can look back at it "
        "any time. The result is sent to the browser and displayed on screen showing "
        "the prediction, confidence %, tumor size in mm², and all 4 images. "
        "The doctor can also click Download Report to get a professional A4 PDF.",
        [
            "database/db.py              →  insert_scan() saves the result (tries Supabase → PostgreSQL → in-memory)",
            "webapp/app.py               →  returns the JSON result to the browser (line 113)",
            "webapp/templates/upload.html →  displays results on screen",
            "webapp/templates/history.html →  shows all past scans",
            "webapp/templates/dashboard.html →  shows overall statistics",
            "utils/pdf_report.py          →  generate_pdf_report() creates A4 PDF on demand",
        ],
        [
            "# app.py",
            "insert_scan(filename, prediction, confidence, ...)  # save to DB",
            "return jsonify({'success': True, 'result': result}) # send to browser",
            "",
            "# db.py  (priority order)",
            "1. sb.table('scans').insert(record).execute()  # Supabase",
            "2. cur.execute('INSERT INTO scans ...')         # PostgreSQL",
            "3. _memory_insert(record)                       # in-memory fallback",
            "",
            "# pdf_report.py",
            "def generate_pdf_report(scan_data, result):",
            "    doc.build(story)   # builds A4 PDF",
            "    return pdf_bytes   # returned as download",
        ], s)

    # ══════════════════════════════════════════════════════════════════
    #  QUICK REFERENCE TABLE
    # ══════════════════════════════════════════════════════════════════
    story.append(Paragraph("Quick Reference — Step → File Map",
        ParagraphStyle("QR", parent=getSampleStyleSheet()["Heading1"],
                       fontSize=14, textColor=colors.HexColor("#E63946"),
                       spaceBefore=10, spaceAfter=6)))
    story.append(HRFlowable(width="100%", thickness=1.5,
                             color=colors.HexColor("#E63946")))
    story.append(Spacer(1, 0.3*cm))

    map_data = [
        ["Step", "What Happens", "Key File(s)"],
        ["1",  "Upload image",          "upload.html  +  app.py"],
        ["2",  "Clean & resize",        "predict_pipeline.py  +  preprocess.py"],
        ["3",  "Extract 7 features",    "predict_pipeline.py → _extract_features()"],
        ["4a", "CNN yes/no",            "cnn_classifier.py  +  _cnn_predict()"],
        ["4b", "Swin draws box",        "swin_localizer.py  +  _swin_predict_bbox()"],
        ["4c", "nnUNet paints pixels",  "nnunet_segmenter.py  +  _nnunet_predict_mask()"],
        ["5",  "Combine 3 votes",       "predict_pipeline.py lines 477–523  +  thresholds.json"],
        ["6",  "Generate 4 images",     "predict_pipeline.py → _vis_bbox / _vis_seg / _vis_heatmap"],
        ["7",  "Save + show + PDF",     "db.py  +  app.py  +  upload.html  +  pdf_report.py"],
    ]

    map_col = [1*cm, 4.5*cm, 11.1*cm]
    mt = Table(map_data, colWidths=map_col, repeatRows=1)
    mt.setStyle(TableStyle([
        ("BACKGROUND",    (0,0),(-1,0),  colors.HexColor("#1a1a2e")),
        ("TEXTCOLOR",     (0,0),(-1,0),  colors.white),
        ("FONTNAME",      (0,0),(-1,0),  "Helvetica-Bold"),
        ("FONTSIZE",      (0,0),(-1,-1), 9),
        ("FONTNAME",      (0,1),(0,-1),  "Helvetica-Bold"),
        ("TEXTCOLOR",     (0,1),(0,-1),  colors.HexColor("#E63946")),
        ("ROWBACKGROUNDS",(0,1),(-1,-1), [colors.HexColor("#f8f8fb"), colors.white]),
        ("GRID",          (0,0),(-1,-1), 0.3, colors.HexColor("#cccccc")),
        ("PADDING",       (0,0),(-1,-1), 6),
        ("VALIGN",        (0,0),(-1,-1), "MIDDLE"),
    ]))
    story.append(mt)
    story.append(Spacer(1, 0.5*cm))

    # Footer
    story.append(HRFlowable(width="100%", thickness=0.4,
                             color=colors.HexColor("#cccccc")))
    story.append(Spacer(1, 0.2*cm))
    story.append(Paragraph(
        "Pancreatic Tumor Detection System — Upload Flow Documentation",
        s["footer"]))

    doc.build(story)


def generate_steps_pdf_bytes() -> bytes:
    """Build the upload steps explanation PDF in memory and return raw PDF bytes."""
    buffer = io.BytesIO()
    _build_into(buffer)
    return buffer.getvalue()


def build(output_path: Path | str = OUT) -> Path:
    """Write the upload steps explanation PDF to disk and return its path."""
    target = Path(output_path)
    _build_into(str(target))
    print(f"PDF saved -> {target}")
    return target


if __name__ == "__main__":
    build()
