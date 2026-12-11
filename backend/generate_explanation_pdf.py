"""
Generates a plain-English PDF explanation of the Pancreatic Tumor Detection project.
Run: python generate_explanation_pdf.py
Output: project_explanation.pdf  (same folder as this script)
"""

import io
from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import cm
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, HRFlowable,
    Table, TableStyle
)
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_JUSTIFY
from pathlib import Path

OUT = Path(__file__).parent / "project_explanation.pdf"

# ── Styles ────────────────────────────────────────────────────────────────────
def build_styles():
    base = getSampleStyleSheet()
    return {
        "title": ParagraphStyle("PTD_Title", parent=base["Title"],
            fontSize=22, textColor=colors.HexColor("#1a1a2e"),
            spaceAfter=4, alignment=TA_CENTER),

        "subtitle": ParagraphStyle("PTD_Sub", parent=base["Normal"],
            fontSize=11, textColor=colors.HexColor("#555570"),
            alignment=TA_CENTER, spaceAfter=16),

        "h1": ParagraphStyle("PTD_H1", parent=base["Heading1"],
            fontSize=15, textColor=colors.HexColor("#E63946"),
            spaceBefore=18, spaceAfter=6),

        "h2": ParagraphStyle("PTD_H2", parent=base["Heading2"],
            fontSize=12, textColor=colors.HexColor("#1a1a2e"),
            spaceBefore=12, spaceAfter=4),

        "body": ParagraphStyle("PTD_Body", parent=base["Normal"],
            fontSize=10, textColor=colors.HexColor("#2d2d2d"),
            leading=17, alignment=TA_JUSTIFY),

        "file": ParagraphStyle("PTD_File", parent=base["Normal"],
            fontSize=9, textColor=colors.HexColor("#0a7a5e"),
            leading=14, leftIndent=12),

        "footer": ParagraphStyle("PTD_Footer", parent=base["Normal"],
            fontSize=8, textColor=colors.HexColor("#aaaaaa"),
            alignment=TA_CENTER),

        "flow": ParagraphStyle("PTD_Flow", parent=base["Normal"],
            fontSize=9, textColor=colors.HexColor("#2d2d2d"),
            fontName="Courier", leading=14, leftIndent=12),
    }


def hr(story):
    story.append(Spacer(1, 0.2*cm))
    story.append(HRFlowable(width="100%", thickness=0.5,
                             color=colors.HexColor("#cccccc")))
    story.append(Spacer(1, 0.2*cm))


def section_hr(story, colour="#E63946"):
    story.append(Spacer(1, 0.1*cm))
    story.append(HRFlowable(width="100%", thickness=1.5,
                             color=colors.HexColor(colour)))
    story.append(Spacer(1, 0.3*cm))


def add_flow_box(story, lines, s):
    """Courier-style light box for flow diagram."""
    data = [[Paragraph(line, s["flow"])] for line in lines]
    t = Table(data, colWidths=[16*cm])
    t.setStyle(TableStyle([
        ("BACKGROUND", (0,0),(-1,-1), colors.HexColor("#f4f4f8")),
        ("BOX",        (0,0),(-1,-1), 0.5, colors.HexColor("#cccccc")),
        ("LEFTPADDING",(0,0),(-1,-1), 10),
        ("TOPPADDING", (0,0),(-1,-1), 6),
        ("BOTTOMPADDING",(0,0),(-1,-1), 6),
    ]))
    story.append(t)
    story.append(Spacer(1, 0.4*cm))


def _build_pdf_into(target) -> None:
    doc = SimpleDocTemplate(target, pagesize=A4,
                            leftMargin=2.2*cm, rightMargin=2.2*cm,
                            topMargin=2.5*cm, bottomMargin=2.5*cm)
    s = build_styles()
    story = []

    # ── Cover ──────────────────────────────────────────────────────────────
    story.append(Spacer(1, 1.5*cm))
    story.append(Paragraph("Pancreatic Tumor Detection System", s["title"]))
    story.append(Paragraph("Plain-English Project Explanation", s["subtitle"]))
    section_hr(story)

    story.append(Paragraph(
        "This document explains, in simple plain English, how the Pancreatic "
        "Tumor Detection project works from the moment a doctor uploads a CT scan "
        "to the moment a result appears on screen. No technical jargon — just what "
        "each part does and which file is responsible for it.",
        s["body"]))
    story.append(Spacer(1, 0.6*cm))

    # ── What is this project ───────────────────────────────────────────────
    story.append(Paragraph("What Is This Project?", s["h1"]))
    section_hr(story, "#1a1a2e")
    story.append(Paragraph(
        "This is a website where a doctor uploads a CT scan image of a patient's "
        "abdomen, and the system tells them whether the patient has a pancreatic tumor "
        "or not. It also shows exactly where in the image the tumor is, how big it is, "
        "and lets the doctor download a PDF medical report.",
        s["body"]))
    story.append(Spacer(1, 0.5*cm))

    # ── File explanations ──────────────────────────────────────────────────
    story.append(Paragraph("Key Files and What They Do", s["h1"]))
    section_hr(story, "#1a1a2e")

    files = [
        ("🌐  webapp/app.py — The Website",
         "#2980b9",
         [
             "This file runs the website. Think of it as the front desk of a hospital.",
             "• Shows the upload page where the doctor submits a CT scan.",
             "• Receives the uploaded file and validates its format.",
             "• Calls the analysis engine to process the image.",
             "• Saves the result to the database.",
             "• Returns the diagnosis to the doctor on screen.",
             "• Also serves a History page (all past scans) and a Dashboard (overall statistics).",
         ]),
        ("🧠  inference/predict_pipeline.py — The Main Brain",
         "#c0392b",
         [
             "This is the most important file. When an image is uploaded, everything happens here.",
             "1. Reads the image — understands DICOM medical files, NIfTI 3D volumes, or plain PNG/JPG.",
             "2. Cleans and resizes — makes it 256×256 and adjusts brightness so all images are comparable.",
             "3. Focuses on the pancreas region — the middle portion of the image.",
             "4. Runs 3 AI models to analyse the image.",
             "5. Combines all results — the 3 models vote together to make a final decision.",
             "6. Draws the result — creates a bounding box image, segmentation overlay, and heatmap.",
             "7. Returns everything — sends back the diagnosis, confidence score, tumor size, and visuals.",
         ]),
        ("🔵  models/cnn_classifier.py — The Yes/No Doctor (ResNet-18 CNN)",
         "#2980b9",
         [
             "This file defines an AI model called ResNet-18 that looks at the entire CT scan and",
             "answers one simple question: Does this person have a tumor — Yes or No?",
             "It gives a confidence percentage — for example 73% sure there is a tumor.",
             "It is like a radiologist who has seen thousands of CT scans and learned to spot tumors.",
             "The trained model is saved at: datasets/trained_models/resnet18_classifier.pth",
             "Weight in the final decision: 45% (largest contribution).",
         ]),
        ("🟢  models/swin_localizer.py — The Pointer Doctor (Swin Transformer)",
         "#27ae60",
         [
             "This file defines an AI model called Swin Transformer that does not just say yes/no.",
             "Instead, it DRAWS A RECTANGLE around where the tumor is in the image.",
             "It understands the big picture by looking at the image in overlapping windows,",
             "allowing it to know where the pancreas sits relative to other organs.",
             "It outputs 4 numbers — left, top, right, bottom edges of the rectangle.",
             "The trained model is saved at: datasets/trained_models/swin_localizer.pth",
             "Weight in the final decision: 25%.",
         ]),
        ("🔴  models/nnunet_segmenter.py — The Painter Doctor (nnU-Net)",
         "#c0392b",
         [
             "This file defines an AI model called nnU-Net that goes even further.",
             "It COLORS EXACTLY WHICH PIXELS are tumor and which are normal tissue,",
             "like painting over the tumor with a red brush on the image.",
             "It works like a funnel — squeezes the image down, learns big features,",
             "then expands back to full size marking each pixel as tumor or normal.",
             "Skip connections let it remember fine details from the compression phase.",
             "The trained model is saved at: datasets/trained_models/nnunet_segmenter.pth",
             "Weight in the final decision: 20%.",
         ]),
        ("⚙️  preprocessing/preprocess.py — The Image Cleaner",
         "#8e44ad",
         [
             "Before any model sees an image during training, this file first cleans it.",
             "• Loads the file (DICOM, NIfTI, JPG, or PNG).",
             "• Clips extreme brightness values (removes noise from bone or air).",
             "• Smooths the image to remove camera noise.",
             "• Crops to the central body region where the pancreas sits.",
             "• Resizes to a standard 256×256.",
             "• Normalizes all pixel values to a 0–1 range.",
             "This ensures all images look consistent before training begins.",
         ]),
        ("🎲  preprocessing/augmentation.py — The Variety Creator",
         "#8e44ad",
         [
             "During training, there are often not enough CT scan images available.",
             "This file creates more variety by randomly modifying existing training images:",
             "• Rotates them slightly  • Flips them left-right  • Shifts them a bit",
             "• Zooms in or out slightly  • Adds brightness changes  • Adds tiny noise",
             "• Applies elastic warping (like stretching a rubber sheet — most realistic).",
             "This helps the AI learn general patterns rather than memorizing specific scans.",
         ]),
        ("💾  database/db.py — The Record Keeper",
         "#e67e22",
         [
             "Every time a scan is analyzed, this file saves the result permanently.",
             "It tries to save in this order:",
             "  1. Supabase  (cloud database — fastest and most reliable)",
             "  2. PostgreSQL  (direct database connection — backup)",
             "  3. In-memory  (temporary — data lost on restart — last resort)",
             "It also retrieves past scans for the History page and computes",
             "summary statistics (total scans, tumor rate, average confidence) for the Dashboard.",
         ]),
        ("📊  utils/metrics.py — The Accuracy Checker",
         "#2c3e50",
         [
             "After training, this file measures how well each model performed.",
             "• For the CNN: checks accuracy, precision, recall, F1 score.",
             "• For the Swin Transformer: checks how well bounding boxes matched ground truth (IoU).",
             "• For the nnU-Net: checks how well pixel masks matched ground truth (Dice Score).",
             "Used only during training/evaluation — not during live website use.",
         ]),
        ("📄  utils/pdf_report.py — The Report Writer",
         "#2c3e50",
         [
             "When a doctor clicks Download Report, this file generates a professional A4 PDF.",
             "The PDF contains:",
             "  • Patient scan file name and date",
             "  • Diagnosis (Tumor Present / No Tumor Detected)",
             "  • Confidence percentage",
             "  • Tumor pixel count and estimated area in mm²",
             "  • A medical disclaimer note",
             "Formatted nicely with colored tables and headers.",
         ]),
        ("📁  datasets/thresholds.json — The Calibration Memory",
         "#16a085",
         [
             "This file stores fine-tuned decision thresholds discovered after running the",
             "system on a labeled validation dataset.",
             "Instead of always using a generic 'if score > 0.5' rule, the system uses",
             "carefully computed thresholds that minimize false alarms while catching real tumors.",
             "If this file does not exist, the system falls back to safe built-in guesses.",
         ]),
        ("🏋️  train_models.py / train_swin.py / train_nnunet.py — Training Scripts",
         "#7f8c8d",
         [
             "These files are run once offline (not by website users) to teach each AI model",
             "from labeled CT scan data. After training, the learned knowledge is saved into",
             ".pth files inside datasets/trained_models/.",
         ]),
        ("🔍  calibrate_and_predict.py — The Calibration Script",
         "#7f8c8d",
         [
             "After training, a doctor or data scientist runs this script to fine-tune the",
             "decision thresholds on a separate labeled dataset.",
             "The result is saved into datasets/thresholds.json, making future predictions",
             "more accurate and reducing false positives.",
         ]),
    ]

    for title, colour, points in files:
        story.append(Paragraph(title, s["h2"]))
        story.append(HRFlowable(width="100%", thickness=1,
                                 color=colors.HexColor(colour)))
        story.append(Spacer(1, 0.2*cm))
        for pt in points:
            story.append(Paragraph(pt, s["body"]))
        story.append(Spacer(1, 0.5*cm))

    # ── Three Models Comparison Table ──────────────────────────────────────
    story.append(Paragraph("The Three AI Models — Quick Comparison", s["h1"]))
    section_hr(story, "#1a1a2e")

    header = ["", "ResNet-18 CNN", "Swin Transformer", "nnU-Net"]
    rows = [
        ["Purpose",       "Yes / No decision",      "Where is the tumor?",   "Which exact pixels?"],
        ["Output",        "Single % probability",   "Bounding box (x1,y1,x2,y2)", "Full pixel mask"],
        ["Strength",      "Fast global judgment",   "Location understanding", "Precise boundaries"],
        ["Decision weight","45%",                   "25%",                   "20%"],
        ["Training metric","Accuracy + F1",         "IoU score",             "Dice score"],
        ["Saved file",    "resnet18_classifier.pth","swin_localizer.pth",    "nnunet_segmenter.pth"],
        ["If not loaded", "Feature engine takes over","Box from blobs used", "Blob mask used"],
    ]

    tdata = [header] + rows
    col_w = [3.8*cm, 3.8*cm, 3.8*cm, 4.6*cm]
    t = Table(tdata, colWidths=col_w, repeatRows=1)
    t.setStyle(TableStyle([
        ("BACKGROUND",  (0,0), (-1,0), colors.HexColor("#1a1a2e")),
        ("TEXTCOLOR",   (0,0), (-1,0), colors.white),
        ("FONTNAME",    (0,0), (-1,0), "Helvetica-Bold"),
        ("FONTSIZE",    (0,0), (-1,-1), 8.5),
        ("FONTNAME",    (0,1), (0,-1), "Helvetica-Bold"),
        ("TEXTCOLOR",   (0,1), (0,-1), colors.HexColor("#1a1a2e")),
        ("ROWBACKGROUNDS",(0,1),(-1,-1),[colors.HexColor("#f8f8fb"), colors.white]),
        ("GRID",        (0,0), (-1,-1), 0.3, colors.HexColor("#cccccc")),
        ("PADDING",     (0,0), (-1,-1), 6),
        ("VALIGN",      (0,0), (-1,-1), "MIDDLE"),
    ]))
    story.append(t)
    story.append(Spacer(1, 0.6*cm))

    # ── Complete Journey ───────────────────────────────────────────────────
    story.append(Paragraph("The Complete Journey of Your Uploaded Image", s["h1"]))
    section_hr(story, "#1a1a2e")

    flow = [
        "You click Upload",
        "       ↓",
        "app.py  →  receives your file, validates format, saves to static/uploads/",
        "       ↓",
        "predict_pipeline.py  →  takes full control:",
        "   → reads the image (DICOM / NIfTI / PNG/JPG)",
        "   → cleans and resizes to 256×256",
        "   → extracts 7 hand-crafted features from the pancreas area",
        "   → asks all 3 AI models simultaneously",
        "         ↓                ↓                  ↓",
        "   CNN says:         Swin says:         nnUNet says:",
        "   '73% tumor'       'box at [0.3,0.4,  'these pixels are",
        "                      0.6, 0.7]'         tumor'",
        "         ↓",
        "   Combines votes:  45% CNN + 25% Swin + 20% nnUNet + 10% features",
        "         ↓",
        "   Makes final decision: TUMOUR PRESENT or NO TUMOUR DETECTED",
        "         ↓",
        "   Generates 4 visuals: original image, bounding box, mask overlay, heatmap",
        "         ↓",
        "db.py  →  saves result to Supabase / PostgreSQL / in-memory",
        "         ↓",
        "Doctor sees result on screen",
        "         ↓",
        "Doctor clicks Download  →  pdf_report.py generates A4 PDF report",
    ]
    add_flow_box(story, flow, s)

    # ── Footer ─────────────────────────────────────────────────────────────
    hr(story)
    story.append(Paragraph(
        "Pancreatic Tumor Detection System — Project Documentation  |  AI Research Tool",
        s["footer"]))

    doc.build(story)


def generate_explanation_pdf_bytes() -> bytes:
    """Build the project explanation PDF in memory and return raw PDF bytes."""
    buffer = io.BytesIO()
    _build_pdf_into(buffer)
    return buffer.getvalue()


def build_pdf(output_path: Path | str = OUT) -> Path:
    """Write the project explanation PDF to disk and return its path."""
    target = Path(output_path)
    _build_pdf_into(str(target))
    print(f"PDF saved -> {target}")
    return target


if __name__ == "__main__":
    build_pdf()
