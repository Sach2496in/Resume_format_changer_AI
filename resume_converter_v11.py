"""
Resume Format Converter â€” Dynamic Template Support
Converts any resume to match any template format using GPT-4o + ReportLab.
Usage: python resume_converter.py --resume resume.pdf --template template.pdf --output result.pdf
"""

import argparse
import base64
import json
import os
import sys
import shutil
import uuid
from pathlib import Path
from typing import Optional

import pdfplumber
import fitz  # pymupdf
from openai import OpenAI
from dotenv import load_dotenv

from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.lib.units import mm
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.enums import TA_LEFT, TA_CENTER, TA_RIGHT
from reportlab.platypus import (
    BaseDocTemplate, Frame, PageTemplate,
    Paragraph, Spacer, HRFlowable, KeepTogether, FrameBreak
)

# Load .env from the same directory as this file.
load_dotenv(dotenv_path=Path(__file__).resolve().parent / ".env")


# -------------------------------------------------------------
# HELPERS
# -------------------------------------------------------------
def hex_to_color(hex_str: str, fallback="#000000"):
    try:
        h = str(hex_str).strip().lstrip("#")
        if len(h) == 3:
            h = "".join(c * 2 for c in h)
        return colors.Color(
            int(h[0:2], 16) / 255.0,
            int(h[2:4], 16) / 255.0,
            int(h[4:6], 16) / 255.0
        )
    except Exception:
        return hex_to_color(fallback)


def parse_size(val, default=10):
    try:
        return max(6, min(40, int(str(val).replace("px","").replace("pt","").strip())))
    except Exception:
        return default


FONT_MAP = {
    "helvetica":   ("Helvetica",   "Helvetica-Bold",   "Helvetica-Oblique"),
    "arial":       ("Helvetica",   "Helvetica-Bold",   "Helvetica-Oblique"),
    "times":       ("Times-Roman", "Times-Bold",       "Times-Italic"),
    "times-roman": ("Times-Roman", "Times-Bold",       "Times-Italic"),
    "georgia":     ("Times-Roman", "Times-Bold",       "Times-Italic"),
    "courier":     ("Courier",     "Courier-Bold",     "Courier-Oblique"),
}

def get_fonts(family: str):
    return FONT_MAP.get(family.lower().strip(),
                        ("Helvetica", "Helvetica-Bold", "Helvetica-Oblique"))


# -------------------------------------------------------------
# STEP 1: Extract text from any PDF
# -------------------------------------------------------------
def extract_text(pdf_path: str) -> str:
    content = []
    with pdfplumber.open(pdf_path) as pdf:
        for i, page in enumerate(pdf.pages, 1):
            text = page.extract_text()
            if text:
                content.append(f"--- Page {i} ---\n{text}")
    return "\n\n".join(content)


# -------------------------------------------------------------
# STEP 2: Extract header/footer text by coordinates
# -------------------------------------------------------------
def extract_header_footer(pdf_path: str) -> dict:
    result = {"logo_text": "", "footer_text": ""}
    with pdfplumber.open(pdf_path) as pdf:
        page   = pdf.pages[0]
        page_h = page.height
        page_w = page.width
        header_threshold = page_h * 0.15
        footer_threshold = page_h * 0.88
        logo_x_threshold = page_w * 0.55
        logo_words   = []
        footer_words = []
        for w in page.extract_words():
            y = w.get("top", 0)
            x = w.get("x0",  0)
            t = w.get("text","").strip()
            if not t: continue
            if y < header_threshold and x > logo_x_threshold:
                logo_words.append(t)
            elif y > footer_threshold:
                footer_words.append(t)
        result["logo_text"]   = " ".join(logo_words).strip()
        result["footer_text"] = " ".join(footer_words).strip()
    return result


# -------------------------------------------------------------
# STEP 3: Convert PDF to images
# -------------------------------------------------------------
def pdf_to_images(pdf_path: str) -> list:
    encoded = []
    doc = fitz.open(pdf_path)
    for page in doc:
        mat = fitz.Matrix(200 / 72, 200 / 72)
        pix = page.get_pixmap(matrix=mat)
        encoded.append(base64.b64encode(pix.tobytes("png")).decode("utf-8"))
    doc.close()
    return encoded


# -------------------------------------------------------------
# STEP 4: Analyze template â€” GPT-4o for visual style + section fields
# -------------------------------------------------------------
def analyze_template(client: OpenAI, template_images: list,
                     template_text: str, hf: dict) -> dict:
    print("\n[3/5] Analyzing template with GPT-4o...")

    content = []
    logo_is_image = not hf.get("logo_text", "")
    if logo_is_image:
        content.append({"type": "text", "text":
            "IMPORTANT: Look at the top-right corner of the template image. "
            "There is a company logo or name there as an image/graphic. "
            "Read that company name exactly and put it in header.logo_text in your JSON."
        })
    for i, img in enumerate(template_images):
        content.append({"type": "text", "text": f"Template Page {i+1}:"})
        content.append({"type": "image_url",
                        "image_url": {"url": f"data:image/png;base64,{img}"}})

    content.append({"type": "text", "text": f"""
Already extracted from PDF coordinates:
- Footer text: "{hf['footer_text']}"
- Logo text (if empty, read from image top-right corner): "{hf['logo_text']}"

Full template text:
{template_text}

Analyze the template image and text carefully. Return ONLY this JSON:

{{
  "layout": {{
    "type": "single_column or two_column",
    "sidebar_position": "left or right",
    "sidebar_width_percent": 30
  }},
  "colors": {{
    "header_background": "#hex or none",
    "sidebar_background": "#hex or none",
    "page_background": "#ffffff",
    "name_color": "#hex",
    "role_color": "#hex",
    "section_heading_color": "#hex",
    "body_text_color": "#hex",
    "divider_color": "#hex",
    "footer_text_color": "#hex",
    "footer_bar_color": "#hex or none"
  }},
  "typography": {{
    "font_family": "Helvetica or Times-Roman or Courier",
    "name_font_size": 16,
    "role_font_size": 12,
    "section_heading_font_size": 11,
    "body_font_size": 9
  }},
  "margins": {{
    "left_mm": 18,
    "right_mm": 18,
    "top_mm": 10,
    "col_padding_mm": 5
  }},
  "header": {{
    "logo_text": "company name from top-right corner of image",
    "logo_position": "left or right or none",
    "name_alignment": "left or center or right",
    "show_role_under_name": true,
    "has_divider_after_header": true,
    "has_contact_in_header": false
  }},
  "sections": {{
    "order": ["exact section names as written in template body"],
    "sidebar_sections": [],
    "main_sections": [],
    "section_fields": {{
      "Section Name": ["Field1", "Field2", "Field3"]
    }}
  }},
  "footer": {{
    "has_colored_bar": true
  }},
  "styling": {{
    "section_divider": true,
    "bullet_char": "\u2022",
    "section_heading_uppercase": false
  }}
}}

Rules:
- font_size = plain integers only
- font_family = Helvetica, Times-Roman, or Courier only
- Section names = EXACTLY as written in template body
- If single_column, sidebar_sections = []
- section_fields is CRITICAL: for EVERY section in order[], list ALL sub-field labels
  that appear inside that section in the template.
  Example: "Project Details": ["Project", "Technology", "Duration", "Description", "Responsibilities"]
  Example: "Technical Skills": []
  Example: "Profile Summary": []
  Example: "Certifications": ["Certification Name", "Year"]
  Look carefully â€” every label followed by a colon (:) in the template body is a field.
  This tells the AI exactly what data to extract from the resume for each section.
"""})

    resp = client.chat.completions.create(
        model="gpt-4o",
        response_format={"type": "json_object"},
        messages=[{"role": "user", "content": content}],
        max_tokens=2000
    )
    fmt = json.loads(resp.choices[0].message.content)
    fmt.setdefault("header", {})
    fmt.setdefault("footer", {})
    fmt["footer"]["footer_text"] = hf["footer_text"]
    if hf.get("logo_text"):
        fmt["header"]["logo_text"] = hf["logo_text"]

    print(f"      Layout   : {fmt.get('layout',{}).get('type','?')}")
    print(f"      Sections : {fmt.get('sections',{}).get('order',[])}")
    print(f"      Fields   : {fmt.get('sections',{}).get('section_fields',{})}")
    print(f"      Font     : {fmt.get('typography',{}).get('font_family','?')}")
    print(f"      Logo     : '{fmt['header'].get('logo_text','')}'"  )
    print(f"      Footer   : '{fmt['footer'].get('footer_text','')}'" )
    return fmt


# -------------------------------------------------------------
# STEP 5: Extract & remap resume content using section fields
# -------------------------------------------------------------
def extract_resume_data(client: OpenAI, resume_text: str, fmt: dict) -> dict:
    print("\n[4/5] Extracting and remapping resume content...")
    sections      = fmt.get("sections", {}).get("order", [])
    section_fields = fmt.get("sections", {}).get("section_fields", {})

    # Build a clear field map string for the prompt
    field_map_lines = []
    for sec in sections:
        fields = section_fields.get(sec, [])
        if fields:
            field_map_lines.append(f'  - "{sec}": has fields: {fields}')
        else:
            field_map_lines.append(f'  - "{sec}": free text or list')
    field_map_str = "\n".join(field_map_lines)

    prompt = f"""You are a professional resume parser.

RESUME TEXT:
{resume_text}

TARGET TEMPLATE SECTIONS AND THEIR FIELDS:
{field_map_str}

Rules:
1. Extract ALL content EXACTLY as written â€” do not add, change or remove anything
2. Map content to the closest matching template section name
3. For "role": check top of resume first, then experience/projects/industrial exposure. NEVER leave empty.
4. For each section, use the field list above to know exactly what sub-fields to extract.
   - If a section has fields like ["Project", "Technology", "Duration", "Description", "Responsibilities"],
     extract each of those fields from the resume and put them in metadata with the exact field name as key.
   - If a section has no fields (free text), use "text" for summaries or "items" for lists.
5. Return ONLY this JSON:

{{
  "personal_info": {{
    "name": "",
    "role": "",
    "email": "",
    "phone": "",
    "location": "",
    "linkedin": "",
    "github": "",
    "website": ""
  }},
  "sections": [
    {{
      "title": "exact section name from template",
      "type": "summary or skills or experience or education or projects or certifications or other",
      "content": {{
        "text": "use for free-text sections like Profile Summary",
        "items": ["use for simple list sections like Technical Skills"],
        "entries": [
          {{
            "heading": "primary heading â€” e.g. project name, job title, degree",
            "subheading": "secondary â€” e.g. company, institution",
            "duration": "date range if present",
            "location": "location if present",
            "description": "description text if present",
            "bullets": ["bullet points / responsibilities"],
            "metadata": {{
              "FieldName": "value â€” use EXACT field names from the template section_fields"
            }}
          }}
        ]
      }}
    }}
  ]
}}

IMPORTANT for metadata:
- Use the EXACT field names from the template (e.g. "Technology", "Duration", "Description")
- For Project Details: each project is one entry. Put Project name in heading,
  Technology/Duration/Description in metadata, Responsibilities as bullets.
- For Certifications: each cert is one entry with name in heading, year/issuer in metadata.
- For Education: each degree is one entry with degree in heading, institution in subheading.
- For Experience/Industrial Exposure: each role is one entry."""

    resp = client.chat.completions.create(
        model="gpt-4o",
        response_format={"type": "json_object"},
        messages=[{"role": "user", "content": prompt}],
        max_tokens=4000
    )
    data = json.loads(resp.choices[0].message.content)
    print(f"      Name     : {data.get('personal_info',{}).get('name','N/A')}")
    print(f"      Role     : {data.get('personal_info',{}).get('role','N/A')}")
    print(f"      Sections : {[s.get('title') for s in data.get('sections',[])]}")
    return data


# -------------------------------------------------------------
# STEP 6: Build PDF
# Header drawn on CANVAS (not in a frame) â€” fixes content
# jumping to page 2
# -------------------------------------------------------------
def build_pdf(data: dict, fmt: dict, output_path: str):
    print(f"\n[5/5] Building PDF: {output_path}")

    clr          = fmt.get("colors", {})
    typo         = fmt.get("typography", {})
    layout       = fmt.get("layout", {})
    header_cfg   = fmt.get("header", {})
    footer_cfg   = fmt.get("footer", {})
    styling      = fmt.get("styling", {})
    margins_cfg  = fmt.get("margins", {})
    sections_cfg = fmt.get("sections", {})

    font_normal, font_bold, font_italic = get_fonts(typo.get("font_family", "Helvetica"))

    def get_color(key):
        val = clr.get(key, "none")
        return hex_to_color(val) if val and str(val).lower() not in ("none", "") else None

    c_page_bg    = hex_to_color(clr.get("page_background",       "#ffffff"))
    c_header_bg  = get_color("header_background")
    c_sidebar_bg = get_color("sidebar_background")
    c_name       = hex_to_color(clr.get("name_color",            "#000000"))
    c_role_clr   = hex_to_color(clr.get("role_color",            "#555555"))
    c_heading    = hex_to_color(clr.get("section_heading_color", "#000000"))
    c_body       = hex_to_color(clr.get("body_text_color",       "#333333"))
    c_divider    = hex_to_color(clr.get("divider_color",         "#cccccc"))
    c_footer_txt = hex_to_color(clr.get("footer_text_color",     "#888888"))
    c_footer_bar = get_color("footer_bar_color")
    c_sidebar_txt = colors.white if c_sidebar_bg else c_body

    sz_name    = parse_size(typo.get("name_font_size",            16), 16)
    sz_role    = parse_size(typo.get("role_font_size",            12), 12)
    sz_heading = parse_size(typo.get("section_heading_font_size", 11), 11)
    sz_body    = parse_size(typo.get("body_font_size",             9),  9)
    sz_contact = max(6, sz_body - 1)

    ml = margins_cfg.get("left_mm",        18) * mm
    mr = margins_cfg.get("right_mm",       18) * mm
    mt = margins_cfg.get("top_mm",         10) * mm
    cp = margins_cfg.get("col_padding_mm",  5) * mm

    page_w, page_h = A4

    info         = data.get("personal_info", {})
    logo_text    = str(header_cfg.get("logo_text", "")).strip()
    logo_pos     = header_cfg.get("logo_position", "right")
    show_role    = header_cfg.get("show_role_under_name", True) and bool(info.get("role", "").strip())
    show_contact = header_cfg.get("has_contact_in_header", True)
    show_divider = header_cfg.get("has_divider_after_header", True)
    name_align   = header_cfg.get("name_alignment", "center")
    footer_text  = str(footer_cfg.get("footer_text", "")).strip()
    has_bar      = footer_cfg.get("has_colored_bar", False)

    contact_parts = []
    if info.get("email"):    contact_parts.append(info["email"])
    if info.get("phone"):    contact_parts.append(info["phone"])
    if info.get("location"): contact_parts.append(info["location"])
    if info.get("linkedin"): contact_parts.append(info["linkedin"])
    if info.get("github"):   contact_parts.append(info["github"])
    contact_line = "  |  ".join(contact_parts)

    # -- Calculate header height precisely from actual content
    LINE_GAP = 4
    header_h  = mt
    if logo_text:                           header_h += sz_name + LINE_GAP
    header_h += sz_name + LINE_GAP          # name
    if show_role:                           header_h += sz_role + LINE_GAP
    if show_contact and contact_parts:      header_h += sz_contact + LINE_GAP
    if show_divider:                        header_h += 8
    header_h += 10                          # bottom padding

    footer_h = 14 * mm
    body_h   = page_h - header_h - footer_h

    layout_type = layout.get("type", "single_column")
    sidebar_pos = layout.get("sidebar_position", "left")
    sidebar_pct = layout.get("sidebar_width_percent", 30) / 100.0
    two_col     = layout_type in ("two_column", "sidebar") and c_sidebar_bg is not None
    sidebar_w   = page_w * sidebar_pct if two_col else 0
    main_w      = page_w - sidebar_w

    # page 2+ only shows logo (small strip), not name/role/contact
    logo_only_h = mt + (sz_name + LINE_GAP if logo_text else 0) + 8

    # -- onPage: page 1 = full header, page 2+ = logo only + footer
    def draw_page(canvas, doc):
        canvas.saveState()
        is_p1 = (doc.page == 1)
        cur_h = header_h if is_p1 else logo_only_h

        # Page background
        canvas.setFillColor(c_page_bg)
        canvas.rect(0, 0, page_w, page_h, fill=1, stroke=0)

        # Header background strip
        if c_header_bg:
            canvas.setFillColor(c_header_bg)
            canvas.rect(0, page_h - cur_h, page_w, cur_h, fill=1, stroke=0)

        # Sidebar background
        if two_col and c_sidebar_bg:
            canvas.setFillColor(c_sidebar_bg)
            x = 0 if sidebar_pos == "left" else main_w
            canvas.rect(x, footer_h, sidebar_w, body_h, fill=1, stroke=0)

        y = page_h - mt

        # Logo â€” on EVERY page
        if logo_text:
            canvas.setFont(font_bold, sz_name - 2)
            canvas.setFillColor(c_heading)
            if logo_pos == "right":
                canvas.drawRightString(page_w - mr, y, logo_text)
            elif logo_pos == "left":
                canvas.drawString(ml, y, logo_text)
            else:
                canvas.drawCentredString(page_w / 2.0, y, logo_text)
            y -= (sz_name + LINE_GAP)

        # Name / Role / Contact â€” PAGE 1 ONLY
        if is_p1:
            canvas.setFont(font_bold, sz_name)
            canvas.setFillColor(c_name)
            if name_align == "center":
                canvas.drawCentredString(page_w / 2.0, y, info.get("name", ""))
            elif name_align == "right":
                canvas.drawRightString(page_w - mr, y, info.get("name", ""))
            else:
                canvas.drawString(ml, y, info.get("name", ""))
            y -= (sz_name + LINE_GAP)

            if show_role:
                canvas.setFont(font_normal, sz_role)
                canvas.setFillColor(c_role_clr)
                if name_align == "center":
                    canvas.drawCentredString(page_w / 2.0, y, info.get("role", ""))
                elif name_align == "right":
                    canvas.drawRightString(page_w - mr, y, info.get("role", ""))
                else:
                    canvas.drawString(ml, y, info.get("role", ""))
                y -= (sz_role + LINE_GAP)

            if show_contact and contact_line:
                canvas.setFont(font_normal, sz_contact)
                canvas.setFillColor(c_role_clr)
                if name_align == "center":
                    canvas.drawCentredString(page_w / 2.0, y, contact_line)
                else:
                    canvas.drawString(ml, y, contact_line)
                y -= (sz_contact + LINE_GAP)

            if show_divider:
                canvas.setStrokeColor(c_divider)
                canvas.setLineWidth(0.8)
                canvas.line(ml, y, page_w - mr, y)

        # Footer bar + text â€” EVERY page
        if has_bar and c_footer_bar:
            canvas.setFillColor(c_footer_bar)
            canvas.rect(0, 0, page_w, 5, fill=1, stroke=0)

        if footer_text:
            canvas.setFont(font_normal, 7)
            canvas.setFillColor(c_footer_txt)
            canvas.drawCentredString(page_w / 2.0, footer_h / 2.0, footer_text)

        canvas.restoreState()

    # -- Two PageTemplates:
    # "first" â€” body starts below full header (name/role/contact)
    # "later" â€” body starts below logo-only strip (more space)
    body_h_later = page_h - logo_only_h - footer_h
    body_top_later = page_h - logo_only_h

    def make_frames(bh, start_y):
        if two_col:
            if sidebar_pos == "left":
                fs = Frame(0,        footer_h, sidebar_w, bh, leftPadding=cp, rightPadding=cp, topPadding=10, bottomPadding=10, id="sidebar")
                fm = Frame(sidebar_w,footer_h, main_w,    bh, leftPadding=cp, rightPadding=cp, topPadding=10, bottomPadding=10, id="main")
            else:
                fm = Frame(0,        footer_h, main_w,    bh, leftPadding=cp, rightPadding=cp, topPadding=10, bottomPadding=10, id="main")
                fs = Frame(main_w,   footer_h, sidebar_w, bh, leftPadding=cp, rightPadding=cp, topPadding=10, bottomPadding=10, id="sidebar")
            return [fs, fm]
        else:
            return [Frame(ml, footer_h, page_w - ml - mr, bh,
                          leftPadding=0, rightPadding=0,
                          topPadding=10, bottomPadding=10, id="main")]

    doc = BaseDocTemplate(output_path, pagesize=A4,
                          leftMargin=0, rightMargin=0,
                          topMargin=0, bottomMargin=0)
    doc.addPageTemplates([
        PageTemplate(id="first", frames=make_frames(body_h,       0), onPage=draw_page),
        PageTemplate(id="later", frames=make_frames(body_h_later, 0), onPage=draw_page),
    ])

    from reportlab.platypus import NextPageTemplate

    # -- Paragraph styles
    def S(name, font=font_normal, size=sz_body, color=None, align=TA_LEFT,
          before=0, after=2, leading=None):
        return ParagraphStyle(name,
            fontName=font, fontSize=size,
            textColor=color or c_body,
            alignment=align,
            spaceBefore=before, spaceAfter=after,
            leading=leading or (size + 4))

    st = {
        "sh":       S("sh",      font=font_bold,   size=sz_heading, color=c_heading,     before=6, after=3),
        "sh_side":  S("sh_side", font=font_bold,   size=sz_heading, color=c_sidebar_txt, before=6, after=3),
        "body":     S("body",    font=font_normal, size=sz_body,    color=c_body,        after=2),
        "body_s":   S("body_s",  font=font_normal, size=sz_body,    color=c_sidebar_txt, after=2),
        "bold":     S("bold",    font=font_bold,   size=sz_body,    color=c_body,        after=1),
        "bold_s":   S("bold_s",  font=font_bold,   size=sz_body,    color=c_sidebar_txt, after=1),
        "italic":   S("italic",  font=font_italic, size=sz_body-1,  color=c_body,        after=1),
        "bullet":   S("bullet",  font=font_normal, size=sz_body,    color=c_body,        after=1),
        "bullet_s": S("bullet_s",font=font_normal, size=sz_body,    color=c_sidebar_txt, after=1),
    }
    st["bullet"].leftIndent   = 12
    st["bullet_s"].leftIndent = 12

    # -- Build story
    from reportlab.platypus import NextPageTemplate
    story          = [NextPageTemplate("later")]   # page 2+ uses logo-only header
    all_sections   = data.get("sections", [])

    # FIX: Only render sections that exist in the template
    template_section_order = [s.strip() for s in sections_cfg.get("order", [])]
    template_sections_lower = [s.lower() for s in template_section_order]

    # Filter and reorder data sections to match template order exactly
    filtered_sections = []
    for tmpl_sec in template_section_order:
        for ds in all_sections:
            if ds.get("title","").lower() == tmpl_sec.lower():
                filtered_sections.append(ds)
                break
    all_sections = filtered_sections

    sidebar_titles = [s.lower() for s in sections_cfg.get("sidebar_sections", [])]
    sidebar_items  = []
    main_items     = []
    bullet_char    = styling.get("bullet_char", "â€¢")

    for sec in all_sections:
        title    = sec.get("title", "")
        sec_type = sec.get("type", "other")
        content  = sec.get("content", {})
        is_side  = title.lower() in sidebar_titles and two_col

        target   = sidebar_items if is_side else main_items
        h_style  = st["sh_side"]  if is_side else st["sh"]
        b_style  = st["body_s"]   if is_side else st["body"]
        bl_style = st["bullet_s"] if is_side else st["bullet"]
        bo_style = st["bold_s"]   if is_side else st["bold"]
        div_col  = c_sidebar_txt  if is_side else c_divider

        heading_text = title.upper() if styling.get("section_heading_uppercase") else title
        target.append(Paragraph(heading_text, h_style))

        if styling.get("section_divider", True):
            target.append(HRFlowable(width="100%", thickness=0.5,
                                     color=div_col, spaceAfter=4))

        if content.get("text"):
            target.append(Paragraph(content["text"], b_style))
            target.append(Spacer(1, 6))

        elif content.get("items"):
            for item in content["items"]:
                target.append(Paragraph(f"{bullet_char}  {item}", bl_style))
            target.append(Spacer(1, 6))

        elif content.get("entries"):
            # Get the ordered field list for this section from the template
            template_fields = sections_cfg.get("section_fields", {}).get(title, [])

            for entry in content["entries"]:
                block    = []
                metadata = entry.get("metadata", {})

                # -- Heading line (project name / job title / degree)
                heading  = entry.get("heading", "")
                if heading:
                    block.append(Paragraph(f'<b>{heading}</b>', bo_style))

                # -- Subheading (company / institution)
                subheading = entry.get("subheading", "")
                location   = entry.get("location", "")
                if subheading:
                    sub_line = subheading + (f"  |  {location}" if location else "")
                    block.append(Paragraph(sub_line, st["italic"]))

                # -- Render fields IN THE EXACT ORDER they appear in the template
                # This ensures Project Details shows: Technology, Duration, Description, Responsibilities
                # in exactly the same order as the template â€” for ANY template
                if template_fields:
                    for field in template_fields:
                        # Skip fields already rendered above
                        if field.lower() in ("project", "name", "title", "position",
                                             "degree", "company", "institution"):
                            continue

                        val = metadata.get(field, "") or metadata.get(field.lower(), "")

                        # "Responsibilities" / "bullets" type fields â†’ render as bullet list
                        if field.lower() in ("responsibilities", "duties",
                                             "achievements", "key responsibilities"):
                            if val:
                                block.append(Paragraph(f'<b>{field}:</b>', bo_style))
                                # val may be a string or list
                                items = val if isinstance(val, list) else [val]
                                for item in items:
                                    block.append(Paragraph(
                                        f"{bullet_char}  {item}", bl_style))
                            # Also render entry.bullets under responsibilities
                            for bp in entry.get("bullets", []):
                                block.append(Paragraph(f"{bullet_char}  {bp}", bl_style))

                        # Regular label: value fields
                        elif val:
                            block.append(Paragraph(f'<b>{field}:</b> {val}', b_style))

                else:
                    # No template fields defined â€” fall back to generic rendering
                    # Duration inline with heading if not already shown
                    duration = entry.get("duration", "")
                    if duration:
                        block.append(Paragraph(f'<b>Duration:</b> {duration}', b_style))

                    for key, val in metadata.items():
                        if val:
                            val_str = ", ".join(val) if isinstance(val, list) else str(val)
                            if key.lower() in ("responsibilities", "duties"):
                                block.append(Paragraph(f'<b>{key}:</b>', bo_style))
                                for item in (val if isinstance(val, list) else [val]):
                                    block.append(Paragraph(f"{bullet_char}  {item}", bl_style))
                            else:
                                block.append(Paragraph(f'<b>{key}:</b> {val_str}', b_style))

                    if entry.get("description"):
                        block.append(Paragraph(entry["description"], b_style))

                    for bp in entry.get("bullets", []):
                        block.append(Paragraph(f"{bullet_char}  {bp}", bl_style))

                block.append(Spacer(1, 8))
                target.append(KeepTogether(block))
        else:
            target.append(Spacer(1, 4))

    if two_col:
        story += sidebar_items
        story.append(FrameBreak())

    story += main_items
    doc.build(story)
    print(f"      PDF saved to: {output_path}")


# -------------------------------------------------------------
# MAIN
# -------------------------------------------------------------
def run_conversion(
    resume_path: str,
    template_path: str,
    output_path: str,
    api_key: Optional[str] = None,
    save_json: bool = False,
    debug_dir: Optional[str] = None,
    verbose: bool = True,
) -> dict:
    if not Path(resume_path).exists():
        raise FileNotFoundError(f"Resume not found: {resume_path}")
    if not Path(template_path).exists():
        raise FileNotFoundError(f"Template not found: {template_path}")

    resolved_api_key = (api_key or "").strip()
    if not resolved_api_key or resolved_api_key.lower() == "string":
        resolved_api_key = os.environ.get("OPENAI_API_KEY", "").strip()
    if not resolved_api_key:
        raise ValueError("OpenAI API key missing.")

    client = OpenAI(api_key=resolved_api_key)

    if verbose:
        print("=" * 58)
        print("   RESUME FORMAT CONVERTER  |  GPT-4o + ReportLab")
        print("=" * 58)

    if verbose:
        print("\n[1/5] Extracting resume content...")
    resume_text = extract_text(resume_path)
    if verbose:
        print(f"      {len(resume_text)} characters")

    if verbose:
        print("\n[2/5] Extracting template content + header/footer...")
    template_text   = extract_text(template_path)
    hf_data         = extract_header_footer(template_path)
    template_images = pdf_to_images(template_path)
    if verbose:
        print(f"      Logo: '{hf_data['logo_text']}'  Footer: '{hf_data['footer_text']}'")

    fmt  = analyze_template(client, template_images, template_text, hf_data)
    data = extract_resume_data(client, resume_text, fmt)

    if save_json:
        out_dir = Path(debug_dir or ".")
        out_dir.mkdir(parents=True, exist_ok=True)
        with open(out_dir / "debug_format.json", "w", encoding="utf-8") as f:
            json.dump(fmt, f, indent=2)
        with open(out_dir / "debug_content.json", "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
        if verbose:
            print("      Saved: debug_format.json + debug_content.json")

    build_pdf(data, fmt, output_path)

    if verbose:
        print("\n" + "=" * 58)
        print(f"   Done! Saved to: {output_path}")
        print("=" * 58 + "\n")

    return {
        "output_path": str(output_path),
        "format": fmt,
        "content": data,
    }


def save_upload(upload_file, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("wb") as out:
        shutil.copyfileobj(upload_file.file, out)


def create_app():
    from fastapi import FastAPI, File, Form, HTTPException, UploadFile
    from fastapi.middleware.cors import CORSMiddleware
    from fastapi.responses import FileResponse

    base_dir = Path(__file__).resolve().parent
    uploads_dir = base_dir / "uploads"
    templates_dir = uploads_dir / "templates"
    resumes_dir = uploads_dir / "resumes"
    results_dir = uploads_dir / "results"
    for d in (templates_dir, resumes_dir, results_dir):
        d.mkdir(parents=True, exist_ok=True)

    app = FastAPI(title="Resume Converter API v11", version="11.0")
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.state.current_template = None

    @app.get("/health")
    def health():
        return {"status": "ok"}

    @app.post("/api/template")
    async def upload_template(template: UploadFile = File(...)):
        if not template.filename or not template.filename.lower().endswith(".pdf"):
            raise HTTPException(status_code=400, detail="Template must be a PDF file.")

        template_id = uuid.uuid4().hex
        dst = templates_dir / f"{template_id}_{Path(template.filename).name}"
        save_upload(template, dst)
        await template.close()

        app.state.current_template = {
            "id": template_id,
            "filename": template.filename,
            "path": str(dst),
        }
        return {"message": "Template uploaded.", "template": app.state.current_template}

    @app.get("/api/template")
    def get_current_template():
        if not app.state.current_template:
            return {"template": None}
        return {"template": app.state.current_template}

    @app.post("/api/convert")
    async def convert_resume(
        resume: UploadFile = File(...),
        template: Optional[UploadFile] = File(default=None),
        api_key: Optional[str] = Form(default=None),
        save_json: bool = Form(default=False),
    ):
        if not resume.filename or not resume.filename.lower().endswith(".pdf"):
            raise HTTPException(status_code=400, detail="Resume must be a PDF file.")

        template_path = None
        if template is not None and template.filename:
            if not template.filename.lower().endswith(".pdf"):
                raise HTTPException(status_code=400, detail="Template must be a PDF file.")
            template_id = uuid.uuid4().hex
            template_dst = templates_dir / f"{template_id}_{Path(template.filename).name}"
            save_upload(template, template_dst)
            await template.close()
            app.state.current_template = {
                "id": template_id,
                "filename": template.filename,
                "path": str(template_dst),
            }
            template_path = str(template_dst)
        elif app.state.current_template:
            template_path = app.state.current_template["path"]

        if not template_path:
            raise HTTPException(
                status_code=400,
                detail="No template available. Upload template first or include template in this request.",
            )

        job_id = uuid.uuid4().hex
        resume_dst = resumes_dir / f"{job_id}_{Path(resume.filename).name}"
        output_dst = results_dir / f"{job_id}_converted.pdf"
        save_upload(resume, resume_dst)
        await resume.close()

        try:
            run_conversion(
                resume_path=str(resume_dst),
                template_path=template_path,
                output_path=str(output_dst),
                api_key=api_key,
                save_json=save_json,
                debug_dir=str(results_dir / f"{job_id}_debug"),
                verbose=False,
            )
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

        return {
            "message": "Conversion completed.",
            "job_id": job_id,
            "output_file": output_dst.name,
            "download_url": f"/api/download/{output_dst.name}",
        }

    @app.get("/api/download/{filename}")
    def download_file(filename: str):
        file_path = results_dir / Path(filename).name
        if not file_path.exists():
            raise HTTPException(status_code=404, detail="File not found.")
        return FileResponse(
            path=str(file_path),
            media_type="application/pdf",
            filename=file_path.name,
        )

    return app


try:
    app = create_app()
except Exception:
    app = None


def run_api_server(host: str = "127.0.0.1", port: int = 8000):
    if app is None:
        print("ERROR: FastAPI dependencies missing. Install: pip install fastapi uvicorn python-multipart")
        sys.exit(1)
    import uvicorn
    uvicorn.run(app, host=host, port=port)


def main():
    parser = argparse.ArgumentParser(
        description="Resume Format Converter v11 (CLI + FastAPI)"
    )
    parser.add_argument("--resume")
    parser.add_argument("--template")
    parser.add_argument("--output", default="result.pdf")
    parser.add_argument("--api-key", default=None)
    parser.add_argument("--save-json", action="store_true")
    parser.add_argument("--serve", action="store_true", help="Run FastAPI server mode")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", default=8000, type=int)
    args = parser.parse_args()

    if args.serve:
        run_api_server(host=args.host, port=args.port)
        return

    if not args.resume or not args.template:
        print("ERROR: --resume and --template are required in CLI mode.")
        print("TIP: Use --serve to run API mode.")
        sys.exit(1)

    try:
        run_conversion(
            resume_path=args.resume,
            template_path=args.template,
            output_path=args.output,
            api_key=args.api_key,
            save_json=args.save_json,
            debug_dir=".",
            verbose=True,
        )
    except Exception as exc:
        print(f"ERROR: {exc}")
        sys.exit(1)


if __name__ == "__main__":
    main()

