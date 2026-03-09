"""
Estuate Resume Converter — Layout pixel-matched to official template.
Usage (CLI):  python estuate_converter.py --resume resume.pdf --output result.pdf
Usage (web):  from estuate_converter import extract_text, extract_resume_data, build_pdf
"""

import argparse, json, os, sys
from pathlib import Path

import pdfplumber
from openai import OpenAI

from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.lib.units import mm
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.enums import TA_LEFT, TA_CENTER
from reportlab.platypus import (
    BaseDocTemplate, Frame, PageTemplate, NextPageTemplate,
    Paragraph, Spacer, HRFlowable, KeepTogether
)


# ════════════════════════════════════════════════════════════
#  EXACT COLORS FROM TEMPLATE IMAGE
# ════════════════════════════════════════════════════════════
CLR_ESTUATE_RED   = "#9B1C31"   # ESTUATE logo red (dark crimson)
CLR_NAME          = "#8B1A2B"   # candidate name (dark red/maroon, bold)
CLR_ROLE          = "#808080"   # role (grey)
CLR_SECTION_HDG   = "#9B1C31"   # section headings red + underline
CLR_FIELD_LABEL   = "#1A1A1A"   # bold field labels (Project:, Technology: etc)
CLR_BODY          = "#1A1A1A"   # body text
CLR_DIVIDER       = "#C8C8C8"   # thin grey line under name/role
CLR_FOOTER_BAR    = "#D0D0D0"   # light grey footer bar
CLR_FOOTER_TEXT   = "#808080"   # footer text grey

# Fonts
FN = "Helvetica"
FB = "Helvetica-Bold"
FI = "Helvetica-Oblique"

# Sizes  (pt)
SZ_LOGO    = 22
SZ_NAME    = 16
SZ_ROLE    = 11
SZ_SECTION = 11
SZ_BODY    = 9
SZ_FOOTER  = 7

FOOTER_TEXT = "Copyright@2022 Estuate Software Pvt. Ltd."
LOGO_TEXT   = "ESTUATE"


# ════════════════════════════════════════════════════════════
#  HELPERS
# ════════════════════════════════════════════════════════════
def _c(hex_str):
    h = str(hex_str).lstrip("#")
    if len(h) == 3: h = "".join(x*2 for x in h)
    return colors.Color(int(h[0:2],16)/255, int(h[2:4],16)/255, int(h[4:6],16)/255)

def _x(t):
    """Escape XML special chars."""
    return str(t).replace("&","&amp;").replace("<","&lt;").replace(">","&gt;")


# ════════════════════════════════════════════════════════════
#  STEP 1 — Extract resume text
# ════════════════════════════════════════════════════════════
def extract_text(path):
    out = []
    with pdfplumber.open(path) as pdf:
        for i, page in enumerate(pdf.pages, 1):
            t = page.extract_text()
            if t: out.append(f"--- Page {i} ---\n{t}")
    return "\n\n".join(out)


# ════════════════════════════════════════════════════════════
#  STEP 2 — GPT-4o extracts structured data from resume
# ════════════════════════════════════════════════════════════
def extract_resume_data(client, resume_text):
    print("\n[2/3] Extracting resume content...")

    prompt = f"""You are a resume parser for Estuate Software resumes.

RESUME TEXT:
{resume_text}

Extract ALL content into exactly these 4 sections. Do NOT skip anything.

Rules:
- name: full candidate name
- role: job title — look at top of resume first, then first project/experience. NEVER leave empty.
- profile_summary: the objective or summary paragraph, exactly as written
- technical_skills: every skill grouped by category if categories exist
  e.g. ["Programming Languages: Python, Java", "Frameworks: FastAPI, LangChain"]
  If no categories, just list individually: ["Python", "Java", "MySQL"]
- project_details: EVERY project. All 5 fields must be filled for each.
  Responsibilities must be a list of individual bullet strings.
- certifications: every certification. Empty list [] if none found.

Return ONLY this JSON (no markdown, no extra text):
{{
  "personal": {{
    "name": "",
    "role": ""
  }},
  "profile_summary": "",
  "technical_skills": [],
  "project_details": [
    {{
      "Project": "",
      "Technology": "",
      "Duration": "",
      "Description": "",
      "Responsibilities": []
    }}
  ],
  "certifications": [
    {{
      "Certification Name": "",
      "Issuer": "",
      "Year": ""
    }}
  ]
}}"""

    resp = client.chat.completions.create(
        model="gpt-4o",
        response_format={"type": "json_object"},
        messages=[{"role": "user", "content": prompt}],
        max_tokens=4000
    )
    data = json.loads(resp.choices[0].message.content)
    print(f"      Name     : {data.get('personal',{}).get('name','?')}")
    print(f"      Role     : {data.get('personal',{}).get('role','?')}")
    print(f"      Skills   : {len(data.get('technical_skills',[]))}")
    print(f"      Projects : {len(data.get('project_details',[]))}")
    print(f"      Certs    : {len(data.get('certifications',[]))}")
    return data


# ════════════════════════════════════════════════════════════
#  STEP 3 — Build PDF exactly matching the Estuate template
# ════════════════════════════════════════════════════════════
def build_pdf(data, output_path):
    print(f"\n[3/3] Building PDF → {output_path}")

    page_w, page_h = A4
    ml = 18 * mm    # left margin
    mr = 18 * mm    # right margin
    LG = 3          # line gap pts

    personal = data.get("personal", {})
    name     = personal.get("name", "")
    role     = personal.get("role", "")

    # ── Header dimensions (canvas-drawn, not in a frame)
    # Logo row + name row + role row + divider + padding
    HDR_TOP     = 10 * mm
    HDR_H = (HDR_TOP
             + SZ_LOGO + LG       # ESTUATE logo
             + SZ_NAME + LG       # name
             + SZ_ROLE + LG       # role
             + 2                  # divider thickness
             + 8)                 # bottom gap before body

    # Page 2+ header = logo only
    HDR_H_P2 = HDR_TOP + SZ_LOGO + LG + 8

    # Footer bar height
    FTR_H = 10 * mm

    body_h    = page_h - HDR_H    - FTR_H
    body_h_p2 = page_h - HDR_H_P2 - FTR_H

    # ── Canvas callback — draws header + footer on every page
    def draw_page(canvas, doc):
        canvas.saveState()
        is_p1 = (doc.page == 1)

        # White page background
        canvas.setFillColor(colors.white)
        canvas.rect(0, 0, page_w, page_h, fill=1, stroke=0)

        # ── Footer grey bar + copyright text
        canvas.setFillColor(_c(CLR_FOOTER_BAR))
        canvas.rect(0, 0, page_w, FTR_H * 0.45, fill=1, stroke=0)
        canvas.setFont(FN, SZ_FOOTER)
        canvas.setFillColor(_c(CLR_FOOTER_TEXT))
        canvas.drawCentredString(page_w / 2, FTR_H * 0.18, FOOTER_TEXT)

        # ── ESTUATE logo — top right, every page
        y = page_h - HDR_TOP - SZ_LOGO + 2
        canvas.setFont(FB, SZ_LOGO)
        canvas.setFillColor(_c(CLR_ESTUATE_RED))
        canvas.drawRightString(page_w - mr, y, LOGO_TEXT)
        y -= (SZ_LOGO + LG + 4)

        if is_p1:
            # ── Candidate NAME — centered, bold, dark red
            canvas.setFont(FB, SZ_NAME)
            canvas.setFillColor(_c(CLR_NAME))
            canvas.drawCentredString(page_w / 2, y, name.upper())
            y -= (SZ_NAME + LG)

            # ── ROLE — centered, grey, normal weight
            canvas.setFont(FN, SZ_ROLE)
            canvas.setFillColor(_c(CLR_ROLE))
            canvas.drawCentredString(page_w / 2, y, role.upper())
            y -= (SZ_ROLE + LG + 4)

            # ── Thin grey divider line
            canvas.setStrokeColor(_c(CLR_DIVIDER))
            canvas.setLineWidth(0.6)
            canvas.line(ml, y, page_w - mr, y)

        canvas.restoreState()

    # ── Frames (body content area)
    def make_frame(bh):
        return Frame(
            ml, FTR_H + 2,
            page_w - ml - mr, bh,
            leftPadding=0, rightPadding=0,
            topPadding=6, bottomPadding=6,
            id="main"
        )

    doc = BaseDocTemplate(
        output_path, pagesize=A4,
        leftMargin=0, rightMargin=0, topMargin=0, bottomMargin=0
    )
    doc.addPageTemplates([
        PageTemplate(id="first", frames=[make_frame(body_h)],    onPage=draw_page),
        PageTemplate(id="later", frames=[make_frame(body_h_p2)], onPage=draw_page),
    ])

    # ── Paragraph styles
    def PS(name, font=FN, size=SZ_BODY, color=CLR_BODY,
           before=0, after=2, indent=0, align=TA_LEFT, underline=False):
        s = ParagraphStyle(
            name, fontName=font, fontSize=size,
            textColor=_c(color),
            spaceBefore=before, spaceAfter=after,
            leading=size + 3.5, leftIndent=indent,
            alignment=align
        )
        return s

    # Section heading style — red, bold, underlined
    st_section = PS("sec", font=FB, size=SZ_SECTION, color=CLR_SECTION_HDG,
                    before=10, after=4)

    # Body text
    st_body    = PS("body")

    # Bold field label style (Project:, Technology: etc)
    st_label   = PS("label", font=FB, color=CLR_FIELD_LABEL, after=1)

    # Italic sub-line (cert issuer/year)
    st_it      = PS("it", font=FI, size=SZ_BODY-0.5, color=CLR_BODY)

    # Bullet items
    st_bullet  = PS("bl", indent=10, after=1)

    # ── Section heading helper — red underlined text + light divider
    def section_heading(title):
        # Underline via <u> tag in ReportLab
        return [
            Paragraph(
                f'<u><font name="{FB}" color="{CLR_SECTION_HDG}">{_x(title)}</font></u>',
                st_section
            )
        ]

    # ── Field row helper  →  "Technology:  Python, FastAPI"
    def field_row(label, value, style=st_body):
        if not value:
            return None
        return Paragraph(
            f'<font name="{FB}" color="{CLR_FIELD_LABEL}">{_x(label)}:</font>'
            f'<font name="{FN}" color="{CLR_BODY}">  {_x(str(value))}</font>',
            style
        )

    # ── Build the story
    story = [NextPageTemplate("later")]

    # ────────────────────────────────────────────
    # 1. PROFILE SUMMARY
    # ────────────────────────────────────────────
    story += section_heading("Profile Summary")
    summary = data.get("profile_summary", "").strip()
    if summary:
        story.append(Paragraph(_x(summary), st_body))
    story.append(Spacer(1, 10))

    # ────────────────────────────────────────────
    # 2. TECHNICAL SKILLS
    # ────────────────────────────────────────────
    story += section_heading("Technical Skills")
    for skill in data.get("technical_skills", []):
        story.append(Paragraph(
            f'<font name="{FN}" color="{CLR_BODY}">{_x(skill)}</font>',
            st_bullet
        ))
    story.append(Spacer(1, 10))

    # ────────────────────────────────────────────
    # 3. PROJECT DETAILS
    # ────────────────────────────────────────────
    story += section_heading("Project Details")

    projects = data.get("project_details", [])
    for idx, proj in enumerate(projects):
        block = []

        # Project: name
        pname = proj.get("Project", "").strip()
        if pname:
            block.append(Paragraph(
                f'<font name="{FB}" color="{CLR_FIELD_LABEL}">Project:</font>'
                f'<font name="{FB}" color="{CLR_FIELD_LABEL}">  {_x(pname)}</font>',
                st_label
            ))

        # Technology:
        row = field_row("Technology", proj.get("Technology","").strip())
        if row: block.append(row)

        # Duration:
        row = field_row("Duration", proj.get("Duration","").strip())
        if row: block.append(row)

        # Description:
        row = field_row("Description", proj.get("Description","").strip())
        if row: block.append(row)

        # Responsibilities:
        resps = proj.get("Responsibilities", [])
        if isinstance(resps, str):
            resps = [r.strip() for r in resps.split("\n") if r.strip()]
        resps = [r for r in resps if r]

        if resps:
            block.append(Spacer(1, 2))
            block.append(Paragraph(
                f'<font name="{FB}" color="{CLR_FIELD_LABEL}">Responsibilities:</font>',
                st_label
            ))
            for r in resps:
                block.append(Paragraph(
                    f'<font name="{FN}" color="{CLR_BODY}">• {_x(r)}</font>',
                    st_bullet
                ))

        # Light separator between projects (not after last)
        if idx < len(projects) - 1:
            block.append(Spacer(1, 6))
            block.append(HRFlowable(
                width="100%", thickness=0.3,
                color=_c(CLR_DIVIDER), spaceAfter=4
            ))
        else:
            block.append(Spacer(1, 10))

        story.append(KeepTogether(block))

    # ────────────────────────────────────────────
    # 4. CERTIFICATIONS
    # ────────────────────────────────────────────
    story += section_heading("Certifications")
    certs = data.get("certifications", [])
    if certs:
        for cert in certs:
            block = []
            cname = cert.get("Certification Name", "").strip()
            if cname:
                block.append(Paragraph(
                    f'<font name="{FB}" color="{CLR_FIELD_LABEL}">• {_x(cname)}</font>',
                    st_bullet
                ))
            issuer = cert.get("Issuer","").strip()
            year   = cert.get("Year","").strip()
            detail = "  |  ".join(p for p in [issuer, year] if p)
            if detail:
                block.append(Paragraph(
                    f'<font name="{FI}" color="{CLR_ROLE}">   {_x(detail)}</font>',
                    st_it
                ))
            block.append(Spacer(1, 4))
            story.append(KeepTogether(block))
    else:
        story.append(Paragraph(
            f'<font color="{CLR_BODY}">—</font>', st_body
        ))

    doc.build(story)
    print(f"      Saved → {output_path}")


# ════════════════════════════════════════════════════════════
#  CLI ENTRY POINT
# ════════════════════════════════════════════════════════════
def main():
    p = argparse.ArgumentParser(description="Estuate Resume Converter")
    p.add_argument("--resume",    required=True)
    p.add_argument("--output",    default="estuate_result.pdf")
    p.add_argument("--api-key",   default=None)
    p.add_argument("--save-json", action="store_true")
    args = p.parse_args()

    if not Path(args.resume).exists():
        print(f"ERROR: Resume not found: {args.resume}"); sys.exit(1)

    api_key = args.api_key or os.environ.get("OPENAI_API_KEY")
    if not api_key:
        print("ERROR: Set OPENAI_API_KEY or use --api-key"); sys.exit(1)

    client = OpenAI(api_key=api_key)

    print("=" * 52)
    print("  ESTUATE RESUME CONVERTER")
    print("=" * 52)
    print(f"  Resume : {args.resume}")
    print(f"  Output : {args.output}")
    print("=" * 52)

    print("\n[1/3] Reading resume...")
    resume_text = extract_text(args.resume)
    print(f"      {len(resume_text)} chars")

    data = extract_resume_data(client, resume_text)

    if args.save_json:
        json.dump(data, open("debug_estuate.json","w"), indent=2)
        print("      Saved → debug_estuate.json")

    build_pdf(data, args.output)

    print("\n" + "=" * 52)
    print(f"  Done! → {args.output}")
    print("=" * 52 + "\n")


if __name__ == "__main__":
    main()
