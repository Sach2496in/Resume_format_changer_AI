"""
Resume Format Converter — Code Generation Approach
GPT-4o analyzes the template visually, then writes the exact ReportLab
code needed. Truly generic — works with any template.

Usage:
  python resume_converter.py --resume resume.pdf --template template.pdf --output result.pdf
"""

import argparse, base64, json, os, sys, textwrap, traceback
from pathlib import Path

import pdfplumber
import fitz
from openai import OpenAI


# ─────────────────────────────────────────────────────────────
# STEP 1 – Extract text from PDF
# ─────────────────────────────────────────────────────────────
def extract_text(path: str) -> str:
    out = []
    with pdfplumber.open(path) as pdf:
        for i, page in enumerate(pdf.pages, 1):
            t = page.extract_text()
            if t:
                out.append(f"--- Page {i} ---\n{t}")
    return "\n\n".join(out)


# ─────────────────────────────────────────────────────────────
# STEP 2 – Extract footer text by coordinates (always reliable)
# ─────────────────────────────────────────────────────────────
def extract_footer(path: str) -> str:
    with pdfplumber.open(path) as pdf:
        page = pdf.pages[0]
        ph   = page.height
        words = [w["text"] for w in page.extract_words()
                 if w.get("top", 0) > ph * 0.88]
        return " ".join(words).strip()


# ─────────────────────────────────────────────────────────────
# STEP 3 – PDF → base64 images
# ─────────────────────────────────────────────────────────────
def pdf_to_images(path: str) -> list:
    out, doc = [], fitz.open(path)
    for page in doc:
        pix = page.get_pixmap(matrix=fitz.Matrix(200/72, 200/72))
        out.append(base64.b64encode(pix.tobytes("png")).decode())
    doc.close()
    return out


# ─────────────────────────────────────────────────────────────
# STEP 4 – GPT-4o: analyze template + extract resume content
#          Returns structured JSON (not code)
# ─────────────────────────────────────────────────────────────
def analyze_and_extract(client: OpenAI,
                        tmpl_images: list,
                        tmpl_text:   str,
                        resume_text: str,
                        footer_text: str) -> dict:

    print("\n[3/5] Analyzing template and extracting content...")

    msgs = []

    # Send template images
    msgs.append({"type": "text", "text": "TEMPLATE IMAGES:"})
    for i, img in enumerate(tmpl_images):
        msgs.append({"type": "text", "text": f"Template page {i+1}:"})
        msgs.append({"type": "image_url",
                     "image_url": {"url": f"data:image/png;base64,{img}"}})

    msgs.append({"type": "text", "text": f"""
TEMPLATE TEXT (extracted from PDF):
{tmpl_text}

FOOTER TEXT (extracted by coordinate scanning — use this EXACTLY):
"{footer_text}"

RESUME TEXT:
{resume_text}

─────────────────────────────────────────────────────────────
YOUR TASK
─────────────────────────────────────────────────────────────
Study the template image carefully. Then do TWO things:

1. DESCRIBE the template layout completely
2. EXTRACT resume content mapped to template sections

Return ONLY this JSON (no markdown, no explanation):

{{
  "template": {{
    "page_width_mm":  210,
    "page_height_mm": 297,
    "background_color": "#ffffff",
    "font_family": "Helvetica",

    "has_sidebar": true,
    "sidebar_side": "left",
    "sidebar_width_mm": 65,
    "sidebar_bg_color": "#7b2d8b",

    "header": {{
      "exists": true,
      "covers": "full_page or main_only",
      "bg_color": "#hex or null",
      "height_mm": 30,
      "rows": [
        {{
          "element": "logo or name or role or contact or divider",
          "area": "sidebar or main or full",
          "text": "static text (for logo only, else null)",
          "color": "#hex",
          "size": 28,
          "bold": true,
          "align": "left or center or right"
        }}
      ]
    }},

    "sidebar_sections": [
      {{
        "name": "exact heading as shown",
        "heading_color": "#hex",
        "heading_size": 11,
        "heading_bold": true,
        "heading_upper": true,
        "heading_divider": true,
        "divider_color": "#hex",
        "text_color": "#ffffff",
        "text_size": 9,
        "content_type": "text or list or entries or contact",
        "fields": ["Field1","Field2"]
      }}
    ],

    "main_sections": [
      {{
        "name": "exact heading as shown",
        "heading_color": "#hex",
        "heading_size": 12,
        "heading_bold": true,
        "heading_upper": true,
        "heading_divider": true,
        "divider_color": "#hex",
        "text_color": "#333333",
        "text_size": 10,
        "content_type": "text or list or entries",
        "fields": ["Field1","Field2"]
      }}
    ],

    "footer": {{
      "exists": true,
      "text": "{footer_text}",
      "text_color": "#hex",
      "bg_color": "#hex or null",
      "bar_color": "#hex or null",
      "height_mm": 8
    }}
  }},

  "content": {{
    "personal": {{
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
        "name": "exact section name matching template",
        "text": "paragraph — for summary/about/objective sections",
        "items": ["item1","item2"],
        "entries": [
          {{
            "heading":    "job title / project name / degree",
            "subheading": "company / institution",
            "duration":   "date range",
            "location":   "city",
            "description":"",
            "bullets":    ["point 1","point 2"],
            "fields":     {{"FieldName": "value"}}
          }}
        ]
      }}
    ]
  }}
}}

RULES FOR template section:
- font_family: Helvetica, Times-Roman, or Courier only
- All colors: exact 6-digit hex sampled from the image
- sidebar_sections: ONLY sections physically in the sidebar column
- main_sections: ONLY sections in the main/right column
- fields: every colon-labeled sub-field in that section (e.g. Technology, Duration, Description)
- content_type "contact" for contact info sections
- content_type "list" for skills / simple bullet lists
- content_type "entries" for experience / projects / education (structured)
- content_type "text" for summary / about / objective
- header rows: list every visual row in the header top-to-bottom
- If no sidebar: has_sidebar=false, sidebar_sections=[], put everything in main_sections
- footer.text: copy the footer_text provided above EXACTLY including copyright symbols

RULES FOR content section:
- Extract content ONLY for sections that exist in the template
- Do NOT add sections not in the template
- role: look at top of resume first, then experience/projects — never leave empty
- For contact section: put values in items list (e.g. ["email@x.com","555-1234","City"])
- For SKILLS: use items list
- For EXPERIENCE/PROJECT/EDUCATION: use entries with fields matching template field names
- fields in entries: use EXACT field names from the template section fields list
- Extract ALL content exactly as written in the resume
""" })

    resp = client.chat.completions.create(
        model="gpt-4o",
        response_format={"type": "json_object"},
        messages=[{"role": "user", "content": msgs}],
        max_tokens=4000
    )
    result = json.loads(resp.choices[0].message.content)

    # Always override footer text with coordinate-extracted value
    if footer_text:
        result.setdefault("template", {}).setdefault("footer", {})
        result["template"]["footer"]["text"] = footer_text

    # Log summary
    t = result.get("template", {})
    print(f"      Sidebar  : {t.get('has_sidebar')} — {[s['name'] for s in t.get('sidebar_sections',[])]}")
    print(f"      Main     : {[s['name'] for s in t.get('main_sections',[])]}")
    print(f"      Footer   : '{t.get('footer',{}).get('text','')}'")
    c = result.get("content", {})
    print(f"      Name     : {c.get('personal',{}).get('name','?')}")
    print(f"      Role     : {c.get('personal',{}).get('role','?')}")
    print(f"      Sections : {[s.get('name') for s in c.get('sections',[])]}")
    return result


# ─────────────────────────────────────────────────────────────
# STEP 5 – Build PDF from the spec
# ─────────────────────────────────────────────────────────────
def build_pdf(result: dict, output_path: str):
    print(f"\n[4/5] Building PDF → {output_path}")

    from reportlab.lib.pagesizes import A4
    from reportlab.lib import colors as rl_colors
    from reportlab.lib.units import mm
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.lib.enums import TA_LEFT, TA_CENTER, TA_RIGHT
    from reportlab.platypus import (
        BaseDocTemplate, Frame, PageTemplate, NextPageTemplate,
        Paragraph, Spacer, HRFlowable, KeepTogether, FrameBreak
    )

    def hc(h, fb="#000000"):
        try:
            h = str(h).strip().lstrip("#")
            if len(h) == 3: h = "".join(c*2 for c in h)
            return rl_colors.Color(int(h[0:2],16)/255, int(h[2:4],16)/255, int(h[4:6],16)/255)
        except: return hc(fb)

    def oc(v):
        if not v or str(v).lower() in ("none","null",""): return None
        return hc(v)

    def fsz(v, d=10): 
        try: return max(6, min(48, int(str(v).replace("px","").replace("pt","").strip())))
        except: return d

    FONT_MAP = {
        "helvetica":   ("Helvetica","Helvetica-Bold","Helvetica-Oblique"),
        "arial":       ("Helvetica","Helvetica-Bold","Helvetica-Oblique"),
        "times":       ("Times-Roman","Times-Bold","Times-Italic"),
        "times-roman": ("Times-Roman","Times-Bold","Times-Italic"),
        "courier":     ("Courier","Courier-Bold","Courier-Oblique"),
    }
    tmpl     = result.get("template", {})
    content  = result.get("content",  {})
    personal = content.get("personal", {})

    ff     = str(tmpl.get("font_family","Helvetica")).lower().strip()
    fn, fb, fi = FONT_MAP.get(ff, ("Helvetica","Helvetica-Bold","Helvetica-Oblique"))

    page_w, page_h = A4
    c_page_bg = hc(tmpl.get("background_color","#ffffff"))

    # Sidebar
    has_sb   = tmpl.get("has_sidebar", False)
    sb_side  = tmpl.get("sidebar_side","left")
    sb_w_mm  = tmpl.get("sidebar_width_mm", 65)
    sb_w     = sb_w_mm * mm
    c_sb_bg  = oc(tmpl.get("sidebar_bg_color"))
    main_w   = page_w - (sb_w if has_sb else 0)

    # Footer
    ftr      = tmpl.get("footer", {})
    ftr_text = str(ftr.get("text","")).strip()
    ftr_h    = ftr.get("height_mm", 8) * mm
    c_ftr_txt= hc(ftr.get("text_color","#888888"))
    c_ftr_bg = oc(ftr.get("bg_color"))
    c_ftr_bar= oc(ftr.get("bar_color"))

    # Header
    hdr       = tmpl.get("header", {})
    hdr_exists= hdr.get("exists", True)
    hdr_rows  = hdr.get("rows", [])
    c_hdr_bg  = oc(hdr.get("bg_color"))

    # Calculate header height from rows
    LG = 5
    hdr_h = 10 * mm
    for row in hdr_rows:
        hdr_h += fsz(row.get("size",12)) + LG
    hdr_h += 8
    if not hdr_rows: hdr_h = 0

    # Page 2+ header = logo row only (if present)
    logo_rows = [r for r in hdr_rows if r.get("element") == "logo"]
    hdr_h_p2  = (10*mm + sum(fsz(r.get("size",12))+LG for r in logo_rows) + 8) if logo_rows else 0

    body_h    = page_h - hdr_h    - ftr_h
    body_h_p2 = page_h - hdr_h_p2 - ftr_h

    # ── onPage
    def draw_page(canvas, doc):
        canvas.saveState()
        is_p1 = (doc.page == 1)

        # Page background
        canvas.setFillColor(c_page_bg)
        canvas.rect(0, 0, page_w, page_h, fill=1, stroke=0)

        # Sidebar background — full page height
        if has_sb and c_sb_bg:
            canvas.setFillColor(c_sb_bg)
            sx = 0 if sb_side == "left" else main_w
            canvas.rect(sx, 0, sb_w, page_h, fill=1, stroke=0)

        # Footer
        if c_ftr_bg:
            canvas.setFillColor(c_ftr_bg)
            canvas.rect(0, 0, page_w, ftr_h, fill=1, stroke=0)
        if c_ftr_bar:
            canvas.setFillColor(c_ftr_bar)
            canvas.rect(0, 0, page_w, 4, fill=1, stroke=0)
        if ftr_text:
            canvas.setFont(fn, 7)
            canvas.setFillColor(c_ftr_txt)
            canvas.drawCentredString(page_w/2, ftr_h/2 + 2, ftr_text)

        # Header background
        cur_hdr_h = hdr_h if is_p1 else hdr_h_p2
        if cur_hdr_h > 0 and c_hdr_bg:
            canvas.setFillColor(c_hdr_bg)
            canvas.rect(0, page_h - cur_hdr_h, page_w, cur_hdr_h, fill=1, stroke=0)

        # Header rows
        rows_to_draw = hdr_rows if is_p1 else logo_rows
        y = page_h - 10*mm

        for row in rows_to_draw:
            elem  = row.get("element","")
            area  = row.get("area","main")
            color = hc(row.get("color","#000000"))
            size  = fsz(row.get("size",12))
            bold  = row.get("bold", False)
            align = row.get("align","left")
            static= row.get("text","")

            # Determine x bounds based on area
            if area == "full":
                xl, xr = 10*mm, page_w - 10*mm
            elif area == "sidebar":
                xl = 8*mm
                xr = sb_w - 8*mm
            else:  # main
                if has_sb and sb_side == "left":
                    xl, xr = sb_w + 8*mm, page_w - 8*mm
                elif has_sb and sb_side == "right":
                    xl, xr = 8*mm, main_w - 8*mm
                else:
                    xl, xr = 10*mm, page_w - 10*mm
            xmid = (xl + xr) / 2

            canvas.setFillColor(color)
            canvas.setFont(fb if bold else fn, size)

            # Get text value
            if elem == "logo":
                txt = static or ""
            elif elem == "name":
                txt = personal.get("name","")
            elif elem == "role":
                txt = personal.get("role","")
            elif elem == "contact":
                parts = [personal.get(k,"") for k in
                         ("email","phone","location","linkedin","github","website")
                         if personal.get(k,"")]
                txt = "  |  ".join(parts)
            elif elem == "divider":
                canvas.setStrokeColor(color)
                canvas.setLineWidth(0.8)
                canvas.line(xl, y+3, xr, y+3)
                y -= 8
                continue
            else:
                txt = static or ""

            if not txt:
                continue

            if align == "center":
                canvas.drawCentredString(xmid, y, txt)
            elif align == "right":
                canvas.drawRightString(xr, y, txt)
            else:
                canvas.drawString(xl, y, txt)

            y -= (size + LG)

        canvas.restoreState()

    # ── Frames
    def make_frames(bh):
        PAD = 10
        if has_sb:
            if sb_side == "left":
                fs = Frame(0,   ftr_h, sb_w,   bh, leftPadding=8,  rightPadding=8,  topPadding=PAD, bottomPadding=PAD, id="sidebar")
                fm = Frame(sb_w,ftr_h, main_w, bh, leftPadding=10, rightPadding=10, topPadding=PAD, bottomPadding=PAD, id="main")
            else:
                fm = Frame(0,       ftr_h, main_w, bh, leftPadding=10, rightPadding=10, topPadding=PAD, bottomPadding=PAD, id="main")
                fs = Frame(main_w,  ftr_h, sb_w,   bh, leftPadding=8,  rightPadding=8,  topPadding=PAD, bottomPadding=PAD, id="sidebar")
            return [fs, fm]
        else:
            return [Frame(10*mm, ftr_h, page_w-20*mm, bh,
                          leftPadding=0, rightPadding=0, topPadding=PAD, bottomPadding=PAD, id="main")]

    doc = BaseDocTemplate(output_path, pagesize=A4,
                          leftMargin=0, rightMargin=0, topMargin=0, bottomMargin=0)
    doc.addPageTemplates([
        PageTemplate(id="first", frames=make_frames(body_h),   onPage=draw_page),
        PageTemplate(id="later", frames=make_frames(body_h_p2),onPage=draw_page),
    ])

    # ── Section renderer
    def render_section(sec_spec: dict, sec_data, target: list):
        sname  = sec_spec.get("name","")
        upper  = sec_spec.get("heading_upper", False)
        c_sh   = hc(sec_spec.get("heading_color","#000000"))
        c_txt  = hc(sec_spec.get("text_color","#333333"))
        c_div  = hc(sec_spec.get("divider_color","#cccccc"))
        sh_sz  = fsz(sec_spec.get("heading_size",11))
        bd_sz  = fsz(sec_spec.get("text_size",9))
        hbold  = sec_spec.get("heading_bold", True)
        ct     = sec_spec.get("content_type","text")
        flds   = sec_spec.get("fields",[])
        bullet = "•"

        def PS(name, font=fn, size=bd_sz, color=None, align=TA_LEFT, before=0, after=2):
            return ParagraphStyle(name, fontName=font, fontSize=size,
                textColor=color or c_txt, alignment=align,
                spaceBefore=before, spaceAfter=after, leading=size+4)

        st_h  = PS(f"h_{sname}",  font=fb if hbold else fn, size=sh_sz, color=c_sh, before=8, after=3)
        st_b  = PS(f"b_{sname}",  color=c_txt, after=2)
        st_bo = PS(f"bo_{sname}", font=fb, color=c_txt, after=1)
        st_it = PS(f"it_{sname}", font=fi, size=bd_sz-1, color=c_txt, after=1)
        st_bl = PS(f"bl_{sname}", color=c_txt, after=1)
        st_bl.leftIndent = 10

        # Heading
        target.append(Paragraph(sname.upper() if upper else sname, st_h))
        if sec_spec.get("heading_divider", True):
            target.append(HRFlowable(width="100%", thickness=0.5, color=c_div, spaceAfter=3))

        if sec_data is None:
            target.append(Spacer(1, 4))
            return

        text    = sec_data.get("text","")
        items   = sec_data.get("items",[])
        entries = sec_data.get("entries",[])

        # TEXT
        if ct == "text" or (text and not items and not entries):
            if text: target.append(Paragraph(text, st_b))
            target.append(Spacer(1, 6))

        # LIST / CONTACT / SKILLS
        elif ct in ("list","contact") or (items and not entries):
            for item in items:
                target.append(Paragraph(f"{bullet}  {item}", st_bl))
            target.append(Spacer(1, 6))

        # ENTRIES
        elif ct == "entries" or entries:
            for entry in entries:
                block    = []
                heading  = entry.get("heading","")
                sub      = entry.get("subheading","")
                duration = entry.get("duration","")
                location = entry.get("location","")
                desc     = entry.get("description","")
                bullets  = entry.get("bullets",[])
                ef       = entry.get("fields",{})

                if heading:
                    block.append(Paragraph(f'<b>{heading}</b>', st_bo))
                if sub:
                    sl = sub + (f" | {location}" if location else "")
                    block.append(Paragraph(sl, st_it))
                if duration:
                    block.append(Paragraph(f'<i>{duration}</i>', st_it))

                rendered_bullets = False
                if flds:
                    for field in flds:
                        fl = field.lower()
                        # skip fields already shown above
                        if fl in ("job title","title","name","degree","school",
                                  "company","institution","duration","dates","period"):
                            continue
                        val = ef.get(field) or ef.get(fl) or ef.get(field.capitalize()) or ""
                        if fl in ("description","summary","about") and not val:
                            val = desc
                        if fl in ("responsibilities","duties","achievements",
                                  "key responsibilities") or "responsib" in fl:
                            items_r = val if isinstance(val,list) else ([val] if val else [])
                            for bp in items_r + bullets:
                                block.append(Paragraph(f"{bullet}  {bp}", st_bl))
                            rendered_bullets = True
                        elif val:
                            vs = ", ".join(str(v) for v in val) if isinstance(val,list) else str(val)
                            block.append(Paragraph(f'<b>{field}:</b> {vs}', st_b))
                else:
                    if desc: block.append(Paragraph(desc, st_b))
                    for k, v in ef.items():
                        if v:
                            vs = ", ".join(str(x) for x in v) if isinstance(v,list) else str(v)
                            if k.lower() in ("responsibilities","duties"):
                                for item in (v if isinstance(v,list) else [v]):
                                    block.append(Paragraph(f"{bullet}  {item}", st_bl))
                                rendered_bullets = True
                            else:
                                block.append(Paragraph(f'<b>{k}:</b> {vs}', st_b))
                    if not rendered_bullets:
                        for bp in bullets:
                            block.append(Paragraph(f"{bullet}  {bp}", st_bl))

                block.append(Spacer(1, 6))
                target.append(KeepTogether(block))
        else:
            target.append(Spacer(1, 4))

    # ── Build story
    story = [NextPageTemplate("later")]

    # Map extracted content by section name (case-insensitive)
    data_map = {s.get("name","").lower().strip(): s
                for s in content.get("sections",[])}

    sb_items, mn_items = [], []

    for ssec in tmpl.get("sidebar_sections",[]):
        sd = data_map.get(ssec["name"].lower().strip())
        render_section(ssec, sd, sb_items)

    for msec in tmpl.get("main_sections",[]):
        sd = data_map.get(msec["name"].lower().strip())
        render_section(msec, sd, mn_items)

    if has_sb:
        story += sb_items
        story.append(FrameBreak())
    story += mn_items

    doc.build(story)
    print(f"      Saved → {output_path}")


# ─────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────
def main():
    p = argparse.ArgumentParser(description="Resume Format Converter")
    p.add_argument("--resume",    required=True)
    p.add_argument("--template",  required=True)
    p.add_argument("--output",    default="result.pdf")
    p.add_argument("--api-key",   default=None)
    p.add_argument("--save-json", action="store_true")
    args = p.parse_args()

    for f, n in ((args.resume,"Resume"),(args.template,"Template")):
        if not Path(f).exists():
            print(f"ERROR: {n} not found: {f}"); sys.exit(1)

    api_key = args.api_key or os.environ.get("OPENAI_API_KEY")
    if not api_key:
        print("ERROR: OPENAI_API_KEY missing"); sys.exit(1)

    client = OpenAI(api_key=api_key)

    print("="*55)
    print("  RESUME FORMAT CONVERTER  |  GPT-4o + ReportLab")
    print("="*55)

    print("\n[1/5] Extracting resume...")
    resume_text = extract_text(args.resume)
    print(f"      {len(resume_text)} chars")

    print("\n[2/5] Extracting template...")
    tmpl_text   = extract_text(args.template)
    footer_text = extract_footer(args.template)
    tmpl_images = pdf_to_images(args.template)
    print(f"      {len(tmpl_text)} chars | {len(tmpl_images)} page(s) | footer='{footer_text}'")

    result = analyze_and_extract(client, tmpl_images, tmpl_text, resume_text, footer_text)

    if args.save_json:
        json.dump(result, open("debug_result.json","w"), indent=2)
        print("      Saved: debug_result.json")

    build_pdf(result, args.output)

    print("\n"+"="*55)
    print(f"  Done! → {args.output}")
    print("="*55+"\n")

if __name__ == "__main__":
    main()
