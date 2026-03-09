# Resume Format Converter (GPT-4o Powered)

Converts a resume PDF to match the format/style of a template PDF, keeping all original content intact.

---

## Setup

### 1. Install System Dependency (Poppler — needed by pdf2image)

**Windows:**
Download from https://github.com/oschwartz10612/poppler-windows/releases
Then add the `bin/` folder to your PATH.

**Mac:**
```bash
brew install poppler
```

**Ubuntu/Linux:**
```bash
sudo apt-get install poppler-utils
```

### 2. Install Python Dependencies

```bash
pip install -r requirements.txt
```

### 3. Set Your OpenAI API Key

**Windows (CMD):**
```cmd
set OPENAI_API_KEY=sk-your-key-here
```

**Mac/Linux:**
```bash
export OPENAI_API_KEY=sk-your-key-here
```

Or pass it directly via `--api-key` flag.

---

## Usage

```bash
python resume_converter.py --resume my_resume.pdf --template target_format.pdf --output result.pdf
```

### All Options

| Flag | Description |
|------|-------------|
| `--resume` | Path to your source resume PDF (required) |
| `--template` | Path to the target format/style PDF (required) |
| `--output` | Output file path (default: `converted_resume.pdf`) |
| `--api-key` | Your OpenAI API key (optional if env var is set) |
| `--save-html` | Also save the intermediate HTML for debugging |

### Example with all flags

```bash
python resume_converter.py \
  --resume john_resume.pdf \
  --template modern_template.pdf \
  --output john_modern_resume.pdf \
  --save-html
```

---

## How It Works

1. **Extract** — Reads all text content from your resume PDF using `pdfplumber`
2. **Analyze** — Converts the template PDF to images and sends to GPT-4o Vision to extract colors, layout, fonts, and structure
3. **Remap** — GPT-4o reorganizes your resume content to match the template's section structure
4. **Render** — Jinja2 generates an HTML file with the new styling applied
5. **Export** — WeasyPrint converts the HTML to a final PDF

---

## Notes

- Content of the original resume is **never changed**, only the format
- The `--save-html` flag is useful if the PDF output looks off — you can inspect the HTML directly
- Works best when the template PDF has clear, distinct colors and layout
