"""
Test script for dots.ocr element extraction.

Reads parser output (output/<stem>/<stem>*.json) and the source PDF/image,
then extracts per-category assets and runs sanity checks:
  - images/    Picture bbox crops (PNG)
  - tables/    Table HTML (.html) + bbox crop (PNG)
  - formulas/  Formula LaTeX (.tex) + bbox crop (PNG)
  - texts.txt  All textual cells in reading order
  - special-characters.txt  Non-ASCII chars w/ unicode names, counts, sources
  - summary.json  Category counts + check results

Usage (run parser first if output JSON missing):
  set PYTHONPATH=c:\\code\\dots.ocr
  python tools/test-ocr-extraction.py R8.pdf
  python tools/test-ocr-extraction.py R46.pdf --output-dir output/R46
"""
import argparse
import glob
import json
import os
import sys
import unicodedata
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from dots_ocr.utils.doc_utils import load_images_from_pdf
from dots_ocr.utils.image_utils import fetch_image

# Categories whose cell text is plain/markdown text
TEXT_CATEGORIES = {"Text", "Title", "Section-header", "List-item", "Caption",
                   "Footnote", "Page-header", "Page-footer"}


def load_page_images(source_path, dpi=200):
    """Render source into list of PIL images, same coordinate space as parser JSON."""
    if source_path.lower().endswith(".pdf"):
        return load_images_from_pdf(source_path, dpi=dpi)
    return [fetch_image(source_path)]


def crop(image, bbox):
    """Clamp bbox to image bounds and crop."""
    x1, y1, x2, y2 = bbox
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(image.width, x2), min(image.height, y2)
    return image.crop((x1, y1, x2, y2))


def special_characters_report(cells):
    """Collect non-ASCII chars across all cell texts with source categories."""
    counts, sources = Counter(), {}
    for cell in cells:
        for ch in cell.get("text", ""):
            if ord(ch) > 127:
                counts[ch] += 1
                sources.setdefault(ch, set()).add(cell["category"])
    lines = []
    for ch, n in counts.most_common():
        name = unicodedata.name(ch, "UNKNOWN")
        lines.append(f"U+{ord(ch):04X} '{ch}' x{n}  {name}  from: {', '.join(sorted(sources[ch]))}")
    return lines


def extract_page(page_image, cells, out_dir, page_idx, summary):
    """Extract one page's cells into category folders; update summary counts/checks."""
    for i, cell in enumerate(cells):
        category, bbox = cell["category"], cell["bbox"]
        text = cell.get("text", "")
        tag = f"page{page_idx}_cell{i:02d}"
        summary["counts"][category] = summary["counts"].get(category, 0) + 1

        # Check: bbox sane
        x1, y1, x2, y2 = bbox
        if not (x2 > x1 and y2 > y1 and x2 <= page_image.width + 2 and y2 <= page_image.height + 2):
            summary["checks"]["bbox_out_of_bounds"].append(f"{tag} {category} {bbox}")

        if category == "Picture":
            crop(page_image, bbox).save(os.path.join(out_dir, "images", f"{tag}.png"))
        elif category == "Table":
            crop(page_image, bbox).save(os.path.join(out_dir, "tables", f"{tag}.png"))
            with open(os.path.join(out_dir, "tables", f"{tag}.html"), "w", encoding="utf-8") as f:
                f.write(text)
            if "<table" not in text:  # Check: table must be HTML per prompt spec
                summary["checks"]["table_not_html"].append(tag)
        elif category == "Formula":
            crop(page_image, bbox).save(os.path.join(out_dir, "formulas", f"{tag}.png"))
            with open(os.path.join(out_dir, "formulas", f"{tag}.tex"), "w", encoding="utf-8") as f:
                f.write(text)
            if not text.strip():  # Check: formula must have LaTeX text
                summary["checks"]["empty_formula"].append(tag)
        elif category in TEXT_CATEGORIES:
            if not text.strip():
                summary["checks"]["empty_text"].append(f"{tag} {category}")
            summary["_texts"].append(f"[{category}] {text}")


def main():
    ap = argparse.ArgumentParser(description="Extract and verify dots.ocr elements")
    ap.add_argument("source", help="source PDF or image file")
    ap.add_argument("--output-dir", default=None, help="parser output dir (default: output/<stem>)")
    ap.add_argument("--dpi", type=int, default=200, help="must match parser --dpi")
    args = ap.parse_args()

    stem = os.path.splitext(os.path.basename(args.source))[0]
    parser_out = args.output_dir or os.path.join("output", stem)
    json_files = sorted(glob.glob(os.path.join(parser_out, "*.json")))
    if not json_files:
        sys.exit(f"No parser JSON in {parser_out}. Run first: python dots_ocr/parser.py {args.source} --use_hf true")

    page_images = load_page_images(args.source, dpi=args.dpi)
    out_dir = os.path.join(parser_out, "extracted")
    for sub in ("images", "tables", "formulas"):
        os.makedirs(os.path.join(out_dir, sub), exist_ok=True)

    summary = {"source": args.source, "pages": len(json_files), "counts": {},
               "checks": {"bbox_out_of_bounds": [], "table_not_html": [],
                          "empty_formula": [], "empty_text": []},
               "_texts": []}
    all_cells = []
    for json_path in json_files:
        # page index from filename suffix "_page_N", single images use page 0
        base = os.path.splitext(os.path.basename(json_path))[0]
        page_idx = int(base.rsplit("_page_", 1)[1]) if "_page_" in base else 0
        with open(json_path, encoding="utf-8") as f:
            cells = json.load(f)
        if not isinstance(cells, list):  # filtered/failed parse saves raw string
            summary["checks"].setdefault("invalid_json_pages", []).append(base)
            continue
        all_cells.extend(cells)
        extract_page(page_images[page_idx], cells, out_dir, page_idx, summary)

    with open(os.path.join(out_dir, "texts.txt"), "w", encoding="utf-8") as f:
        f.write("\n\n".join(summary.pop("_texts")))
    with open(os.path.join(out_dir, "special-characters.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(special_characters_report(all_cells)))

    failed = {k: v for k, v in summary["checks"].items() if v}
    summary["result"] = "FAIL" if failed else "PASS"
    with open(os.path.join(out_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(f"== {args.source} -> {out_dir}")
    print(f"counts: {summary['counts']}")
    print(f"result: {summary['result']}" + (f" checks failed: {failed}" if failed else ""))


if __name__ == "__main__":
    main()
