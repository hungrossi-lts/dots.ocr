"""
Detection-only test for dots.ocr: bounding boxes + categories, NO text recognition.

Uses prompt_layout_only_en so the model emits just layout JSON (fast decode).
Loads the model once, then processes every input file.

Outputs per file into output/<stem>-detection/:
  - <stem>[_page_N].jpg   page image with labeled bounding boxes drawn
  - <stem>[_page_N].json  [{"bbox": [x1,y1,x2,y2], "category": "..."}]
Prints per-category detection counts.

Usage:
  python tools/test-ocr-detection.py R8.pdf R46.pdf
  python tools/test-ocr-detection.py demo/demo_image1.jpg --max-pixels 1500000
"""
import argparse
import json
import os
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from dots_ocr.parser import DotsOCRParser


def main():
    ap = argparse.ArgumentParser(description="dots.ocr layout detection only (bbox + category)")
    ap.add_argument("sources", nargs="+", help="PDF or image files")
    ap.add_argument("--max-pixels", type=int, default=None, help="downscale input, trades accuracy for speed")
    ap.add_argument("--dpi", type=int, default=200)
    args = ap.parse_args()

    # Model loads once here (~6GB, partial CPU offload on 4GB VRAM)
    parser = DotsOCRParser(use_hf=True, dpi=args.dpi, max_pixels=args.max_pixels)

    for source in args.sources:
        stem = os.path.splitext(os.path.basename(source))[0]
        out_dir = os.path.join("output", f"{stem}-detection")
        results = parser.parse_file(source, output_dir=out_dir, prompt_mode="prompt_layout_only_en")

        counts = Counter()
        for result in results:
            with open(result["layout_info_path"], encoding="utf-8") as f:
                cells = json.load(f)
            if isinstance(cells, list):
                counts.update(cell["category"] for cell in cells)
            else:
                print(f"  WARN page {result['page_no']}: model output not valid JSON")
        print(f"== {source}: {sum(counts.values())} boxes {dict(counts)}")
        print(f"   annotated images + json in {os.path.join(out_dir, stem)}")


if __name__ == "__main__":
    main()
