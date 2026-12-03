#!/usr/bin/env python
"""Render a contact sheet of image pairs from a CSV (columns eval_path, pre_path, plus a label column).

Usage: overlap_sheet.py pairs.csv out.jpg --label ssim --rows 8 [--start 0]
Each row of the sheet holds two pairs: evaluation image | pretraining image.
"""
import argparse
import csv
import os

from PIL import Image, ImageDraw


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv"); ap.add_argument("out")
    ap.add_argument("--label", default="ssim"); ap.add_argument("--rows", type=int, default=8)
    ap.add_argument("--start", type=int, default=0); ap.add_argument("--cell", type=int, default=200)
    a = ap.parse_args()
    rows = list(csv.DictReader(open(a.csv)))[a.start:a.start + 2 * a.rows]
    c = a.cell; W = 2 * (2 * c + 16); H = a.rows * (c + 16)
    sheet = Image.new("RGB", (W, H), "white"); dr = ImageDraw.Draw(sheet)
    for k, r in enumerate(rows):
        x0, y0 = (k % 2) * (2 * c + 16), (k // 2) * (c + 16)
        for j, p in enumerate((r["eval_path"], r["pre_path"])):
            im = Image.open(p).convert("RGB"); im.thumbnail((c, c)); sheet.paste(im, (x0 + j * c, y0))
        dr.text((x0 + 2, y0 + c + 2), f"#{a.start + k} {r[a.label]} {os.path.basename(r['eval_path'])[:26]}",
                fill="black")
    sheet.save(a.out, quality=90)


if __name__ == "__main__":
    main()
