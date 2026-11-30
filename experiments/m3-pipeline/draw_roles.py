"""M3 S8: beside()'s choices drawn on the store's training photos, to look
at before its numbers are set (this folder's README).

    python experiments/m3-pipeline/draw_roles.py [--all]

For each training date box that is tall, holds a keyword in its read, has
a keyword box overlapping it, ties two keywords, or takes no role or the
wrong one (--all: every box), a panel of the photo turned upright by the
box's turn (S4's): every date box (expiry green, mfg blue, other grey),
every keyword box (due orange, prod purple, code grey), the date's search
zones (on its line to the left, LINE_GAP heights; just above, ABOVE_GAP),
and a line to the keyword it took. Panels are stacked into sheets.

They show the retailer's photos: written only under
data/store/runs/m3-s8-roles/ (gitignored), the folder 700 and every file
600, and never committed. v1-val and v3-val are never drawn.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from bestbefore import store                          # noqa: E402
from bestbefore.reader import crops, piles, roles     # noqa: E402

OUT = store.RUNS_DIR / "m3-s8-roles"
COLOUR = {"expiry": (0, 160, 0), "mfg": (0, 90, 230), "other_date": (130, 130, 130),
          "due": (240, 140, 0), "prod": (170, 0, 200), "code": (110, 110, 110)}
DATE_PX = 36            # a date's height on the panel
PANEL_MAX_W = 1400
PER_SHEET = 6


def turned_image(layout: piles.StoreLayout, turn: int) -> Image.Image:
    with Image.open(layout.image) as im:
        im = im.convert("RGB")
    return im.transpose(crops._TRANSPOSE[turn]) if turn else im


def why_drawn(layout, b, box, kws, near, role) -> list[str]:
    why = []
    if crops.is_tall(box):
        why.append("tall")
    if roles.parse.roles_in(b["text"]):
        why.append("keyword in read")
    if any(min(box[2], k.xyxy[2]) > max(box[0], k.xyxy[0]) and min(box[3], k.xyxy[3]) > max(box[1], k.xyxy[1])
           for k in kws if k.label in roles.ROLE_OF):
        why.append("keyword box overlaps")
    if near:
        gaps = [roles.nearest(box, [k], b["turn"]) for k in kws if k.label in roles.ROLE_OF]
        if sum(g is not None and g.side == near.side and abs(g.gap - near.gap) < 1e-9 for g in gaps) > 1:
            why.append("tie")
    want = {"expiry": "expiry", "mfg": "mfg"}.get(b["label"])
    if want and role != want:
        why.append("no role" if role is None else "wrong role")
    return why


def panel(layout, b, kws, near, role, why) -> Image.Image:
    turn = b["turn"]
    im = turned_image(layout, turn)
    size = layout.size
    up = lambda xyxy: crops.turn_box(xyxy, size, turn)     # noqa: E731
    x1, y1, x2, y2 = up(layout.boxes[b["index"]].xyxy)
    h = y2 - y1
    rect = (max(0, x1 - (roles.LINE_GAP + 1) * h), max(0, y1 - (roles.ABOVE_GAP + 1) * h),
            min(im.width, x2 + 3 * h), min(im.height, y2 + 2 * h))
    scale = min(DATE_PX / h, PANEL_MAX_W / (rect[2] - rect[0]))
    crop = im.crop(tuple(round(v) for v in rect))
    crop = crop.resize((max(1, round(crop.width * scale)), max(1, round(crop.height * scale))), Image.Resampling.LANCZOS)
    d = ImageDraw.Draw(crop)
    to = lambda xyxy: [(xyxy[0] - rect[0]) * scale, (xyxy[1] - rect[1]) * scale,     # noqa: E731
                       (xyxy[2] - rect[0]) * scale, (xyxy[3] - rect[1]) * scale]
    d.rectangle(to((x1 - roles.LINE_GAP * h, y1, x1 + roles.GLUE * h, y2)), outline=(255, 0, 0), width=1)
    d.rectangle(to((x1, y1 - roles.ABOVE_GAP * h, x2, y1 + roles.GLUE * h)), outline=(255, 120, 120), width=1)
    for k, other in enumerate(layout.boxes):
        width = 4 if k == b["index"] else 2
        d.rectangle(to(up(other.xyxy)), outline=COLOUR[other.label], width=width)
    if near:
        kx1, ky1, kx2, ky2 = to(up(kws[near.index].xyxy))
        dx1, dy1, dx2, dy2 = to((x1, y1, x2, y2))
        start = ((kx1 + kx2) / 2, (ky1 + ky2) / 2)
        d.line([start, ((dx1 + dx2) / 2, (dy1 + dy2) / 2)], fill=(255, 0, 0), width=3)
    caption = (f"{layout.name} line {b['index']} {b['label']} {b['text']!r} turn {turn} | role {role} "
               f"| {near.side if near else '-'} {near.gap:.2f}h" if near else
               f"{layout.name} line {b['index']} {b['label']} {b['text']!r} turn {turn} | role {role} | -")
    out = Image.new("RGB", (max(crop.width, 900), crop.height + 40), "white")
    out.paste(crop, (0, 40))
    ImageDraw.Draw(out).text((6, 4), caption + "  [" + ", ".join(why) + "]", fill="black")
    return out


def save(image: Image.Image, path: Path) -> None:
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "wb") as f:
        image.save(f, "PNG")
    os.chmod(path, 0o600)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--all", action="store_true", help="every training date box, not only the ones to look at")
    args = ap.parse_args()
    os.umask(0o077)
    OUT.mkdir(mode=0o700, parents=True, exist_ok=True)
    os.chmod(OUT, 0o700)
    for old in OUT.glob("*.png"):
        old.unlink()
    panels = []
    for layout in piles.store_layouts("train"):          # never "val"
        kws = [k for k in layout.boxes if k.label in ("due", "prod", "code")]
        for b in layout.entry["boxes"]:
            box = layout.boxes[b["index"]].xyxy
            near = roles.nearest(box, kws, b["turn"])
            role = roles.role_of(b["text"], box, kws, b["turn"])
            why = why_drawn(layout, b, box, kws, near, role)
            if why or args.all:
                panels.append(panel(layout, b, kws, near, role, why))
    for s in range(0, len(panels), PER_SHEET):
        group = panels[s:s + PER_SHEET]
        sheet = Image.new("RGB", (max(p.width for p in group), sum(p.height + 10 for p in group)), (60, 60, 60))
        y = 0
        for p in group:
            sheet.paste(p, (0, y))
            y += p.height + 10
        save(sheet, OUT / f"sheet-{s // PER_SHEET + 1:02d}.png")
    print(f"{len(panels)} panels on {-(-len(panels) // PER_SHEET)} sheets in {OUT}")


if __name__ == "__main__":
    main()
