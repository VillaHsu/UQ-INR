"""Render individual white SVG annotations with the system Rsvg/Cairo bindings.

Called by prepare_real_tem_dataset.py using /usr/bin/python3. No NumPy/OpenCV
dependency is needed in this interpreter. Original SVGs are never rewritten.
"""

import argparse
import copy
import io
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import cairo
import gi
from PIL import Image

gi.require_version("Rsvg", "2.0")
from gi.repository import Rsvg

DRAWABLES = {"path", "ellipse", "circle", "polygon", "rect", "polyline", "line", "text"}


def local_name(node):
    return node.tag.rsplit("}", 1)[-1]


def annotation_ids(root):
    """Select white visible objects, respecting ancestor visibility and fill."""
    selected = []

    def visit(node, inherited, hidden=False):
        if local_name(node) in {"defs", "metadata", "namedview"}:
            return
        style = dict(inherited)
        for key in ("fill", "visibility"):
            if key in node.attrib:
                style[key] = node.get(key)
        own = dict(item.split(":", 1) for item in node.get("style", "").split(";") if ":" in item)
        own = {k.strip(): v.strip() for k, v in own.items()}
        style.update(own)
        hidden = hidden or own.get("display", node.get("display")) == "none"
        hidden = hidden or own.get("opacity", node.get("opacity")) == "0"
        fill = style.get("fill", "black").lower().replace(" ", "")
        visible = not hidden and style.get("visibility") not in {"hidden", "collapse"}
        if visible and local_name(node) in DRAWABLES and fill in {"#ffffff", "#fff", "white", "rgb(255,255,255)"}:
            if not node.get("id"):
                node.set("id", "conversion_object_{:04d}".format(len(selected) + 1))
            selected.append(node.get("id"))
        for child in node:
            visit(child, style, hidden)

    visit(root, {})
    if len(selected) != len(set(selected)):
        raise ValueError("Duplicate annotation IDs in SVG")
    return selected


def render(root, size):
    handle = Rsvg.Handle.new_from_data(ET.tostring(root))
    surface = cairo.ImageSurface(cairo.FORMAT_ARGB32, size, size)
    context = cairo.Context(surface)
    # Black behind transparent regions makes foreground thresholding explicit.
    context.set_source_rgb(0, 0, 0)
    context.paint()
    viewport = Rsvg.Rectangle()
    viewport.x = viewport.y = 0
    viewport.width = viewport.height = size
    handle.render_document(context, viewport)
    stream = io.BytesIO()
    surface.write_to_png(stream)
    return Image.open(io.BytesIO(stream.getvalue())).convert("L").point(
        lambda value: 255 if value > 127 else 0, mode="1"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("svg", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--size", type=int, default=1024)
    args = parser.parse_args()
    root = ET.parse(args.svg).getroot()
    selected = annotation_ids(root)
    if not selected:
        raise ValueError("No visible white annotation objects: {}".format(args.svg))
    # Embedded source images are not annotations; removing them also avoids
    # loading large hidden images or following external image references.
    for parent in root.iter():
        for child in list(parent):
            if local_name(child) == "image":
                parent.remove(child)
    args.output.mkdir(parents=True, exist_ok=True)
    render(root, args.size).save(args.output / "all_objects.png")
    objects = []
    for index, object_id in enumerate(selected, 1):
        isolated = copy.deepcopy(root)
        for parent in isolated.iter():
            for child in list(parent):
                if child.get("id") in selected and child.get("id") != object_id:
                    parent.remove(child)
        filename = "object_{:04d}.png".format(index)
        mask = render(isolated, args.size)
        mask.save(args.output / filename)
        objects.append({"id": object_id, "mask": filename, "pixel_bbox": mask.getbbox()})
    print(json.dumps({"viewBox": root.get("viewBox"), "objects": objects}))


if __name__ == "__main__":
    main()
