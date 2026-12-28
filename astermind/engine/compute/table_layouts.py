"""Lossless layout dictionary for physical graph archives.

Only the ordered call names, spec *indices* and complete dependencies are
shared. Operands, transfer bytes, hardware, routing and all other per-shape
fields remain with their program. The original expanded format is accepted.
"""
import json


def pack_layouts(document):
    archive = document.get("graph_archive")
    if not archive or "layouts" in archive or len(archive.get("programs", ())) < 2:
        return document
    layouts, programs, indices = [], [], {}
    for program in archive["programs"]:
        item = program.copy()
        calls, edges = item.pop("calls"), item.pop("edges")
        if "layout_id" in item:
            raise ValueError("ambiguous physical graph layout")
        # Preserve JSON scalar types, including false vs 0 and 1.0 vs 1.
        # This work happens only at archive generation time.
        key = json.dumps((calls, edges), allow_nan=False, separators=(",", ":"))
        index = indices.setdefault(key, len(layouts))
        if index == len(layouts):
            layouts.append(dict(calls=calls, edges=edges))
        programs.append(dict(item, layout_id=index))
    if len(layouts) == len(programs):
        return document
    return dict(document, graph_archive=dict(archive, layouts=layouts, programs=programs))


def expand_layouts(document):
    """Validate every reference before the regular archive decoder runs."""
    archive = document.get("graph_archive") if isinstance(document, dict) else None
    if not archive or "layouts" not in archive:
        return document
    data = archive.copy()
    layouts = data.pop("layouts")
    if not isinstance(layouts, list) or any(not isinstance(layout, dict)
            or set(layout) != {"calls", "edges"} for layout in layouts):
        raise ValueError("invalid physical graph layout dictionary")
    programs = []
    for program in data["programs"]:
        item = program.copy()
        index = item.pop("layout_id", None)
        if (type(index) is not int or not 0 <= index < len(layouts)
                or "calls" in item or "edges" in item):
            raise ValueError("invalid physical graph layout reference")
        item.update(layouts[index])
        programs.append(item)
    data["programs"] = programs
    return dict(document, graph_archive=data)
