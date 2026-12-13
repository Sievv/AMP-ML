"""Minimal .xlsx reader, standard library only."""

import re
import zipfile
from xml.etree import ElementTree as ET

NS = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
REL = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}"


def _column(ref):
    n = 0
    for ch in re.match(r"[A-Z]+", ref).group(0):
        n = n * 26 + (ord(ch) - 64)
    return n - 1


def _text(element):
    return "".join(t.text or "" for t in element.iter(f"{NS}t"))


def sheets(path):
    archive = zipfile.ZipFile(path)

    shared = []
    if "xl/sharedStrings.xml" in archive.namelist():
        root = ET.fromstring(archive.read("xl/sharedStrings.xml"))
        shared = [_text(si) for si in root.findall(f"{NS}si")]

    workbook = ET.fromstring(archive.read("xl/workbook.xml"))
    rels = ET.fromstring(archive.read("xl/_rels/workbook.xml.rels"))
    target = {r.get("Id"): r.get("Target") for r in rels}

    for sheet in workbook.find(f"{NS}sheets"):
        part = target[sheet.get(f"{REL}id")].lstrip("/")
        if not part.startswith("xl/"):
            part = "xl/" + part
        root = ET.fromstring(archive.read(part))

        rows = []
        for row in root.iter(f"{NS}row"):
            cells = {}
            for cell in row.findall(f"{NS}c"):
                value = cell.find(f"{NS}v")
                if value is None:
                    inline = cell.find(f"{NS}is")
                    text = _text(inline) if inline is not None else ""
                elif cell.get("t") == "s":
                    text = shared[int(value.text)]
                else:
                    text = value.text or ""
                cells[_column(cell.get("r"))] = text
            rows.append([cells.get(i, "") for i in range(max(cells) + 1)]
                        if cells else [])
        yield sheet.get("name"), rows


def table(path, name):
    for sheet_name, rows in sheets(path):
        if sheet_name != name:
            continue
        header = rows[0]
        return [dict(zip(header, row + [""] * (len(header) - len(row))))
                for row in rows[1:] if any(cell != "" for cell in row)]
    raise KeyError(f"No sheet named {name!r} in {path}")
