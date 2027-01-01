"""Minimal pure-stdlib OOXML (.xlsx) writer for publication tables.

Produces Excel-, LibreOffice-, and Google Sheets-compatible .xlsx files with
zero external dependencies (no openpyxl or xlsxwriter required). Uses inlineStr
for text cells and numeric <v> for ints/floats, with clean bold header styling.
"""

from __future__ import annotations

import math
import zipfile
from pathlib import Path
from typing import Iterable, Sequence
from xml.sax.saxutils import escape

import numpy as np
import pandas as pd


def _col_letter(idx_1based: int) -> str:
    letters = []
    n = idx_1based
    while n > 0:
        n, rem = divmod(n - 1, 26)
        letters.append(chr(ord("A") + rem))
    return "".join(reversed(letters))


def _sanitize_xml(text: str) -> str:
    # Strip ASCII control chars disallowed in XML 1.0
    cleaned = "".join(ch for ch in text if ch in ("\t", "\n", "\r") or ord(ch) >= 0x20)
    return escape(cleaned)


def _cell_xml(ref: str, value: object, style_idx: int = 0) -> str:
    if value is None:
        return f'<c r="{ref}" s="{style_idx}"/>'
    if isinstance(value, bool):
        return f'<c r="{ref}" s="{style_idx}" t="b"><v>{1 if value else 0}</v></c>'
    if isinstance(value, (int, np.integer)):
        return f'<c r="{ref}" s="{style_idx}"><v>{int(value)}</v></c>'
    if isinstance(value, (float, np.floating)):
        fv = float(value)
        if not math.isfinite(fv):
            return f'<c r="{ref}" s="{style_idx}" t="inlineStr"><is><t>{_sanitize_xml(str(fv))}</t></is></c>'
        return f'<c r="{ref}" s="{style_idx}"><v>{fv:.10g}</v></c>'
    txt = str(value)
    if txt in ("nan", "NaN", "None"):
        return f'<c r="{ref}" s="{style_idx}"/>'
    return f'<c r="{ref}" s="{style_idx}" t="inlineStr"><is><t xml:space="preserve">{_sanitize_xml(txt)}</t></is></c>'


def _build_sheet_xml(df: pd.DataFrame) -> str:
    rows_xml = []
    # Header row (style 1 = bold shaded header)
    header_cells = [
        _cell_xml(f"{_col_letter(ci)}1", col, style_idx=1)
        for ci, col in enumerate(df.columns, start=1)
    ]
    rows_xml.append(f'<row r="1">{"".join(header_cells)}</row>')

    # Data rows (style 0 = normal)
    for ri, tup in enumerate(df.itertuples(index=False, name=None), start=2):
        cells = [
            _cell_xml(f"{_col_letter(ci)}{ri}", val, style_idx=0)
            for ci, val in enumerate(tup, start=1)
        ]
        rows_xml.append(f'<row r="{ri}">{"".join(cells)}</row>')

    # Column widths bounded cleanly for readability
    cols_xml = []
    for ci, col in enumerate(df.columns, start=1):
        sample_vals = [str(col)] + [str(v) for v in df[col].head(40).tolist()]
        width = min(max(max(len(s) for s in sample_vals) + 3, 10), 48)
        cols_xml.append(f'<col min="{ci}" max="{ci}" width="{width}" customWidth="1"/>')

    return (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
        f'<cols>{"".join(cols_xml)}</cols>'
        f'<sheetData>{"".join(rows_xml)}</sheetData>'
        '</worksheet>'
    )


def write_xlsx(df: pd.DataFrame, path: Path, sheet_name: str = "Table") -> Path:
    """Write a pandas DataFrame to a valid OOXML .xlsx file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    safe_sheet = "".join(ch for ch in sheet_name if ch not in r'[]:*?/\\')[:31] or "Table"

    content_types = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
        '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
        '<Default Extension="xml" ContentType="application/xml"/>'
        '<Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>'
        '<Override PartName="/xl/worksheets/sheet1.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>'
        '<Override PartName="/xl/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.styles+xml"/>'
        '</Types>'
    )
    rels = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="xl/workbook.xml"/>'
        '</Relationships>'
    )
    workbook = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" '
        'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
        f'<sheets><sheet name="{_sanitize_xml(safe_sheet)}" sheetId="1" r:id="rId1"/></sheets>'
        '</workbook>'
    )
    wb_rels = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet1.xml"/>'
        '<Relationship Id="rId2" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles" Target="styles.xml"/>'
        '</Relationships>'
    )
    styles = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<styleSheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
        '<fonts count="2">'
        '<font><sz val="10"/><name val="Calibri"/></font>'
        '<font><b/><sz val="10"/><color rgb="FFFFFFFF"/><name val="Calibri"/></font>'
        '</fonts>'
        '<fills count="3">'
        '<fill><patternFill patternType="none"/></fill>'
        '<fill><patternFill patternType="gray125"/></fill>'
        '<fill><patternFill patternType="solid"><fgColor rgb="FF6E1D34"/></patternFill></fill>'
        '</fills>'
        '<borders count="1"><border><left/><right/><top/><bottom/><diagonal/></border></borders>'
        '<cellStyleXfs count="1"><xf numFmtId="0" fontId="0" fillId="0" borderId="0"/></cellStyleXfs>'
        '<cellXfs count="2">'
        '<xf numFmtId="0" fontId="0" fillId="0" borderId="0" xfId="0"/>'
        '<xf numFmtId="0" fontId="1" fillId="2" borderId="0" xfId="0" applyFont="1" applyFill="1"/>'
        '</cellXfs>'
        '</styleSheet>'
    )

    sheet_xml = _build_sheet_xml(df)
    tmp = path.with_suffix(".xlsx.tmp")
    with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("[Content_Types].xml", content_types)
        zf.writestr("_rels/.rels", rels)
        zf.writestr("xl/workbook.xml", workbook)
        zf.writestr("xl/_rels/workbook.xml.rels", wb_rels)
        zf.writestr("xl/styles.xml", styles)
        zf.writestr("xl/worksheets/sheet1.xml", sheet_xml)
    tmp.replace(path)
    return path
