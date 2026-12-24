"""
For each format, this code extracts the largest HTML table from the response.
"""

from html import escape
import json
import os
import re
from typing import Any

from lxml import etree

from convert import html_to_numpy


_CU_INLINE_STYLE_TAGS = re.compile(
    r"</?(?:strong|em|del|s|strike|sup|sub)(?=[\s/>])[^>]*>",
    re.IGNORECASE,
)
_HTML_TABLE_BLOCK = re.compile(r"<table\b[\s\S]*?</table>", re.IGNORECASE)
_PIPE_SEPARATOR_ROW = re.compile(
    r"^\s*\|?\s*:?-{3,}:?\s*(?:\|\s*:?-{3,}:?\s*)+\|?\s*$|^\s*\|\s*:?-{3,}:?\s*\|\s*$"
)


def _content_understanding_table_to_html(table: dict[str, Any]) -> str:
    rows: list[list[str]] = [[] for _ in range(table["rowCount"])]
    for cell in table["cells"]:
        tag = "th" if "header" in cell.get("kind", "").lower() else "td"
        attributes = ""
        for attribute, key in (("rowspan", "rowSpan"), ("colspan", "columnSpan")):
            if cell.get(key, 1) > 1:
                attributes += f' {attribute}="{cell[key]}"'
        content = _CU_INLINE_STYLE_TAGS.sub("", cell.get("content", ""))
        content = escape(content.replace("\n", " "))
        rows[cell["rowIndex"]].append(f"<{tag}{attributes}>{content}</{tag}>")
    return "<table>" + "".join(
        "<tr>" + "".join(row) + "</tr>" for row in rows
    ) + "</table>"


def parse_azure_content_understanding_response(path: str) -> tuple[str | None, Any]:
    with open(path, encoding="utf-8") as handle:
        data = json.load(handle)
    payload = data.get("analyzeResult") or data
    tables = [
        table
        for content in payload.get("contents", [])
        for table in content.get("tables", [])
    ]
    largest = max(
        tables,
        key=lambda table: table["rowCount"] * table["columnCount"],
        default=None,
    )
    return (
        _content_understanding_table_to_html(largest) if largest else None,
        data,
    )


def _mistral_table_rank(source: str) -> tuple[int, int]:
    table = html_to_numpy(source)
    return table.size, len(source)


def parse_mistral_ocr_response(path: str) -> tuple[str | None, Any]:
    with open(path, encoding="utf-8") as handle:
        data = json.load(handle)
    tables = [
        str(table.get("content", "")).strip()
        for page in data.get("pages", [])
        if isinstance(page, dict)
        for table in page.get("tables", [])
        if isinstance(table, dict)
        and str(table.get("format", "")).lower() == "html"
        and str(table.get("content", "")).strip()
    ]
    if not tables:
        return None, data
    return max(tables, key=_mistral_table_rank), data


def _split_pipe_row(line: str) -> list[str]:
    stripped = line.strip()
    if stripped.startswith("|"):
        stripped = stripped[1:]
    if stripped.endswith("|"):
        stripped = stripped[:-1]
    return [cell.strip() for cell in stripped.split("|")]


def _pipe_table_to_html(lines: list[str]) -> str:
    header_cells = _split_pipe_row(lines[0])
    rows = [
        "<tr>" + "".join(f"<th>{escape(cell)}</th>" for cell in header_cells) + "</tr>"
    ]
    for line in lines[2:]:
        body_cells = _split_pipe_row(line)
        rows.append(
            "<tr>" + "".join(f"<td>{escape(cell)}</td>" for cell in body_cells) + "</tr>"
        )
    return "<table>" + "".join(rows) + "</table>"


def _extract_markdown_tables(markdown: str) -> list[str]:
    tables: list[str] = []
    if "<table" in markdown.lower():
        document = etree.HTML(markdown, parser=etree.HTMLParser())
        if document is not None:
            for element in document.xpath("//table[not(ancestor::table)]"):
                html = etree.tostring(element, encoding="unicode", method="html").strip()
                if html:
                    tables.append(html)

    without_html = _HTML_TABLE_BLOCK.sub("\n", markdown)
    lines = without_html.splitlines()
    index = 0
    while index + 1 < len(lines):
        if "|" in lines[index] and _PIPE_SEPARATOR_ROW.match(lines[index + 1]):
            block = [lines[index], lines[index + 1]]
            index += 2
            while index < len(lines) and "|" in lines[index] and lines[index].strip():
                block.append(lines[index])
                index += 1
            tables.append(_pipe_table_to_html(block))
            continue
        index += 1
    return tables


def parse_cohere_parse_response(path: str) -> tuple[str | None, Any]:
    with open(path, encoding="utf-8") as handle:
        data = json.load(handle)
    tables: list[str] = []
    for page in data.get("pages", []):
        if not isinstance(page, dict):
            continue
        markdown = page.get("markdown")
        content = (
            markdown.get("content", "")
            if isinstance(markdown, dict)
            else markdown if isinstance(markdown, str) else ""
        )
        if content:
            tables.extend(_extract_markdown_tables(content))
    if not tables:
        return None, data
    return max(tables, key=_mistral_table_rank), data


def parse_textract_response(path: str) -> tuple[str | None, Any]:
    if not os.path.exists(path):
        return None, None

    with open(path, "r") as f:
        data = json.load(f)

    return data["html_table"], data


def parse_gcloud_response(path: str) -> tuple[str | None, Any]:
    if not os.path.exists(path):
        return None, None

    try:
        with open(path, "r") as f:
            data = json.load(f)
    except Exception:
        return None, None

    return data["html_table"], data


def parse_reducto_response(path: str) -> tuple[str | None, Any]:
    if not os.path.exists(path):
        return None, None

    with open(path, "r") as f:
        data = json.load(f)

    if "error" in data:
        return None, data

    longest_html = None
    max_length = 0

    for chunk in data["result"]["chunks"]:
        blocks = chunk["blocks"]
        for block in blocks:
            if block["type"] == "Table":
                if len(block["content"]) > max_length:
                    max_length = len(block["content"])
                    longest_html = block["content"]

    return longest_html, data


def parse_chunkr_response(path: str) -> tuple[str | None, Any]:
    if not os.path.exists(path):
        return None, None

    with open(path, "r") as f:
        data = json.load(f)

    if data.get("status") != "Succeeded":
        return None, data

    largest_html = None
    max_length = 0

    try:
        for output in (
            data.get("output", [])
            if "chunks" not in data.get("output")
            else data["output"]["chunks"]
        ):
            for segment in output.get("segments", []):
                if segment.get("segment_type") == "Table" and segment.get("html"):
                    if len(segment["html"]) > max_length:
                        max_length = len(segment["html"])
                        largest_html = segment["html"]
    except Exception:
        import traceback

        traceback.print_exc()
        print(data)

    return largest_html, data


def parse_unstructured_response(path: str) -> tuple[str | None, Any]:
    if not os.path.exists(path):
        return None, None

    with open(path, "r") as f:
        data = json.load(f)

    largest_html = None
    max_length = 0

    for element in data.get("elements", []):
        if element.get("type") == "Table" and element.get("metadata", {}).get(
            "text_as_html"
        ):
            html = element["metadata"]["text_as_html"]
            if len(html) > max_length:
                max_length = len(html)
                largest_html = html

    return largest_html, data


def parse_gpt4o_response(path: str) -> tuple[str | None, Any]:
    if not os.path.exists(path):
        return None, None

    with open(path, "r") as f:
        data = json.load(f)

    html = data["html_table"]
    # Extract just the table portion between <table> and </table>
    start = html.find("<table>")
    end = html.find("</table>") + 8
    if start != -1 and end != -1:
        return html[start:end], data
    return None, data


def parse_azure_response(path: str) -> tuple[str | None, Any]:
    data = None
    try:
        with open(path, "r") as f:
            data = json.load(f)

        def azure_to_html(table: Any) -> str:
            html = "<table>"
            for row_index in range(table["rowCount"]):
                html += "<tr>"
                for col_index in range(table["columnCount"]):
                    cell = next(
                        (
                            c
                            for c in table["cells"]
                            if c["rowIndex"] == row_index
                            and c["columnIndex"] == col_index
                        ),
                        None,
                    )
                    if cell:
                        content = (
                            cell["content"]
                            .replace(":selected:", "")
                            .replace(":unselected:", "")
                        )
                        tag = "th" if cell.get("kind") == "columnHeader" else "td"
                        rowspan = (
                            f" rowspan='{cell['rowSpan']}'" if "rowSpan" in cell else ""
                        )
                        colspan = (
                            f" colspan='{cell['columnSpan']}'"
                            if "columnSpan" in cell
                            else ""
                        )
                        html += f"<{tag}{rowspan}{colspan}>{content}</{tag}>"
                    else:
                        pass
                html += "</tr>"
            html += "</table>"
            return html

        # Find table with largest area (row count * column count)
        largest_table = max(
            data["tables"], key=lambda t: t["rowCount"] * t["columnCount"]
        )
        return azure_to_html(largest_table), data
    except Exception:
        return None, data
