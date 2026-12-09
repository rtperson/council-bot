# src/council/branding.py
"""
Applies the Stepwell brand to every HTML report.

The moderator writes the report and is asked to use the brand palette
(tasks.yaml, html_report). This module then adds, in code, the parts that
must appear every time:

  - the Stepwell logo at the top of the page, embedded as a data URI so the
    report stays a single self-contained file;
  - a small brand stylesheet placed after the model's own styles, so the page
    background, text color, fonts, headings and links follow the brand even
    if the model picks other colors.

Sources (SharePoint, Strategy Team > Brand Brain):
  01 Logos > stepwell-display-logo-1200x400.png (white background)
  02 Colors & Fonts > Stepwell Brand Guide v2.2, section 10 (palette)
  Logo rule: at least 120 px wide on screen; Cream or White background.
"""
import base64
import re
from functools import lru_cache
from pathlib import Path

LOGO_PATH = Path(__file__).parent / "assets" / "stepwell-logo.png"
LOGO_ALT = "Stepwell. Step in. Rise up."
LOGO_WIDTH_PX = 240

# Brand Guide v2.2, section 10
COLORS = {
    "ink": "#09404C",
    "deep-teal": "#0F6B73",
    "terracotta": "#C27046",
    "kiln": "#9A4A26",
    "sandstone": "#D9B892",
    "water-blue": "#7FB8C1",
    "cream": "#F7E9D7",
    "white": "#FFFFFF",
}
HEADING_FONT = '"Montserrat", "Segoe UI", Helvetica, Arial, sans-serif'
BODY_FONT = '"Source Sans 3", "Source Sans Pro", "Segoe UI", Helvetica, Arial, sans-serif'

_BODY_OPEN = re.compile(r"<body\b[^>]*>", re.IGNORECASE)
_HEAD_CLOSE = re.compile(r"</head\s*>", re.IGNORECASE)


@lru_cache(maxsize=1)
def _logo_data_uri() -> str:
    return "data:image/png;base64," + base64.b64encode(LOGO_PATH.read_bytes()).decode("ascii")


def brand_css() -> str:
    c = COLORS
    variables = "".join(f"--sw-{name}:{hex_};" for name, hex_ in c.items())
    return (
        '<style id="stepwell-brand">'
        f":root{{{variables}}}"
        f"body{{background:{c['cream']};color:{c['ink']};font-family:{BODY_FONT};}}"
        f"h1,h2,h3,h4,h5,h6{{font-family:{HEADING_FONT};}}"
        f"h2,h3{{color:{c['deep-teal']};}}"
        f"a{{color:{c['deep-teal']};}}"
        f".stepwell-brand{{background:{c['white']};padding:16px 24px;margin:0;"
        f"border-bottom:4px solid {c['deep-teal']};}}"
        ".stepwell-brand img{display:block;height:auto;max-width:100%;}"
        "</style>"
    )


def logo_header() -> str:
    return (
        '<div class="stepwell-brand" role="banner">'
        f'<img src="{_logo_data_uri()}" alt="{LOGO_ALT}" width="{LOGO_WIDTH_PX}" '
        f'style="width:{LOGO_WIDTH_PX}px">'
        "</div>"
    )


def apply_branding(html: str) -> str:
    """Add the brand stylesheet at the end of <head> and the logo just after <body>.

    If the model left out <head> or <body>, the pieces go at the start instead.
    """
    head = _HEAD_CLOSE.search(html)
    if head:
        html = html[: head.start()] + brand_css() + html[head.start():]
    else:
        html = brand_css() + html

    if not LOGO_PATH.exists():
        return html
    body = _BODY_OPEN.search(html)
    if body:
        return html[: body.end()] + logo_header() + html[body.end():]
    return html.replace(brand_css(), brand_css() + logo_header(), 1)
