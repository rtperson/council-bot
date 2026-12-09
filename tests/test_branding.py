"""Stepwell branding on the HTML report (branding.py). Offline; no model calls."""
import hashlib

from council.branding import COLORS, LOGO_PATH, apply_branding

# SHA-256 of Brand Brain > 01 Logos > stepwell-display-logo-1200x400.png
BRAND_BRAIN_SHA256 = "9ace5d43bd31b2b87438edc39d6fa932455fbc897a5b7ec2ce82a239c42ab43c"

REPORT = (
    "<!DOCTYPE html><html><head><title>R</title><style>body{background:#f6f7f9}</style></head>"
    '<body class="x"><h1>Report</h1></body></html>'
)


def test_logo_file_matches_brand_brain():
    assert hashlib.sha256(LOGO_PATH.read_bytes()).hexdigest() == BRAND_BRAIN_SHA256


def test_palette_matches_brand_guide_v2_2():
    assert COLORS == {
        "ink": "#09404C", "deep-teal": "#0F6B73", "terracotta": "#C27046", "kiln": "#9A4A26",
        "sandstone": "#D9B892", "water-blue": "#7FB8C1", "cream": "#F7E9D7", "white": "#FFFFFF",
    }


def test_logo_goes_right_after_body():
    out = apply_branding(REPORT)
    body_end = out.index('<body class="x">') + len('<body class="x">')
    assert out[body_end:].startswith('<div class="stepwell-brand"')
    assert "data:image/png;base64," in out
    assert out.index('class="stepwell-brand"') < out.index("<h1>Report</h1>")
    assert out.count('class="stepwell-brand"') == 1


def test_brand_styles_come_after_the_models_styles():
    out = apply_branding(REPORT)
    assert out.index("body{background:#f6f7f9}") < out.index('id="stepwell-brand"') < out.index("</head>")
    assert "background:#F7E9D7" in out


def test_branding_added_even_without_head_or_body():
    out = apply_branding("<h1>Report</h1>")
    assert out.startswith('<style id="stepwell-brand">')
    assert '<div class="stepwell-brand"' in out
    assert out.endswith("<h1>Report</h1>")


def test_report_stays_self_contained():
    out = apply_branding("<html><head></head><body><p>x</p></body></html>")
    assert "http://" not in out and "https://" not in out
