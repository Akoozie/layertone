"""Names typed by people, made safe for XML, file names and HTTP headers."""
import re
import unicodedata
from pathlib import Path
from urllib.parse import quote

OURS = (".3mf", ".stl", ".png")     # what the command line tools write
RESERVED = {"con", "prn", "aux", "nul", *(f"{d}{i}" for d in ("com", "lpt") for i in range(1, 10))}


def clean_text(text):
    """Drop control characters and lone surrogates, which XML does not allow."""
    return "".join(c for c in str(text) if unicodedata.category(c) not in ("Cc", "Cs") and c not in "\ufffe\uffff")


def xml_attr(text):
    text = clean_text(text)
    return text.replace("&", "&amp;").replace('"', "&quot;").replace("<", "&lt;").replace(">", "&gt;")


def safe_name(text, default="layertone"):
    """A file name (no folder) that Windows, macOS and Linux all accept."""
    s = re.sub(r'[<>:"/\\|?*]', "_", clean_text(text)).strip(" .")
    while len(s.encode()) > 180:            # leave room for _A1.3mf and friends (file systems stop at 255 bytes)
        s = s[:-1]
    s = s.strip(" .")
    if s.split(".")[0].lower() in RESERVED:
        s = "_" + s
    return s or default


def disposition(filename):
    """Content-Disposition for any name: an ASCII fallback plus the real one."""
    plain = filename.encode("ascii", "replace").decode().replace("?", "_")
    return f"attachment; filename=\"{plain}\"; filename*=UTF-8''{quote(filename, safe='')}"


def out_base(path):
    """--out as given, minus an extension we write ourselves. Other dots belong to the name."""
    p = Path(path)
    return p.with_suffix("") if p.suffix.lower() in OURS else p


def with_ext(base, ext):
    """Add ext after the whole name: with_suffix would turn owl.v3 into owl.png."""
    base = Path(base)
    return base.with_name(base.name + ext)
