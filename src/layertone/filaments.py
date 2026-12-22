"""Filament library: colour, transmission distance (TD) and AMS slot."""
from dataclasses import dataclass
import json
import os
import sys
from pathlib import Path

BUNDLED = Path(__file__).with_name("filaments.json")      # the starting list, replaced by every upgrade


def library_path():
    """Your own filament list, outside the package so an upgrade can't reset it.
    $LAYERTONE_FILAMENTS picks another file."""
    if os.environ.get("LAYERTONE_FILAMENTS"):
        return Path(os.environ["LAYERTONE_FILAMENTS"])
    if sys.platform == "win32":
        base = Path(os.environ.get("APPDATA") or Path.home() / "AppData" / "Roaming")
    elif sys.platform == "darwin":
        base = Path.home() / "Library" / "Application Support"
    else:
        base = Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config")
    return base / "layertone" / "filaments.json"


@dataclass(frozen=True)
class Filament:
    key: str
    name: str
    hex: str
    td: float           # mm, HueForge-style transmission distance
    slot: int           # AMS lite slot in the printer template (1-4)

    @property
    def rgb(self):
        h = self.hex.lstrip("#")
        return tuple(int(h[i:i + 2], 16) / 255 for i in (0, 2, 4))


def load_library(path=None):
    """Your list, or the bundled one until you save a change."""
    path = Path(path) if path else library_path()
    data = json.loads((path if path.exists() else BUNDLED).read_text(encoding="utf-8"))
    return {k: Filament(key=k, **v) for k, v in data.items()}


def save_library(entries, path=None):
    """Check and write the whole library. entries: key -> {name, hex, td, slot}."""
    clean = {}
    for k, v in entries.items():
        k = "".join(c for c in k.lower().replace(" ", "_") if c.isalnum() or c == "_")
        h = str(v["hex"]).strip()
        if not k or len(h) != 7 or h[0] != "#" or any(c not in "0123456789abcdefABCDEF" for c in h[1:]):
            raise ValueError(f"bad filament {k!r}: colour must look like #RRGGBB")
        td, slot = float(v["td"]), int(v["slot"])
        if not (0.05 <= td <= 50) or not (1 <= slot <= 4):
            raise ValueError(f"{v['name']}: TD must be 0.05-50 mm and slot 1-4")
        clean[k] = {"name": str(v["name"]).strip() or k, "hex": h.upper(), "td": td, "slot": slot}
    if not clean:
        raise ValueError("keep at least one filament")
    path = Path(path) if path else library_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")        # whole file or nothing, even if the PC stops here
    tmp.write_text("{\n" + ",\n".join(f'  {json.dumps(k)}: {json.dumps(v)}' for k, v in clean.items()) + "\n}\n",
                   encoding="utf-8")
    os.replace(tmp, path)
    return load_library(path)


def pick(keys, library=None):
    """Filaments by key from your list. Filaments given as such pass through."""
    lib = library or load_library()
    missing = [k for k in keys if not isinstance(k, Filament) and k not in lib]
    if missing:
        raise SystemExit(f"unknown filament(s) {missing}; known: {sorted(lib)}")
    return [k if isinstance(k, Filament) else lib[k] for k in keys]
