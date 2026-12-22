import json
import zipfile
from urllib.parse import unquote
from xml.dom import minidom

import numpy as np
import pytest
from PIL import Image

from layertone import cli, filaments, swatch
from layertone.filaments import load_library, pick, save_library
from layertone.names import disposition, out_base, safe_name, with_ext
from layertone.pipeline import auto_levels, bed_warning, export_3mf, fit, render
from layertone.suggest import stack_filaments

ODD = 'Tom & "Jerry" <3 \\1 \\g<9> owl \u2013 \u732b\x07'


def _ramp():
    return np.repeat(np.linspace(0, 1, 20)[None, :, None], 3, 2).repeat(20, 0)


def _check_xml(path):
    with zipfile.ZipFile(path) as z:
        for n in z.namelist():
            if n.endswith((".model", ".rels", ".xml")) or n == "Metadata/model_settings.config":
                minidom.parseString(z.read(n))
        return minidom.parseString(z.read("Metadata/model_settings.config"))


def test_odd_names_give_valid_xml_and_survive(tmp_path):
    export_3mf(tmp_path / "a.3mf", render(_ramp(), pick(["black", "jade_white"])), 0.2, ODD, ODD + ".stl")
    names = [m.getAttribute("value") for m in _check_xml(tmp_path / "a.3mf").getElementsByTagName("metadata")
             if m.getAttribute("key") == "name"]
    assert names and set(names) == {ODD.replace("\x07", "") + ".stl"}


def test_odd_filament_names_in_a_spool_change(tmp_path):
    lib = {k: {"name": f"{ODD} {k}", "hex": h, "td": 2.0, "slot": 1 + i % 4}
           for i, (k, h) in enumerate(dict(a="#000000", b="#FF0000", c="#00FF00", d="#0000FF", e="#FFFFFF").items())}
    save_library(lib)
    res = render(_ramp(), pick(list(lib)), swaps=[5, 7, 9, 12])
    export_3mf(tmp_path / "a.3mf", res, 0.2, "x", "x.stl")
    _check_xml(tmp_path / "a.3mf")


def test_safe_names():
    assert safe_name("/etc/cat: dog?") == "_etc_cat_ dog_"
    assert safe_name("..") == safe_name("\x00") == "layertone"
    assert safe_name("con") == "_con" and safe_name("owl \u2013 \u732b") == "owl \u2013 \u732b"
    assert len(safe_name("\u732b" * 300).encode()) <= 180
    h = disposition("owl \u2013 \u732b.3mf")
    h.encode("latin-1")
    assert unquote(h.split("UTF-8''")[1]) == "owl \u2013 \u732b.3mf"


def test_dots_in_names_are_not_extensions(tmp_path):
    assert out_base("a/wedding_1.5mm").name == "wedding_1.5mm" and out_base("a/b.3mf").name == "b"
    assert with_ext("a/owl.v3", ".3mf").name == "owl.v3.3mf"
    img = Image.fromarray((_ramp() * 255).astype(np.uint8))
    img.save(tmp_path / "owl.png")
    img.save(tmp_path / "owl.v3.png")
    before = (tmp_path / "owl.png").read_bytes()
    cli.main([str(tmp_path / "owl.v3.png"), "--width", "10"])
    assert (tmp_path / "owl.png").read_bytes() == before
    assert (tmp_path / "owl.v3_layertone.3mf").exists() and not (tmp_path / "owl.3mf").exists()


def test_wall_title_stays_in_its_folder(tmp_path):
    from layertone.wall import wall_zip
    res = render(_ramp(), pick(["black", "jade_white"]), backing=3.0)
    title = str(tmp_path / "out" / "x")
    (tmp_path / "out").mkdir()
    assert wall_zip(res, 0.2, 1, 1, "none", title)[:2] == b"PK"
    assert not list((tmp_path / "out").iterdir())


def test_auto_levels_keeps_hue():
    a = np.full((40, 40, 3), 255, np.uint8)
    a[10:30, 10:30] = (200, 30, 30)
    img = Image.fromarray(a)
    r, g, b = auto_levels(img).getpixel((20, 20))
    assert r > 150 and g == b < 20
    assert np.allclose(fit(img, 8, 0.2, levels=False)[20, 20] * 255, (200, 30, 30), atol=1)
    grey = Image.fromarray(np.linspace(60, 180, 1600).reshape(40, 40).astype(np.uint8)).convert("RGB")
    out = np.asarray(auto_levels(grey))
    assert out.min() == 0 and out.max() == 255          # still a full stretch
    flat = Image.new("RGB", (9, 9), (90, 90, 90))
    assert auto_levels(flat).getpixel((0, 0)) == (90, 90, 90)


def test_bed_warning_and_the_width_that_fits():
    assert bed_warning(256, 200) is None
    for w, h, f in [(290.6, 207, 20), (100, 1200, 0), (250, 375, 10)]:
        fit_w = bed_warning(w, h, f)["fit_width"]
        k = fit_w / (w - 2 * f)
        assert bed_warning(fit_w + 2 * f, (h - 2 * f) * k + 2 * f, f) is None and k > 0.1 * 250 / max(w, h)


def test_your_filaments_live_outside_the_package():
    bundled = filaments.BUNDLED.read_bytes()
    swatch.main(["--matched", "20", "--filament", "jade_white"])
    td = load_library()["jade_white"].td
    assert td != json.loads(bundled)["jade_white"]["td"]
    assert filaments.library_path().exists() and filaments.BUNDLED.read_bytes() == bundled
    with pytest.raises(SystemExit):
        swatch.main(["--matched", "0", "--filament", "jade_white"])
    assert load_library()["jade_white"].td == td


def test_a_project_can_bring_its_own_filament():
    f = stack_filaments(["black", "mine"], {"mine": {"name": "Mine", "hex": "#123456", "td": 1.5}})[1]
    assert f.hex == "#123456" and f.slot in (1, 2, 3, 4)
