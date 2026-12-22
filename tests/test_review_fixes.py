import json
import threading
import urllib.error
import urllib.request
import zipfile
from http.server import ThreadingHTTPServer

import numpy as np
import pytest
from PIL import Image

from layertone import cli, plan as planner, server, swatch
from layertone.filaments import Filament, pick
from layertone.pipeline import open_image, render
from layertone.plan import Plan, best_plan, limit_relief
from layertone.threemf import TEMPLATE, purge_volume


def _fil(name, hexa, td=2.0):
    return Filament(name.lower().replace(" ", "_"), name, hexa, td, 1)


def _picture():
    y, x = np.mgrid[0:60, 0:80]
    return np.stack([x / 79, y / 59, (x + y) / 138], -1)


STACK = [_fil(*f) for f in [("K", "#161616", 0.6), ("B", "#054795", 1.4), ("P", "#B0207A"), ("R", "#C12E1F"),
                            ("G", "#3A8F4A"), ("W", "#FFFFFF", 3.0)]]


def test_purge_matches_bambu_studio():
    with zipfile.ZipFile(TEMPLATE) as z:
        d = json.loads(z.read("Metadata/project_settings.config"))
    fils = [_fil(n.split(" @")[0], h) for n, h in zip(d["filament_settings_id"], d["filament_colour"])]
    want = np.array(d["flush_volumes_matrix"], float).reshape(4, 4)
    for i in range(4):
        for j in range(4):
            assert i == j or abs(purge_volume(fils[i], fils[j]) - want[i, j]) <= 2
    assert purge_volume(_fil("Bambu PLA Basic Black", "#000000"), _fil("eSUN White", "#FFFFFF")) > 500


def test_search_finds_the_best_layout(monkeypatch):
    rgb = _picture()
    monkeypatch.setattr(planner, "SEARCH_ALL", 10 ** 9)
    everything = best_plan(rgb, STACK, 5, 18)[1]
    monkeypatch.setattr(planner, "SEARCH_ALL", 0)
    assert best_plan(rgb, STACK, 5, 18)[1] <= everything + 0.02


def test_slope_is_the_same_at_every_pixel_size():
    plan = Plan(pick(["black", "jade_white"]), [5], 5, 25, 0.2, 0.08)
    for px in (0.05, 0.1, 0.2, 0.3125):
        m = round(12 / px)
        n = np.full((5, m), 5)
        n[:, m // 2:] = 25
        z = plan.z_top(limit_relief(n, plan, px, 1.0)[2])
        i = np.flatnonzero((z > z.min() + 0.36) & (z < z.max() - 1e-6))
        assert 0.9 < (z[i[-1]] - z[i[0]]) / ((i[-1] - i[0]) * px) < 1.1


def test_colour_error_counts_tame_spikes():
    rgb = np.zeros((40, 40, 3))
    rgb[:, ::4] = 1.0
    fils = pick(["black", "jade_white"])
    assert render(rgb, fils, 5, 25, px=0.2).error > render(rgb, fils, 5, 25, px=0.2, slope=0).error + 1


def test_thin_layers_can_reach_past_the_top():
    p = Plan(pick(["black", "jade_white"]), [12], 5, 17, 0.2, 0.08, thin=8)
    assert p.thin_range()[1] == round(float(p.z_top(17)), 2)


def test_16_bit_png(tmp_path):
    Image.fromarray(np.tile(np.linspace(0, 65535, 100), (10, 1)).astype(np.uint16)).save(tmp_path / "a.png")
    a = np.asarray(open_image(tmp_path / "a.png"))
    assert a[0, 0, 0] == 0 and a[0, -1, 0] == 255 and 120 < a[0, 50, 0] < 135


@pytest.mark.parametrize("args", [["--px", "0"], ["--width", "0"], ["--base-layers", "0"], ["--wall", "banana"],
                                  ["--wall", "0x2"]])
def test_bad_values_give_a_message(tmp_path, args):
    Image.new("RGB", (20, 20), "red").save(tmp_path / "a.png")
    with pytest.raises(SystemExit):
        cli.main([str(tmp_path / "a.png"), "--width", "10", *args])


def test_missing_file_and_bar_0_give_a_message(tmp_path):
    with pytest.raises(SystemExit, match="layertone: "):
        cli.main([str(tmp_path / "none.png")])
    with pytest.raises(SystemExit):
        swatch.main(["--matched", "0"])


def _q(**kw):
    server.IMAGES["t"] = Image.fromarray((_picture() * 255).astype(np.uint8))
    return {"image": "t", "stack": ["bambu_black", "jade_white"], "width": 40, "base_layers": 5, "max_layers": 17,
            "title": "x", **kw}


def test_unowned_filaments_in_walls_and_cards(tmp_path):
    extra = {"mine": {"name": "Mine", "hex": "#101010", "td": 0.5}}
    q = _q(stack=["mine", "jade_white"], extra=extra)
    assert server.export({**q, "wall": "2x1", "join": "magnets"})[0][:2] == b"PK"
    assert server.card_preview({**q, "card": True, "card_lines": "Hi"})["card"]
    assert server.export(_q(card=True, card_lines="Hi", card_copies=1))[0][:2] == b"PK"


def test_export_uses_the_swaps_on_the_page(tmp_path):
    data, _ = server.export(_q(shown_swaps=[9]))
    (tmp_path / "a.3mf").write_bytes(data)
    with zipfile.ZipFile(tmp_path / "a.3mf") as z:
        assert f'top_z="{0.2 + 9 * 0.08:.2f}"' in z.read("Metadata/custom_gcode_per_layer.xml").decode()


def test_other_web_pages_cannot_post():
    srv = ThreadingHTTPServer(("127.0.0.1", 0), server.Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    here = f"127.0.0.1:{srv.server_port}"

    def post(**headers):
        r = urllib.request.Request(f"http://{here}/api/preview", b"{}", headers)
        try:
            urllib.request.urlopen(r)
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read())["error"]
    try:
        assert post(Origin="https://evil.example")[0] == 403
        assert post(Origin="null")[0] == 403
        assert post(Host="evil.example", Origin="http://evil.example")[0] == 403
        assert post(Origin=f"http://{here}") == (400, "Missing setting 'image'")
        assert post()[0] == 400                                     # scripts send no Origin
    finally:
        srv.shutdown()
        srv.server_close()
    assert server._same_site("pc.local:8765", "http://pc.local:8765")
    assert server._same_site("[::1]:8765", "http://[::1]:8765")
