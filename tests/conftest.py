import pytest


@pytest.fixture(autouse=True)
def bundled_filaments(tmp_path, monkeypatch):
    """Tests use the bundled filament list and never touch the user's own."""
    monkeypatch.setenv("LAYERTONE_FILAMENTS", str(tmp_path / "config" / "filaments.json"))
