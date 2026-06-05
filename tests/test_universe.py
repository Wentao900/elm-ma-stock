"""V3: universe loader + sector caps."""
from __future__ import annotations

from pathlib import Path

from src.data.universe import (
    get_cap, load_universe, name_map, sector_caps, sector_map,
)


UNI_PATH = Path(__file__).resolve().parents[1] / "configs" / "universe.yaml"


def test_load_universe_returns_unique_symbols():
    rows = load_universe(UNI_PATH)
    assert len(rows) > 0
    assert len(rows) == len({r.symbol for r in rows})
    # every row has a non-empty sector
    assert all(r.sector for r in rows)


def test_sector_and_name_maps_cover_all():
    rows = load_universe(UNI_PATH)
    sm, nm = sector_map(rows), name_map(rows)
    for r in rows:
        assert sm[r.symbol] == r.sector
        assert nm[r.symbol] == r.name


def test_sector_caps_default_present():
    caps = sector_caps(UNI_PATH)
    assert "default" in caps
    assert 0.0 < caps["default"] <= 1.0
    # unknown sector returns default
    assert get_cap(caps, "this_does_not_exist") == caps["default"]


def test_active_sectors_subset():
    rows = load_universe({
        "sectors": {
            "a": [{"symbol": "001", "name": "x"}],
            "b": [{"symbol": "002", "name": "y"}],
        },
        "active_sectors": ["a"],
    })
    assert len(rows) == 1
    assert rows[0].symbol == "001"
