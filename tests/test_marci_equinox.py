import pytest

from exodecoder.artifacts import write_json
from exodecoder.marci_archive import Archive, OUTPUT_RESERVE
from exodecoder.marci_equinox import BASELINE, analyse, baseline_snapshot, equinox_slots, old_pool, selection
from exodecoder.marci_survey import fetch


def catalog_row(name, year, longitude):
    return {"product": name, "mars_year": year, "solar_longitude_deg": longitude}


def test_equinox_seam_edges_order_old_products_and_duplicate_sols():
    rows = [
        catalog_row("outside_west", 27, 344.99),
        catalog_row("outside_east", 27, 15.01),
        catalog_row("old", 27, 0),
        catalog_row("a", 28, 359.5), catalog_row("b", 28, 0.5),
        catalog_row("again_same_sol", 29, 0.3),
        catalog_row("edge_west", 29, 345), catalog_row("edge_east", 30, 15),
        catalog_row("edge_165", 28, 165), catalog_row("edge_195", 29, 195),
        catalog_row("outside_195", 28, 195.01),
    ]

    def lookup(name):
        assert name not in {"outside_west", "outside_east", "outside_195", "old"}
        start = {"a": "2", "b": "1", "again_same_sol": "1"}.get(name, name)
        return {"lidvid": name, "start_utc": start, "stop_utc": start + "T"}

    slots = equinox_slots(rows[::-1] + [rows[-2]], {"old"}, lookup)
    assert [(row["position"], row["product"]) for row in slots] == list(enumerate(
        ("b", "edge_165", "edge_west", "edge_195", "edge_east", "a"), 17
    ))


def test_equinox_at_most_six_per_window_with_years_before_second_candidates():
    rows = [catalog_row(f"m{year}_{center}_{which}", year, center + which)
            for center in (0, 180) for year in (28, 29, 30, 31)
            for which in (1, 2, 3)]

    def lookup(name):
        return {"lidvid": name, "start_utc": name, "stop_utc": name + "T"}

    slots = equinox_slots(rows, set(), lookup)
    assert [row["season_center_deg"] for row in slots] == [0, 180] * 6
    assert [row["mars_year"] for row in slots[::2]] == [28, 29, 30, 31, 28, 29]
    assert [row["product"] for row in slots[::2]][-2:] == ["m28_0_2", "m29_0_2"]


def test_combined_selection_uses_all_positions_and_cross_series_orbits():
    candidates = [
        {"position": position, "lidvid": str(position), "status": "eligible", "source_orbits": orbits}
        for position, orbits in [(9, [1, 2]), (13, [3]), (17, [1]), (18, [2]), (19, [4]), (20, [5])]
    ]
    assert selection(candidates[:-1])["roles"] == {"training": ["13", "17", "18"], "control": "19"}
    final = selection(candidates)
    assert final["roles"] == {"training": ["9", "13", "19"], "control": "20"}
    assert final["selected_mosaics"][-1]["role"] == "control"
    assert final["orbit_conflicts"] == [
        {"positions": [9, 17], "orbits": [1]}, {"positions": [9, 18], "orbits": [2]},
    ]
    assert selection(candidates[:4])["decision"] == "overlapping_orbits"
    assert selection(candidates[:3])["decision"] == "insufficient_eligible"


def test_incomplete_download_never_seals_the_choice(tmp_path):
    plan_sha = write_json(tmp_path / "plan.json", {"slots": [{"position": 17}, {"position": 18}]})
    write_json(tmp_path / "plan-receipt.json", {"sha256": plan_sha})
    with pytest.raises(ValueError, match="no complete receipt"):
        analyse(tmp_path)
    write_json(tmp_path / "download.json", {"rows": [{"position": 17}]})
    with pytest.raises(ValueError, match="not classified every planned position"):
        analyse(tmp_path)
    assert not (tmp_path / "close-receipt.json").exists()


def test_unknown_size_and_budget_stop_are_recorded_without_requests(tmp_path):
    def opener(*args, **kwargs):
        pytest.fail("the known TIFF exceeds the cap and the other size is unknown")

    archive = Archive(tmp_path, limit=OUTPUT_RESERVE + 20, opener=opener)
    plan = {"slots": [
        {"position": 17, "tiff": {"bytes": None, "path": "a.tiff"}},
        {"position": 18, "tiff": {"bytes": OUTPUT_RESERVE + 100, "path": "b.tiff"}},
    ]}
    result = fetch(tmp_path, archive, plan, "frozen")
    assert result["rows"] == [{"position": 17, "reason": "unknown_tiff_size"},
                              {"position": 18, "reason": "transfer budget exhausted"}]
    assert result["charged_bytes"] == 0


def test_original_survey_fingerprints_and_eligible_orbits_when_available():
    if not (BASELINE / "result/replay.json").is_file():
        pytest.skip("local baseline MARCI survey unavailable")
    plan, result, fingerprints = baseline_snapshot(BASELINE)
    candidates = old_pool(BASELINE, plan, result)
    assert [row["position"] for row in candidates] == list(range(1, 17))
    assert [row["position"] for row in candidates if row["status"] == "eligible"] == [9, 13]
    assert fingerprints["plan.json"] == result["plan_sha256"]
