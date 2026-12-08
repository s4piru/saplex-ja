"""The folders of the debug recordings and their deletion (`saplex.serve.recordings`)."""

from saplex.serve import recordings

NOW = 1796760000.0  # 2026-12-08 20:00:00 UTC


def test_the_folder_of_a_conversation_names_when_it_began_and_its_seed():
    name = recordings.folder(NOW, 7)
    assert name == "20261208T200000Z-7" and recordings.began(name) == NOW


def test_a_conversation_is_deleted_14_days_after_it_began_and_no_sooner(tmp_path):
    day = 86400
    for age, seed in ((15 * day, 1), (14 * day + 1, 2), (14 * day, 3), (0, 4)):
        kept = tmp_path / recordings.folder(NOW - age, seed)
        kept.mkdir()
        (kept / "stereo.wav").touch()
    assert recordings.prune(tmp_path, NOW) == ["20261123T200000Z-1", "20261124T195959Z-2"]
    assert sorted(path.name for path in tmp_path.iterdir()) == ["20261124T200000Z-3", "20261208T200000Z-4"]
    assert recordings.prune(tmp_path, NOW) == []
