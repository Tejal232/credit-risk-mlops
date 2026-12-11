"""DVC-adjacent glue must stay cheap and deterministic: manifest + diff."""
from creditrisk.versioning import checksum_manifest, manifest_diff


def test_manifest_sorts_paths_and_flags_add_remove_modify(tmp_path) -> None:
    (tmp_path / "b.csv").write_text("two")
    (tmp_path / "a.csv").write_text("one")
    (tmp_path / "notes.md").write_text("ignored")  # non-data suffix
    m1 = checksum_manifest(tmp_path)
    assert list(m1) == ["a.csv", "b.csv"]
    assert set(m1.keys()).isdisjoint({"notes.md"})

    (tmp_path / "a.csv").write_text("changed")
    (tmp_path / "c.parquet").write_bytes(b"x")
    (tmp_path / "b.csv").unlink()
    m2 = checksum_manifest(tmp_path)
    diff = manifest_diff(m1, m2)
    assert diff == {"added": ["c.parquet"], "removed": ["b.csv"], "modified": ["a.csv"]}
