import pytest

from fraulice.data.download import IntegrityError, register_or_verify


def test_registers_then_verifies(tmp_path):
    f, m = tmp_path / "raw.csv", tmp_path / "manifest.json"
    f.write_text("a,b\n1,2\n")
    h1 = register_or_verify(f, m)
    assert register_or_verify(f, m) == h1


def test_modified_file_fails(tmp_path):
    f, m = tmp_path / "raw.csv", tmp_path / "manifest.json"
    f.write_text("a,b\n1,2\n")
    register_or_verify(f, m)
    f.write_text("a,b\n1,3\n")
    with pytest.raises(IntegrityError):
        register_or_verify(f, m)


def test_missing_file_fails(tmp_path):
    with pytest.raises(FileNotFoundError):
        register_or_verify(tmp_path / "nope.csv", tmp_path / "m.json")
