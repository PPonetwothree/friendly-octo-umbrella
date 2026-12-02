import pytest

from fraulice.data.schema import PAYSIM_SCHEMA, SchemaError, check_columns, load_paysim_csv

HEADER = ",".join(PAYSIM_SCHEMA)
ROW = "1,PAYMENT,9839.64,C1231006815,170136.0,160296.36,M1979787155,0.0,0.0,0,0"


def write(tmp_path, header, row=ROW):
    p = tmp_path / "x.csv"
    p.write_text(header + "\n" + row + "\n")
    return p


def test_loads_valid_file_with_declared_types(tmp_path):
    df = load_paysim_csv(write(tmp_path, HEADER))
    assert df.height == 1
    assert dict(df.schema) == PAYSIM_SCHEMA


def test_missing_column_rejected(tmp_path):
    header = HEADER.replace(",isFlaggedFraud", "")
    row = ROW.rsplit(",", 1)[0]
    with pytest.raises(SchemaError, match="Missing"):
        load_paysim_csv(write(tmp_path, header, row))


def test_misspelled_column_rejected(tmp_path):
    # The real file spells it "oldbalanceOrg"; a "corrected" spelling must not slip through.
    with pytest.raises(SchemaError):
        load_paysim_csv(write(tmp_path, HEADER.replace("oldbalanceOrg", "oldbalanceOrig")))


def test_extra_column_rejected():
    with pytest.raises(SchemaError, match="Unexpected"):
        check_columns(list(PAYSIM_SCHEMA) + ["extra"], list(PAYSIM_SCHEMA))


def test_reordered_columns_rejected():
    cols = list(PAYSIM_SCHEMA)
    with pytest.raises(SchemaError, match="order"):
        check_columns(cols[::-1], cols)


def test_wrong_type_rejected(tmp_path):
    with pytest.raises(SchemaError):
        load_paysim_csv(write(tmp_path, HEADER, ROW.replace("9839.64", "lots")))
