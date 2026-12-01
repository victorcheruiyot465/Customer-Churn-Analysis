from src.data import make_churn_data


def test_generated_data_schema_and_target():
    frame = make_churn_data(n=300, seed=7)
    assert len(frame) == 300
    assert "churn" in frame.columns
    assert set(frame["churn"].unique()).issubset({0, 1})
    assert frame.isna().sum().sum() == 0
