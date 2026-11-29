import pandas as pd

from src.data_cleaning import (
    standardize_country_names,
    remove_leading_missing_years
)
def test_standardize_country_names():
    """Verify country name corrections and preservation of the original data."""

    # Create a small dataset with inconsistent country names
    df = pd.DataFrame({
        "isocode": ["BHS", "COG", "FRA"],
        "country": [
            "Bahamas, The",
            "Congo, Republic of",
            "France"
        ]
    })

    # Preserve the original data for comparison
    original_df = df.copy()

    result = standardize_country_names(df)

    # Verify that country names are standardized correctly
    assert result["country"].tolist() == [
        "The Bahamas",
        "Republic of Congo",
        "France"
    ]

    # Verify that the function does not modify the input DataFrame
    pd.testing.assert_frame_equal(df, original_df)


def test_remove_leading_missing_years():

    data = pd.DataFrame({
        "country": [
            "France", "France", "France", "France",
            "Greece", "Greece", "Greece"
        ],
        "year": [
            1800, 1880, 1881, 1882,
            1800, 1900, 1901
        ],
        "d": [
            None, 80.0, None, 78.0,
            None, None, 100.0
        ],
        "rev": [
            None, None, None, 20.0,
            None, 30.0, None
        ]
    })

    result = remove_leading_missing_years(data)

    # France starts in 1880
    france_years = result.loc[
        result["country"] == "France", "year"
    ].tolist()

    assert france_years == [1880, 1881, 1882]

    # Greece starts in 1900
    greece_years = result.loc[
        result["country"] == "Greece", "year"
    ].tolist()

    assert greece_years == [1900, 1901]

    # Missing observations within the series are preserved
    france_1881 = result.loc[
        (result["country"] == "France")
        & (result["year"] == 1881)
    ]

    assert france_1881["d"].isna().all()
    assert france_1881["rev"].isna().all()


def test_remove_leading_missing_years_preserves_original():

    data = pd.DataFrame({
        "country": ["France", "France"],
        "year": [1800, 1880],
        "d": [None, 80.0]
    })

    original = data.copy(deep=True)

    remove_leading_missing_years(data)

    pd.testing.assert_frame_equal(data, original)