import pandas as pd
import pytest

from src.data_availability import INDICATOR_NAMES

from src.input_validation import validate_indicators

from src.economic_analysis import (
    rank_countries_by_year,
    rank_countries_by_period,
    calculate_descriptive_statistics,
    find_historical_extremes,
    calculate_correlation
)

import numpy as np

from src.economic_analysis import calculate_period_statistics

@pytest.fixture
def sample_data():
    """Create a controlled dataset for testing economic rankings."""

    return pd.DataFrame({
        "country": [
            "France", "Greece", "Germany", "Italy", "Spain", "Portugal",
            "France", "Greece", "Germany", "Italy", "Spain", "Portugal"
        ],
        "year": [2010] * 6 + [2011] * 6,
        "d": [
            100.0, 160.0, 80.0, 120.0, 60.0, None,
            105.0, 165.0, 82.0, 125.0, 65.0, 90.0
        ],
        "rev": [
            50.0, 40.0, 45.0, 48.0, 42.0, 38.0,
            51.0, 41.0, 46.0, 49.0, 43.0, 39.0
        ],
        "rgc": [
            2.0, -4.0, 3.0, 1.0, -2.0, 0.0,
            2.5, -3.0, 3.5, 1.5, -1.0, 0.5
        ],
        "GG_debt": [1, 1, 1, 0, 1, 1] * 2,
        "GG_budg": [1, 1, 0, 1, 1, 1] * 2
    })


@pytest.fixture
def economic_sample_data():
    """Controlled economic dataset for testing statistics and extremes."""

    return pd.DataFrame({
        "country": [
            "France", "France", "France",
            "Greece", "Greece", "Greece",
            "Italy", "Italy", "Italy"
        ],
        "year": [
            2020, 2021, 2022,
            2020, 2021, 2022,
            2020, 2021, 2022
        ],
        "d": [
            100.0, 110.0, 120.0,
            150.0, 160.0, 170.0,
            100.0, 110.0, None
        ],
        "rgc": [
            -5.0, 3.0, 2.0,
            -8.0, 5.0, 4.0,
            -6.0, 4.0, 3.0
        ],
        "rev": [
            50.0, 52.0, 54.0,
            40.0, 42.0, 44.0,
            45.0, 46.0, 47.0
        ],
        "GG_debt": [
            1, 1, 1,
            1, 1, 1,
            0, 0, 0
        ],
        "GG_budg": [
            1, 1, 1,
            1, 1, 1,
            0, 0, 0
        ]
    })

def test_ranking_highest_values(sample_data):
    """Highest debt ratios should appear first."""

    result = rank_countries_by_year(
        sample_data,
        indicator="d",
        year=2010,
        top_n=3
    )

    assert result["Country"].tolist() == [
    "Greece", "Italy", "France"
]


def test_ranking_lowest_values(sample_data):
    """Ascending rankings should return the lowest values first."""

    result = rank_countries_by_year(
        sample_data,
        indicator="rgc",
        year=2010,
        top_n=3,
        ascending=True
    )

    assert result["Country"].tolist() == [
        "Greece", "Spain", "Portugal"
    ]


def test_top_n(sample_data):
    """The result should contain the requested number of countries."""

    result = rank_countries_by_year(
        sample_data,
        indicator="rgc",
        year=2010,
        top_n=4
    )

    assert len(result) == 4


def test_top_n_exceeds_available_countries(sample_data):
    """A large top_n should return all eligible countries."""

    result = rank_countries_by_year(
        sample_data,
        indicator="d",
        year=2010,
        top_n=20
    )

    assert len(result) == 5


def test_original_index_replaced(sample_data):
    """The index should contain sequential ranking positions."""

    result = rank_countries_by_year(
        sample_data,
        indicator="d",
        year=2010,
        top_n=3
    )

    assert result.index.tolist() == [1, 2, 3]
    assert result.index.name == "Rank"


def test_year_filter(sample_data):
    """Only observations from the requested year should be used."""

    result = rank_countries_by_year(
        sample_data,
        indicator="d",
        year=2011,
        top_n=1
    )

    assert result["Country"].iloc[0] == "Greece"
    assert result.attrs["year"] == 2011


def test_year_not_in_columns(sample_data):
    """The output table should not contain a year column."""

    result = rank_countries_by_year(
        sample_data,
        indicator="d",
        year=2010
    )

    assert "year" not in result.columns


def test_missing_values_excluded(sample_data):
    """Countries with missing indicator values should be excluded."""

    result = rank_countries_by_year(
        sample_data,
        indicator="d",
        year=2010,
        top_n=10,
        government_coverage=None
    )

    assert "Portugal" not in result["Country"].tolist()


def test_general_government_coverage(sample_data):
    """General government rankings should exclude central government data."""

    result = rank_countries_by_year(
        sample_data,
        indicator="d",
        year=2010,
        top_n=10,
        government_coverage="General"
    )

    assert "Italy" not in result["Country"].tolist()


def test_central_government_coverage(sample_data):
    """Central government rankings should include only central government observations."""

    result = rank_countries_by_year(
        sample_data,
        indicator="d",
        year=2010,
        top_n=10,
        government_coverage="Central"
    )

    assert result["Country"].tolist() == ["Italy"]


def test_budget_coverage_mapping(sample_data):
    """Revenue should use GG_budg rather than GG_debt."""

    result = rank_countries_by_year(
        sample_data,
        indicator="rev",
        year=2010,
        top_n=10,
        government_coverage="General"
    )

    assert "Germany" not in result["Country"].tolist()
    assert "Italy" in result["Country"].tolist()


def test_non_fiscal_indicator_ignores_coverage(sample_data):
    """GDP growth rankings should not depend on government coverage."""

    result = rank_countries_by_year(
        sample_data,
        indicator="rgc",
        year=2010,
        top_n=10
    )

    assert len(result) == 6


def test_average_calculated_before_ranking(sample_data):
    """The average must include every eligible country, not only the top N."""

    result = rank_countries_by_year(
        sample_data,
        indicator="d",
        year=2010,
        top_n=2,
        government_coverage="General"
    )

    # Eligible countries: France, Greece, Germany, Spain
    # Debt ratios: 100, 160, 80, 60
    # Average: 100

    assert result.attrs["average"] == pytest.approx(100.0)


def test_country_count(sample_data):
    """The country count should reflect eligible observations."""

    result = rank_countries_by_year(
        sample_data,
        indicator="d",
        year=2010,
        government_coverage="General"
    )

    assert result.attrs["country_count"] == 4


def test_percentage_difference(sample_data):
    """Relative differences should be calculated using the eligible mean."""

    result = rank_countries_by_year(
        sample_data,
        indicator="d",
        year=2010,
        top_n=2
    )

    # Mean debt = 100
    # Greece debt = 160
    # Relative difference = +60%

    assert result.iloc[0]["Difference from average (%)"] == pytest.approx(
    (160 - 104) / 104 * 100
)

def test_negative_average(sample_data):
    """Signed relative differences should work with negative means."""

    result = rank_countries_by_year(
        sample_data,
        indicator="rgc",
        year=2010,
        top_n=1,
        ascending=True
    )

    # GDP growth mean = 0
    # Percentage difference is undefined when the mean is zero

    assert pd.isna(result.iloc[0]["Difference from average (%)"])


def test_zero_average(sample_data):
    """A zero reference mean should produce NaN rather than division by zero."""

    result = rank_countries_by_year(
        sample_data,
        indicator="rgc",
        year=2010
    )

    assert result["Difference from average (%)"].isna().all()


def test_descriptive_indicator_name(sample_data):
    """The original indicator code should be replaced with its descriptive name."""

    result = rank_countries_by_year(
        sample_data,
        indicator="d",
        year=2010
    )

    assert INDICATOR_NAMES["d"] in result.columns
    assert "d" not in result.columns


def test_title_metadata(sample_data):
    """The ranking should contain an automatically generated title."""

    result = rank_countries_by_year(
        sample_data,
        indicator="d",
        year=2010,
        top_n=3
    )

    assert "2010" in result.attrs["title"]
    assert INDICATOR_NAMES["d"] in result.attrs["title"]
    assert "Highest" in result.attrs["title"]


def test_ascending_title(sample_data):
    """Ascending rankings should be labelled as lowest values."""

    result = rank_countries_by_year(
        sample_data,
        indicator="rgc",
        year=2010,
        ascending=True
    )

    assert "Lowest" in result.attrs["title"]


def test_original_dataframe_unchanged(sample_data):
    """Ranking should not modify the original dataset."""

    original = sample_data.copy(deep=True)

    rank_countries_by_year(
        sample_data,
        indicator="d",
        year=2010
    )

    pd.testing.assert_frame_equal(sample_data, original)


def test_empty_year(sample_data):
    """A year with no observations should return an empty ranking."""

    result = rank_countries_by_year(
        sample_data,
        indicator="d",
        year=1990
    )

    assert result.empty
    assert result.attrs["country_count"] == 0
    assert pd.isna(result.attrs["average"])
def test_negative_average():

    data = pd.DataFrame({
        "country": ["France", "Greece", "Germany"],
        "year": [2020, 2020, 2020],
        "rgc": [-2.0, -6.0, -4.0]
    })

    result = rank_countries_by_year(
        data=data,
        indicator="rgc",
        year=2020,
        top_n=3,
        ascending=True
    )

    # Average growth = -4%
    assert result.attrs["average"] == pytest.approx(-4.0)

    # Greece: (-6 - (-4)) / abs(-4) * 100 = -50%
    assert result.iloc[0]["Difference from average (%)"] == pytest.approx(-50.0)
def test_single_country_ranking(sample_data):

    result = rank_countries_by_year(
        sample_data,
        indicator="d",
        year=2010,
        top_n=1
    )

    assert len(result) == 1
    assert result.index.tolist() == [1]
    assert result["Country"].iloc[0] == "Greece"
def test_average_respects_government_coverage(sample_data):

    result = rank_countries_by_year(
        sample_data,
        indicator="d",
        year=2010,
        government_coverage="Central"
    )

    # Only Italy has central government debt coverage
    assert result.attrs["average"] == pytest.approx(120.0)
    assert result.attrs["country_count"] == 1
def test_period_ranking_ties():

    data = pd.DataFrame({
        "country": [
            "France", "France",
            "Greece", "Greece",
            "Italy", "Italy",
            "Spain", "Spain"
        ],
        "year": [2010, 2011] * 4,
        "d": [
            100.0, 120.0,
            150.0, 150.0,
            110.0, 110.0,
            70.0, 90.0
        ],
        "GG_debt": [1] * 8
    })

    result = rank_countries_by_period(
        data,
        indicator="d",
        start=2010,
        end=2011,
        top_n=2
    )

    assert result["Country"].tolist() == [
        "Greece", "France", "Italy"
    ]

    assert result.index.tolist() == [1, 2, 2]
def test_period_minimum_coverage():

    data = pd.DataFrame({
        "country": [
            "France", "France", "France", "France",
            "Greece", "Greece", "Greece", "Greece"
        ],
        "year": [
            2000, 2001, 2002, 2003,
            2000, 2001, 2002, 2003
        ],
        "d": [
            60.0, 65.0, 70.0, 75.0,
            100.0, 110.0, None, None
        ],
        "GG_debt": [1] * 8
    })

    result = rank_countries_by_period(
        data,
        indicator="d",
        start=2000,
        end=2003,
        min_coverage=0.75
    )

    # France has 100% coverage; Greece has 50%
    assert result["Country"].tolist() == ["France"]
    assert result["Data Coverage"].iloc[0] == pytest.approx(1.0)

def test_descriptive_statistics_calculations(economic_sample_data):
    """Verify mean, median, minimum, maximum and standard deviation."""

    result = calculate_descriptive_statistics(
        data=economic_sample_data,
        countries="France",
        indicators="d",
        start=2020,
        end=2022
    )

    debt_name = INDICATOR_NAMES["d"]

    france = result.loc[(debt_name, "France")]

    assert france["Mean"] == pytest.approx(110.0)
    assert france["Median"] == pytest.approx(110.0)
    assert france["Minimum"] == pytest.approx(100.0)
    assert france["Maximum"] == pytest.approx(120.0)
    assert france["Std. Deviation"] == pytest.approx(8.1649658)

def test_descriptive_statistics_single_country(economic_sample_data):
    """A single country should support multiple indicators."""

    result = calculate_descriptive_statistics(
        data=economic_sample_data,
        countries="Greece",
        indicators=["d", "rgc"],
        start=2020,
        end=2022
    )

    assert len(result) == 2

    assert result.index.names == ["Indicator", "Country"]

    assert result.loc[
        (INDICATOR_NAMES["d"], "Greece"),
        "Mean"
    ] == pytest.approx(160.0)
def test_descriptive_statistics_multiple_countries(economic_sample_data):
    """The function should calculate statistics for multiple countries."""

    result = calculate_descriptive_statistics(
        data=economic_sample_data,
        countries=["France", "Greece"],
        indicators=["d", "rgc"],
        start=2020,
        end=2022
    )

    assert len(result) == 4

    assert result.index.names == ["Indicator", "Country"]

def test_descriptive_statistics_order(economic_sample_data):
    """Indicators and countries should follow the requested order."""

    result = calculate_descriptive_statistics(
        data=economic_sample_data,
        countries=["Greece", "France"],
        indicators=["rgc", "d"],
        start=2020,
        end=2022
    )

    expected_index = [
        (INDICATOR_NAMES["rgc"], "Greece"),
        (INDICATOR_NAMES["rgc"], "France"),
        (INDICATOR_NAMES["d"], "Greece"),
        (INDICATOR_NAMES["d"], "France")
    ]

    assert result.index.tolist() == expected_index

def test_descriptive_statistics_missing_values(economic_sample_data):
    """Missing observations should not count as available years."""

    result = calculate_descriptive_statistics(
        data=economic_sample_data,
        countries="Italy",
        indicators="d",
        start=2020,
        end=2022,
        government_coverage="Central"
    )

    italy = result.loc[(INDICATOR_NAMES["d"], "Italy")]

    assert italy["Mean"] == pytest.approx(105.0)
    assert italy["Data Coverage"] == pytest.approx(2 / 3)

def test_descriptive_statistics_general_coverage(economic_sample_data):
    """General government filtering should exclude central government data."""

    result = calculate_descriptive_statistics(
        data=economic_sample_data,
        countries=["France", "Greece", "Italy"],
        indicators="d",
        start=2020,
        end=2022,
        government_coverage="General"
    )

    countries = result.index.get_level_values("Country").tolist()

    assert "France" in countries
    assert "Greece" in countries
    assert "Italy" not in countries

def test_descriptive_statistics_nonfiscal_indicator(economic_sample_data):
    """GDP growth should not depend on government coverage."""

    result = calculate_descriptive_statistics(
        data=economic_sample_data,
        countries=["France", "Greece", "Italy"],
        indicators="rgc",
        start=2020,
        end=2022
    )

    assert len(result) == 3

    assert "Italy" in result.index.get_level_values("Country")

def test_descriptive_statistics_reject_single_year(economic_sample_data):
    """Descriptive statistics should require at least two calendar years."""

    with pytest.raises(ValueError):
        calculate_descriptive_statistics(
            data=economic_sample_data,
            countries="France",
            indicators="d",
            start=2020,
            end=2020
        )
def test_descriptive_statistics_invalid_period(economic_sample_data):
    """The starting year must precede the ending year."""

    with pytest.raises(ValueError):
        calculate_descriptive_statistics(
            data=economic_sample_data,
            countries="France",
            indicators="d",
            start=2022,
            end=2020
        )
def test_descriptive_statistics_invalid_indicator(economic_sample_data):
    """Unknown indicators should raise an error."""

    with pytest.raises(ValueError):
        calculate_descriptive_statistics(
            data=economic_sample_data,
            countries="France",
            indicators="unknown",
            start=2020,
            end=2022
        )
def test_descriptive_statistics_duplicates(economic_sample_data):
    """Duplicate country and year observations should be rejected."""

    duplicated_data = pd.concat(
        [economic_sample_data, economic_sample_data.iloc[[0]]],
        ignore_index=True
    )

    with pytest.raises(ValueError, match="Duplicate"):
        calculate_descriptive_statistics(
            data=duplicated_data,
            countries="France",
            indicators="d",
            start=2020,
            end=2022
        )
def test_descriptive_statistics_structure(economic_sample_data):
    """Verify the result's columns and metadata."""

    result = calculate_descriptive_statistics(
        data=economic_sample_data,
        countries="France",
        indicators="d",
        start=2020,
        end=2022
    )

    expected_columns = [
        "Mean",
        "Median",
        "Minimum",
        "Maximum",
        "Std. Deviation",
        "Data Coverage"
    ]

    assert result.columns.tolist() == expected_columns

    assert result.attrs["start"] == 2020
    assert result.attrs["end"] == 2022
    assert "2020 to 2022" in result.attrs["title"]
def test_descriptive_statistics_preserves_data(economic_sample_data):
    """The function must not modify the input DataFrame."""

    original = economic_sample_data.copy(deep=True)

    calculate_descriptive_statistics(
        data=economic_sample_data,
        countries=["France", "Greece"],
        indicators=["d", "rgc"],
        start=2020,
        end=2022
    )

    pd.testing.assert_frame_equal(economic_sample_data, original)


def test_historical_extremes_highest(economic_sample_data):
    """The highest debt observations should appear first."""

    result = find_historical_extremes(
        data=economic_sample_data,
        indicator="d",
        start=2020,
        end=2022,
        top_n=2
    )

    assert result["Country"].tolist() == ["Greece", "Greece"]
    assert result["Year"].tolist() == [2022, 2021]
    assert result.index.tolist() == [1, 2]
def test_historical_extremes_lowest(economic_sample_data):
    """Ascending rankings should return the lowest observations."""

    result = find_historical_extremes(
        data=economic_sample_data,
        indicator="rgc",
        start=2020,
        end=2022,
        top_n=2,
        ascending=True
    )

    assert result["Country"].tolist() == ["Greece", "Italy"]
    assert result["Year"].tolist() == [2020, 2020]
def test_historical_extremes_ties(economic_sample_data):
    """Equal observations should share a rank and remain included."""

    result = find_historical_extremes(
        data=economic_sample_data,
        indicator="d",
        start=2020,
        end=2022,
        top_n=5,
        government_coverage=None
    )

    assert result.index.tolist() == [1, 2, 3, 4, 5, 5]
def test_historical_extremes_general_coverage(economic_sample_data):
    """Central government observations should be excluded."""

    result = find_historical_extremes(
        data=economic_sample_data,
        indicator="d",
        start=2020,
        end=2022,
        top_n=20,
        government_coverage="General"
    )

    assert "Italy" not in result["Country"].tolist()
def test_historical_extremes_central_coverage(economic_sample_data):
    """Central government observations should be included when selected."""

    result = find_historical_extremes(
        data=economic_sample_data,
        indicator="d",
        start=2020,
        end=2022,
        top_n=10,
        government_coverage="Central"
    )

    assert set(result["Country"]) == {"Italy"}
    assert len(result) == 2
def test_historical_extremes_nonfiscal(economic_sample_data):
    """Nonfiscal indicators should ignore government coverage."""

    result = find_historical_extremes(
        data=economic_sample_data,
        indicator="rgc",
        start=2020,
        end=2022,
        top_n=20
    )

    assert len(result) == 9
    assert "Italy" in result["Country"].tolist()
def test_historical_extremes_period(economic_sample_data):
    """The result should contain only observations inside the period."""

    result = find_historical_extremes(
        data=economic_sample_data,
        indicator="d",
        start=2021,
        end=2022,
        top_n=20
    )

    assert result["Year"].between(2021, 2022).all()
    assert 2020 not in result["Year"].tolist()
def test_historical_extremes_invalid_period(economic_sample_data):
    """The starting year cannot exceed the ending year."""

    with pytest.raises(ValueError):
        find_historical_extremes(
            data=economic_sample_data,
            indicator="d",
            start=2022,
            end=2020
        )
@pytest.mark.parametrize("top_n", [0, -1, 2.5, True])
def test_historical_extremes_invalid_top_n(economic_sample_data, top_n):
    """top_n must be a positive integer."""

    with pytest.raises(ValueError):
        find_historical_extremes(
            data=economic_sample_data,
            indicator="d",
            start=2020,
            end=2022,
            top_n=top_n
        )
def test_historical_extremes_duplicates(economic_sample_data):
    """Duplicate country and year observations should be rejected."""

    duplicated_data = pd.concat(
        [economic_sample_data, economic_sample_data.iloc[[0]]],
        ignore_index=True
    )

    with pytest.raises(ValueError, match="Duplicate"):
        find_historical_extremes(
            data=duplicated_data,
            indicator="d",
            start=2020,
            end=2022
        )
def test_historical_extremes_indicator_name(economic_sample_data):
    """The output should use the descriptive indicator name."""

    result = find_historical_extremes(
        data=economic_sample_data,
        indicator="d",
        start=2020,
        end=2022
    )

    assert INDICATOR_NAMES["d"] in result.columns
    assert "d" not in result.columns
def test_historical_extremes_metadata(economic_sample_data):
    """The result should contain the correct metadata."""

    result = find_historical_extremes(
        data=economic_sample_data,
        indicator="d",
        start=2020,
        end=2022
    )

    assert result.attrs["indicator"] == "d"
    assert result.attrs["start"] == 2020
    assert result.attrs["end"] == 2022

    assert "Highest" in result.attrs["title"]
    assert "2020 to 2022" in result.attrs["title"]
def test_historical_extremes_preserves_data(economic_sample_data):
    """The function should not modify the original DataFrame."""

    original = economic_sample_data.copy(deep=True)

    find_historical_extremes(
        data=economic_sample_data,
        indicator="d",
        start=2020,
        end=2022
    )

    pd.testing.assert_frame_equal(economic_sample_data, original)
def test_descriptive_statistics_no_observations(economic_sample_data):
    """A period with no observations should return an empty result."""

    result = calculate_descriptive_statistics(
        data=economic_sample_data,
        countries="France",
        indicators="d",
        start=1990,
        end=1995
    )

    assert result.empty
def test_historical_extremes_no_observations(economic_sample_data):
    """A period with no valid observations should return an empty result."""

    result = find_historical_extremes(
        data=economic_sample_data,
        indicator="d",
        start=1990,
        end=1995
    )

    assert result.empty


# ==================================================
# Test 1: Perfect positive correlation
# ==================================================

def test_correlation_positive():
    """Verify that perfectly correlated indicators return 1."""

    data = pd.DataFrame({
        "year": [2000, 2001, 2002, 2003],
        "d": [10.0, 20.0, 30.0, 40.0],
        "rgc": [1.0, 2.0, 3.0, 4.0]
    })

    result = calculate_correlation(
        data,
        indicator_x="d",
        indicator_y="rgc"
    )

    assert result.iloc[0]["Pearson Correlation"] == pytest.approx(1.0)


# ==================================================
# Test 2: Perfect negative correlation
# ==================================================

def test_correlation_negative():
    """Verify that perfectly negatively correlated indicators return -1."""

    data = pd.DataFrame({
        "year": [2000, 2001, 2002, 2003],
        "d": [10.0, 20.0, 30.0, 40.0],
        "rgc": [4.0, 3.0, 2.0, 1.0]
    })

    result = calculate_correlation(
        data,
        indicator_x="d",
        indicator_y="rgc"
    )

    assert result.iloc[0]["Pearson Correlation"] == pytest.approx(-1.0)


# ==================================================
# Test 3: Missing observations
# ==================================================

def test_correlation_missing_values():
    """Verify that only complete observation pairs are used."""

    data = pd.DataFrame({
        "year": [2000, 2001, 2002, 2003, 2004],
        "d": [10.0, 20.0, None, 40.0, 50.0],
        "rgc": [1.0, None, 3.0, 4.0, 5.0]
    })

    result = calculate_correlation(
        data,
        indicator_x="d",
        indicator_y="rgc"
    )

    # Complete pairs exist in 2000, 2003 and 2004
    assert result.iloc[0]["Paired Observations"] == 3
    assert result.iloc[0]["First Year"] == 2000
    assert result.iloc[0]["Last Year"] == 2004


# ==================================================
# Test 4: Historical period filtering
# ==================================================

def test_correlation_year_range():
    """Verify that the correlation respects the selected period."""

    data = pd.DataFrame({
        "year": [2000, 2001, 2002, 2003, 2004],
        "d": [10.0, 20.0, 30.0, 40.0, 50.0],
        "rgc": [1.0, 2.0, 3.0, 4.0, 5.0]
    })

    result = calculate_correlation(
        data,
        indicator_x="d",
        indicator_y="rgc",
        start=2001,
        end=2003
    )

    assert result.iloc[0]["Paired Observations"] == 3
    assert result.iloc[0]["First Year"] == 2001
    assert result.iloc[0]["Last Year"] == 2003


# ==================================================
# Test 5: Output structure
# ==================================================

def test_correlation_output_structure():
    """Verify the returned DataFrame and descriptive indicator names."""

    data = pd.DataFrame({
        "year": [2000, 2001, 2002],
        "d": [10.0, 20.0, 30.0],
        "rgc": [1.0, 2.0, 3.0]
    })

    result = calculate_correlation(
        data,
        indicator_x="d",
        indicator_y="rgc"
    )

    assert isinstance(result, pd.DataFrame)

    assert result.columns.tolist() == [
        "Indicator X",
        "Indicator Y",
        "Pearson Correlation",
        "Paired Observations",
        "First Year",
        "Last Year"
    ]

    assert result.iloc[0]["Indicator X"] == INDICATOR_NAMES["d"]
    assert result.iloc[0]["Indicator Y"] == INDICATOR_NAMES["rgc"]

    assert len(result) == 1


# ==================================================
# Test 6: Insufficient paired observations
# ==================================================

def test_correlation_insufficient_observations():
    """Verify that fewer than three complete pairs are rejected."""

    data = pd.DataFrame({
        "year": [2000, 2001, 2002],
        "d": [10.0, 20.0, None],
        "rgc": [1.0, 2.0, 3.0]
    })

    with pytest.raises(
        ValueError,
        match="At least three paired observations are required"
    ):
        calculate_correlation(
            data,
            indicator_x="d",
            indicator_y="rgc"
        )


# ==================================================
# Test 7: Missing indicator
# ==================================================

def test_correlation_missing_indicator():
    """Verify that missing indicator columns raise an error."""

    data = pd.DataFrame({
        "year": [2000, 2001, 2002],
        "d": [10.0, 20.0, 30.0]
    })

    with pytest.raises(
        ValueError,
        match="Missing columns"
    ):
        calculate_correlation(
            data,
            indicator_x="d",
            indicator_y="rgc"
        )


# ==================================================
# Test 8: Original DataFrame unchanged
# ==================================================

def test_correlation_preserves_data():
    """Verify that correlation calculations do not modify the input."""

    data = pd.DataFrame({
        "year": [2000, 2001, 2002],
        "d": [10.0, 20.0, 30.0],
        "rgc": [1.0, 2.0, 3.0]
    })

    original = data.copy(deep=True)

    calculate_correlation(
        data,
        indicator_x="d",
        indicator_y="rgc"
    )

    pd.testing.assert_frame_equal(data, original)



@pytest.fixture
def period_sample_data():
    """Sample economic data for testing historical period statistics."""

    return pd.DataFrame({
        "country": [
            "Greece", "Greece", "Greece", "Greece",
            "Greece", "Greece", "Greece",
            "France", "France", "France", "France"
        ],
        "year": [
            1985, 1986, 1987, 1990,
            1991, 1992, 2000,
            1985, 1986, 1990, 1991
        ],
        "d": [
            40.0, 50.0, np.nan, 70.0,
            80.0, 90.0, 100.0,
            30.0, 35.0, 40.0, 45.0
        ],
        "rgc": [
            2.0, 3.0, 4.0, 1.0,
            2.0, 3.0, 4.0,
            2.0, 2.5, 3.0, 3.5
        ],
        "GG_debt": [
            1, 1, 1, 0,
            1, 1, 1,
            1, 1, 1, 1
        ]
    })


# ============================================================
# CALCULATE PERIOD STATISTICS TESTS
# ============================================================


def test_period_statistics_calendar_alignment(period_sample_data):
    """Periods should follow fixed calendar boundaries."""

    result = calculate_period_statistics(
        data=period_sample_data,
        countries="Greece",
        indicators="d",
        start=1985,
        end=2000,
        period_length=10
    )

    periods = result.index.get_level_values("Period").tolist()

    assert periods == [
        "1980 to 1989",
        "1990 to 1999",
        "2000 to 2009"
    ]


def test_period_statistics_mean(period_sample_data):
    """Verify mean calculations using available observations."""

    result = calculate_period_statistics(
        data=period_sample_data,
        countries="Greece",
        indicators="d",
        start=1985,
        end=1999,
        period_length=10
    )

    indicator = result.index.get_level_values("Indicator")[0]

    mean_1980s = result.loc[
        (indicator, "Greece", "1980 to 1989"),
        "Mean"
    ]

    mean_1990s = result.loc[
        (indicator, "Greece", "1990 to 1999"),
        "Mean"
    ]

    assert mean_1980s == pytest.approx(45.0)
    assert mean_1990s == pytest.approx(80.0)


def test_period_statistics_missing_observations(period_sample_data):
    """Missing observations should reduce data coverage."""

    result = calculate_period_statistics(
        data=period_sample_data,
        countries="Greece",
        indicators="d",
        start=1985,
        end=1989,
        period_length=10
    )

    row = result.iloc[0]

    assert row["Available Years"] == 2
    assert row["Expected Years"] == 5
    assert row["Missing Years"] == 3
    assert row["Data Coverage"] == pytest.approx(0.4)


def test_period_statistics_partial_period(period_sample_data):
    """Partial calendar periods should be identified correctly."""

    result = calculate_period_statistics(
        data=period_sample_data,
        countries="Greece",
        indicators="d",
        start=1985,
        end=2000,
        period_length=10
    )

    assert result.iloc[0]["Period Complete"] == False
    assert result.iloc[1]["Period Complete"] == True
    assert result.iloc[2]["Period Complete"] == False

    assert result.iloc[0]["Expected Years"] == 5
    assert result.iloc[1]["Expected Years"] == 10
    assert result.iloc[2]["Expected Years"] == 1


def test_period_statistics_multiple_countries(period_sample_data):
    """The function should support multiple countries."""

    result = calculate_period_statistics(
        data=period_sample_data,
        countries=["Greece", "France"],
        indicators="d",
        start=1985,
        end=1999,
        period_length=10
    )

    countries = result.index.get_level_values("Country").unique()

    assert set(countries) == {"Greece", "France"}

    assert len(result) == 4


def test_period_statistics_multiple_indicators(period_sample_data):
    """The function should support multiple indicators."""

    result = calculate_period_statistics(
        data=period_sample_data,
        countries="Greece",
        indicators=["d", "rgc"],
        start=1985,
        end=1999,
        period_length=10
    )

    indicators = result.index.get_level_values("Indicator").unique()

    assert len(indicators) == 2
    assert len(result) == 4


def test_period_statistics_government_coverage(period_sample_data):
    """Government coverage filtering should exclude incompatible observations."""

    result = calculate_period_statistics(
        data=period_sample_data,
        countries="Greece",
        indicators="d",
        start=1990,
        end=1999,
        period_length=10,
        government_coverage="General"
    )

    row = result.iloc[0]

    # The 1990 observation uses central government coverage.
    assert row["Available Years"] == 2

    # Only the observations for 1991 and 1992 remain.
    assert row["Mean"] == pytest.approx(85.0)

    assert row["Data Coverage"] == pytest.approx(0.2)


def test_period_statistics_no_observations(period_sample_data):
    """Periods without observations should remain visible."""

    result = calculate_period_statistics(
        data=period_sample_data,
        countries="Greece",
        indicators="d",
        start=2005,
        end=2009,
        period_length=5
    )

    row = result.iloc[0]

    assert row["Available Years"] == 0
    assert row["Expected Years"] == 5
    assert row["Missing Years"] == 5
    assert row["Data Coverage"] == 0

    assert pd.isna(row["Mean"])
    assert pd.isna(row["Median"])
    assert pd.isna(row["Minimum"])
    assert pd.isna(row["Maximum"])
    assert pd.isna(row["Std. Deviation"])


def test_period_statistics_population_std(period_sample_data):
    """Standard deviation should use the population convention."""

    result = calculate_period_statistics(
        data=period_sample_data,
        countries="Greece",
        indicators="d",
        start=1985,
        end=1989,
        period_length=10
    )

    # Available values: 40 and 50
    # Population standard deviation: 5

    assert result.iloc[0]["Std. Deviation"] == pytest.approx(5.0)


def test_period_statistics_invalid_year_range(period_sample_data):
    """An invalid historical range should raise ValueError."""

    with pytest.raises(ValueError):

        calculate_period_statistics(
            data=period_sample_data,
            countries="Greece",
            indicators="d",
            start=2000,
            end=1990
        )


@pytest.mark.parametrize("period_length", [0, -5, 2.5, True])
def test_period_statistics_invalid_period_length(
    period_sample_data,
    period_length
):
    """Period lengths must be positive integers."""

    with pytest.raises(ValueError):

        calculate_period_statistics(
            data=period_sample_data,
            countries="Greece",
            indicators="d",
            start=1985,
            end=2000,
            period_length=period_length
        )


def test_period_statistics_duplicate_observations(period_sample_data):
    """Duplicate country and year observations should be rejected."""

    duplicated_data = pd.concat(
        [
            period_sample_data,
            period_sample_data.iloc[[0]]
        ],
        ignore_index=True
    )

    with pytest.raises(ValueError, match="Duplicate"):

        calculate_period_statistics(
            data=duplicated_data,
            countries="Greece",
            indicators="d",
            start=1985,
            end=2000
        )


def test_period_statistics_preserves_input(period_sample_data):
    """The function should not modify the original dataset."""

    original = period_sample_data.copy(deep=True)

    calculate_period_statistics(
        data=period_sample_data,
        countries="Greece",
        indicators="d",
        start=1985,
        end=2000
    )

    pd.testing.assert_frame_equal(
        period_sample_data,
        original
    )


def test_period_statistics_single_year(period_sample_data):
    """A single selected year should be supported."""

    result = calculate_period_statistics(
        data=period_sample_data,
        countries="Greece",
        indicators="d",
        start=1985,
        end=1985,
        period_length=10
    )

    row = result.iloc[0]

    assert row["Mean"] == pytest.approx(40.0)
    assert row["Available Years"] == 1
    assert row["Expected Years"] == 1
    assert row["Data Coverage"] == 1.0
    assert row["Std. Deviation"] == 0.0
    assert row["Period Complete"] == False