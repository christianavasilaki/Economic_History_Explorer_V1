import pandas as pd
import pytest

from src.data_comparability import (
    check_data_comparability,
    summarize_data_comparability
)


# ============================================================
# TEST DATASET
# ============================================================

@pytest.fixture
def sample_data():
    """
    Create a small dataset with known results.

    Countries:
        France and Greece

    Years:
        2000 to 2003

    Indicators:
        d: Public Debt
        rev: Government Revenue
        rgc: Real GDP Growth

    Coverage classifications:
        GG_debt: Government coverage for public debt
        GG_budg: Government coverage for budget indicators

    The dataset deliberately includes:
        1. Matching government coverage
        2. Different government coverage
        3. Missing economic observations
        4. Fiscal and nonfiscal indicators

    This allows us to verify that the comparability
    calculations produce the expected results.
    """

    return pd.DataFrame({

        # Each year contains one observation for each country
        "country": [
            "France", "Greece",
            "France", "Greece",
            "France", "Greece",
            "France", "Greece"
        ],

        # Observation years
        "year": [
            2000, 2000,
            2001, 2001,
            2002, 2002,
            2003, 2003
        ],

        # Public debt as a percentage of GDP
        # Greece has missing debt data in 2002
        "d": [
            60, 100,
            61, 101,
            62, None,
            63, 103
        ],

        # Government coverage classification for public debt
        #
        # 2000: Matching coverage
        # 2001: Different coverage
        # 2002: Matching coverage, but Greece has missing debt
        # 2003: Matching coverage
        "GG_debt": [
            1, 1,
            1, 0,
            1, 1,
            0, 0
        ],

        # Government revenue as a percentage of GDP
        # Greece has missing revenue data in 2002
        "rev": [
            40, 35,
            41, 36,
            42, None,
            43, 38
        ],

        # Government coverage classification for budget indicators
        #
        # 2000: Different coverage
        # 2001: Matching coverage
        # 2002: Matching coverage, but Greece has missing revenue
        # 2003: Matching coverage
        "GG_budg": [
            1, 0,
            1, 1,
            1, 1,
            0, 0
        ],

        # Real GDP growth
        # France has missing GDP growth data in 2003
        #
        # Government coverage classifications do not apply
        # to this indicator
        "rgc": [
            2.0, 3.0,
            2.1, 3.1,
            2.2, 3.2,
            None, 3.3
        ]
    })


# ============================================================
# TEST 1: MATCHING GOVERNMENT COVERAGE
# ============================================================

def test_matching_coverage(sample_data):
    """
    Verify that public debt observations are comparable when
    both countries have data and matching government coverage.

    Expected:
        2000: Comparable
        2003: Comparable
    """

    # Generate the public debt comparability report
    result = check_data_comparability(
        sample_data,
        countries=["France", "Greece"],
        indicators="d"
    )

    # Both countries have debt data with matching coverage
    assert result.loc[2000, "Comparable"]
    assert result.loc[2003, "Comparable"]


# ============================================================
# TEST 2: DIFFERENT GOVERNMENT COVERAGE
# ============================================================

def test_different_coverage(sample_data):
    """
    Verify that observations are not comparable when
    government coverage classifications differ.

    In 2001:
        France has coverage 1
        Greece has coverage 0

    Both countries have public debt observations.

    Expected:
        Data Available = True
        Coverage Matching = False
        Comparable = False
    """

    result = check_data_comparability(
        sample_data,
        countries=["France", "Greece"],
        indicators="d"
    )

    # Both countries have debt observations
    assert result.loc[2001, "Data Available"]

    # Coverage classifications differ
    assert not result.loc[2001, "Coverage Matching"]

    # The observations do not satisfy our comparability criteria
    assert not result.loc[2001, "Comparable"]


# ============================================================
# TEST 3: MISSING ECONOMIC OBSERVATIONS
# ============================================================

def test_missing_data(sample_data):
    """
    Verify that missing observations prevent comparability.

    In 2002:
        France has public debt data
        Greece has missing public debt data

    Their coverage classifications match, but the
    observations cannot be compared.

    Expected:
        Data Available = False
        Coverage Matching = True
        Comparable = False
    """

    result = check_data_comparability(
        sample_data,
        countries=["France", "Greece"],
        indicators="d"
    )

    # Greece has no public debt observation
    assert not result.loc[2002, "Data Available"]

    # The coverage classifications themselves match
    assert result.loc[2002, "Coverage Matching"]

    # Missing economic data prevents comparison
    assert not result.loc[2002, "Comparable"]


# ============================================================
# TEST 4: INDICATOR WITHOUT GOVERNMENT COVERAGE
# ============================================================

def test_indicator_without_coverage(sample_data):
    """
    Verify that nonfiscal indicators are evaluated using
    overlapping observations rather than government coverage.

    Real GDP Growth (rgc) does not require GG_debt or GG_budg.

    Expected:
        2000: Comparable
        2003: Not comparable because France has missing data

    Coverage Matching should be marked as not applicable.
    """

    result = check_data_comparability(
        sample_data,
        countries=["France", "Greece"],
        indicators="rgc"
    )

    # Both countries have GDP growth observations in 2000
    assert result.loc[2000, "Comparable"]

    # France has missing GDP growth data in 2003
    assert not result.loc[2003, "Comparable"]

    # Government coverage does not apply to GDP growth
    assert pd.isna(
        result.loc[2000, "Coverage Matching"]
    )

    # Nonfiscal reports should not contain coverage columns
    assert "France Coverage" not in result.columns
    assert "Greece Coverage" not in result.columns


# ============================================================
# TEST 5: SINGLE INDICATOR SUMMARY
# ============================================================

def test_comparability_summary(sample_data):
    """
    Verify that the summary function correctly aggregates
    the results for public debt.

    Expected results:

        Total Years = 4
        Available Years = 3
        Missing Years = 1
        Comparable Years = 2
        Available but Incompatible Years = 1
        Comparability (%) = 50

    Explanation:
        2000: Comparable
        2001: Different coverage
        2002: Missing data
        2003: Comparable
    """

    # Generate the annual public debt report
    report = check_data_comparability(
        sample_data,
        countries=["France", "Greece"],
        indicators="d"
    )

    # Calculate the summary statistics
    summary = summarize_data_comparability(report)

    # Verify the total number of years
    assert summary.loc[0, "Total Years"] == 4

    # Three years have observations for both countries
    assert summary.loc[0, "Years with Available Data"] == 3

    # One year contains a missing observation
    assert summary.loc[0, "Years with Missing Data"] == 1

    # Two years satisfy the comparability criteria
    assert summary.loc[0, "Comparable Years"] == 2

    # One year has data but different coverage
    assert (
        summary.loc[0, "Available but Incompatible Years"]
        == 1
    )

    # Two comparable years out of four
    assert summary.loc[0, "Comparability (%)"] == 50


# ============================================================
# TEST 6: INVALID COUNTRY
# ============================================================

def test_invalid_country(sample_data):
    """
    Verify that the function rejects countries that
    do not exist in the dataset.

    Atlantis is deliberately absent from the test data.

    Expected:
        ValueError containing "Countries not found".
    """

    with pytest.raises(
        ValueError,
        match="Countries not found"
    ):

        check_data_comparability(
            sample_data,
            countries=["France", "Atlantis"],
            indicators="d"
        )


# ============================================================
# TEST 7: INVALID INDICATOR
# ============================================================

def test_invalid_indicator(sample_data):
    """
    Verify that unsupported indicators are rejected.

    Unemployment is not included in ECONOMIC_INDICATORS.

    Expected:
        ValueError indicating an invalid indicator.
    """

    with pytest.raises(
        ValueError,
        match="Invalid indicator"
    ):

        check_data_comparability(
            sample_data,
            countries=["France", "Greece"],
            indicators="unemployment"
        )


# ============================================================
# TEST 8: INSUFFICIENT COUNTRIES
# ============================================================

def test_insufficient_countries(sample_data):
    """
    Verify that at least two countries are required.

    Comparability between countries cannot be assessed
    when only one country is selected.

    Expected:
        ValueError containing "At least two countries".
    """

    with pytest.raises(
        ValueError,
        match="At least two countries"
    ):

        check_data_comparability(
            sample_data,
            countries=["France"],
            indicators="d"
        )


# ============================================================
# TEST 9: MULTIPLE FISCAL INDICATORS
# ============================================================

def test_multiple_fiscal_indicators(sample_data):
    """
    Verify that multiple fiscal indicators are evaluated
    independently using their corresponding coverage columns.

    Public Debt uses GG_debt.
    Government Revenue uses GG_budg.

    Expected:

        2000:
            Public Debt = Comparable
            Government Revenue = Not comparable

        2001:
            Public Debt = Not comparable
            Government Revenue = Comparable
    """

    # Generate a report for debt and revenue
    result = check_data_comparability(
        sample_data,
        countries=["France", "Greece"],
        indicators=["d", "rev"]
    )

    # Multiple indicators should produce a MultiIndex
    assert isinstance(result.index, pd.MultiIndex)

    # Verify that readable indicator names are used
    assert "Public Debt" in result.index.get_level_values(
        "Indicator"
    )

    assert "Government Revenue" in result.index.get_level_values(
        "Indicator"
    )

    # Public debt is comparable in 2000
    assert result.loc[
        ("Public Debt", 2000), "Comparable"
    ]

    # Revenue has different government coverage in 2000
    assert not result.loc[
        ("Government Revenue", 2000), "Comparable"
    ]

    # Revenue coverage matches in 2001
    assert result.loc[
        ("Government Revenue", 2001), "Comparable"
    ]

    # Public debt coverage differs in 2001
    assert not result.loc[
        ("Public Debt", 2001), "Comparable"
    ]

    # Verify that government coverage values are preserved
    assert result.loc[
        ("Public Debt", 2001), "France Coverage"
    ] == 1

    assert result.loc[
        ("Public Debt", 2001), "Greece Coverage"
    ] == 0

    # Government revenue should use GG_budg
    assert result.loc[
        ("Government Revenue", 2001), "France Coverage"
    ] == 1

    assert result.loc[
        ("Government Revenue", 2001), "Greece Coverage"
    ] == 1


# ============================================================
# TEST 10: MIXED FISCAL AND NONFISCAL INDICATORS
# ============================================================

def test_mixed_indicators(sample_data):
    """
    Verify that fiscal and nonfiscal indicators can be
    evaluated together.

    Public Debt requires:
        Available observations
        Matching government coverage

    Real GDP Growth requires:
        Available observations only

    Expected:
        Debt in 2001 = Not comparable
        GDP growth in 2001 = Comparable
        GDP growth in 2003 = Not comparable
    """

    # Generate a report for debt and GDP growth
    result = check_data_comparability(
        sample_data,
        countries=["France", "Greece"],
        indicators=["d", "rgc"]
    )

    # Debt is not comparable in 2001 because coverage differs
    assert not result.loc[
        ("Public Debt", 2001), "Comparable"
    ]

    # GDP growth is comparable because both countries have data
    assert result.loc[
        ("Real GDP Growth", 2001), "Comparable"
    ]

    # Government coverage is not applicable to GDP growth
    assert pd.isna(
        result.loc[
            ("Real GDP Growth", 2001),
            "Coverage Matching"
        ]
    )

    # France has missing GDP growth data in 2003
    assert not result.loc[
        ("Real GDP Growth", 2003), "Comparable"
    ]

    # Verify that GDP growth values are preserved
    assert result.loc[
        ("Real GDP Growth", 2000), "France Value"
    ] == 2.0

    assert result.loc[
        ("Real GDP Growth", 2000), "Greece Value"
    ] == 3.0


# ============================================================
# TEST 11: MULTIPLE INDICATOR SUMMARY
# ============================================================

def test_multiple_indicator_summary(sample_data):
    """
    Verify that the summary function calculates statistics
    separately for each economic indicator.

    Expected results:

    Public Debt:
        4 total years
        3 available years
        2 comparable years
        1 incompatible year

    Government Revenue:
        4 total years
        3 available years
        2 comparable years
        1 incompatible year

    Real GDP Growth:
        4 total years
        3 available years
        3 comparable years
        0 incompatible years

    Comparability percentages:
        Public Debt = 50%
        Government Revenue = 50%
        Real GDP Growth = 75%
    """

    # Generate a report containing three economic indicators
    report = check_data_comparability(
        sample_data,
        countries=["France", "Greece"],
        indicators=["d", "rev", "rgc"]
    )

    # Calculate a separate summary for each indicator
    summary = summarize_data_comparability(report)

    # Verify that all three indicators are included
    assert set(summary.index) == {
        "Public Debt",
        "Government Revenue",
        "Real GDP Growth"
    }

    # Verify the index name
    assert summary.index.name == "Indicator"

    # Each indicator should contain four years
    assert (summary["Total Years"] == 4).all()

    # Each indicator has three years with available data
    assert (
        summary["Years with Available Data"] == 3
    ).all()

    # Each indicator has one year with missing data
    assert (
        summary["Years with Missing Data"] == 1
    ).all()

    # Public debt is comparable in two years
    assert summary.loc[
        "Public Debt", "Comparable Years"
    ] == 2

    # Revenue is comparable in two years
    assert summary.loc[
        "Government Revenue", "Comparable Years"
    ] == 2

    # GDP growth is comparable in three years
    assert summary.loc[
        "Real GDP Growth", "Comparable Years"
    ] == 3

    # Debt has one year with incompatible coverage
    assert summary.loc[
        "Public Debt",
        "Available but Incompatible Years"
    ] == 1

    # Revenue has one year with incompatible coverage
    assert summary.loc[
        "Government Revenue",
        "Available but Incompatible Years"
    ] == 1

    # GDP growth has no incompatible coverage years
    assert summary.loc[
        "Real GDP Growth",
        "Available but Incompatible Years"
    ] == 0

    # Verify the comparability percentages
    assert summary.loc[
        "Public Debt", "Comparability (%)"
    ] == 50

    assert summary.loc[
        "Government Revenue", "Comparability (%)"
    ] == 50

    assert summary.loc[
        "Real GDP Growth", "Comparability (%)"
    ] == 75