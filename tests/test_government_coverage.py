import pandas as pd
import pytest

from src.government_coverage import check_government_coverage


# ==================================================
# Test 1: Central government throughout
# ==================================================

def test_government_coverage_central_throughout():
    """Verify that exclusively central coverage is identified."""

    data = pd.DataFrame({
        "country": ["France"] * 4,
        "year": [2000, 2001, 2002, 2003],
        "GG_debt": [0, 0, 0, 0]
    })

    result = check_government_coverage(
        data,
        coverage_type="debt",
        by_country=True
    )

    assert result.loc[
        ("France", "Debt"), "Coverage Pattern"
    ] == "Central Throughout"

    assert result.loc[
        ("France", "Debt"), "Central Period"
    ] == "2000 to 2003"

    assert pd.isna(
        result.loc[
            ("France", "Debt"), "General Period"
        ]
    )

    assert pd.isna(
        result.loc[
            ("France", "Debt"), "Transition Year"
        ]
    )


# ==================================================
# Test 2: General government throughout
# ==================================================

def test_government_coverage_general_throughout():
    """Verify that exclusively general coverage is identified."""

    data = pd.DataFrame({
        "country": ["France"] * 4,
        "year": [2000, 2001, 2002, 2003],
        "GG_debt": [1, 1, 1, 1]
    })

    result = check_government_coverage(
        data,
        coverage_type="debt",
        by_country=True
    )

    assert result.loc[
        ("France", "Debt"), "Coverage Pattern"
    ] == "General Throughout"

    assert result.loc[
        ("France", "Debt"), "General Period"
    ] == "2000 to 2003"

    assert pd.isna(
        result.loc[
            ("France", "Debt"), "Central Period"
        ]
    )


# ==================================================
# Test 3: Central to General transition
# ==================================================

def test_government_coverage_transition():
    """Verify that a central to general transition is identified."""

    data = pd.DataFrame({
        "country": ["France"] * 5,
        "year": [2000, 2001, 2002, 2003, 2004],
        "GG_debt": [0, 0, 1, 1, 1]
    })

    result = check_government_coverage(
        data,
        coverage_type="debt",
        by_country=True
    )

    assert result.loc[
        ("France", "Debt"), "Coverage Pattern"
    ] == "Central to General"

    assert result.loc[
        ("France", "Debt"), "Transition Year"
    ] == 2002

    assert result.loc[
        ("France", "Debt"), "Central Period"
    ] == "2000 to 2001"

    assert result.loc[
        ("France", "Debt"), "General Period"
    ] == "2002 to 2004"


# ==================================================
# Test 4: Independent budget and debt transitions
# ==================================================

def test_government_coverage_independent_transitions():
    """Verify that budget and debt transitions are independent."""

    data = pd.DataFrame({
        "country": ["France"] * 5,
        "year": [2000, 2001, 2002, 2003, 2004],
        "GG_budg": [0, 1, 1, 1, 1],
        "GG_debt": [0, 0, 0, 1, 1]
    })

    result = check_government_coverage(
        data,
        coverage_type=None,
        by_country=True
    )

    assert result.loc[
        ("France", "Budget"), "Transition Year"
    ] == 2001

    assert result.loc[
        ("France", "Debt"), "Transition Year"
    ] == 2003

    assert result.loc[
        ("France", "Budget"), "Coverage Pattern"
    ] == "Central to General"

    assert result.loc[
        ("France", "Debt"), "Coverage Pattern"
    ] == "Central to General"


# ==================================================
# Test 5: Multiple countries
# ==================================================

def test_government_coverage_multiple_countries():
    """Verify that countries are analysed independently."""

    data = pd.DataFrame({
        "country": [
            "France", "France", "France",
            "Greece", "Greece", "Greece"
        ],
        "year": [2000, 2001, 2002, 2000, 2001, 2002],
        "GG_debt": [0, 1, 1, 0, 0, 0]
    })

    result = check_government_coverage(
        data,
        coverage_type="debt",
        by_country=True
    )

    assert result.index.names == [
        "Country", "Coverage Type"
    ]

    assert result.loc[
        ("France", "Debt"), "Coverage Pattern"
    ] == "Central to General"

    assert result.loc[
        ("France", "Debt"), "Transition Year"
    ] == 2001

    assert result.loc[
        ("Greece", "Debt"), "Coverage Pattern"
    ] == "Central Throughout"


# ==================================================
# Test 6: Aggregate coverage summary
# ==================================================

def test_government_coverage_aggregate():
    """Verify the number of countries in each coverage category."""

    data = pd.DataFrame({
        "country": [
            "France", "France", "France",
            "Greece", "Greece", "Greece",
            "Italy", "Italy", "Italy"
        ],
        "year": [2000, 2001, 2002] * 3,
        "GG_debt": [
            0, 1, 1,
            0, 0, 0,
            1, 1, 1
        ]
    })

    result = check_government_coverage(
        data,
        coverage_type="debt",
        by_country=False
    )

    assert result.loc[
        "Central Throughout", "Debt"
    ] == 1

    assert result.loc[
        "General Throughout", "Debt"
    ] == 1

    assert result.loc[
        "Central to General", "Debt"
    ] == 1

    assert result.loc[
        "Total Countries", "Debt"
    ] == 3


# ==================================================
# Test 7: Unexpected reversal
# ==================================================

def test_government_coverage_reversal():
    """Verify that a general to central transition is rejected."""

    data = pd.DataFrame({
        "country": ["France"] * 3,
        "year": [2000, 2001, 2002],
        "GG_debt": [1, 1, 0]
    })

    with pytest.raises(
        ValueError,
        match="Unexpected coverage transition"
    ):
        check_government_coverage(
            data,
            coverage_type="debt"
        )


# ==================================================
# Test 8: Multiple transitions
# ==================================================

def test_government_coverage_multiple_transitions():
    """Verify that repeated coverage changes are rejected."""

    data = pd.DataFrame({
        "country": ["France"] * 4,
        "year": [2000, 2001, 2002, 2003],
        "GG_debt": [0, 1, 0, 1]
    })

    with pytest.raises(
        ValueError,
        match="Unexpected coverage transition"
    ):
        check_government_coverage(
            data,
            coverage_type="debt"
        )


# ==================================================
# Test 9: Missing coverage classifications
# ==================================================

def test_government_coverage_missing_values():
    """Verify that missing coverage classifications are rejected."""

    data = pd.DataFrame({
        "country": ["France"] * 3,
        "year": [2000, 2001, 2002],
        "GG_debt": [0, None, 1]
    })

    with pytest.raises(
        ValueError,
        match="Invalid or missing classifications"
    ):
        check_government_coverage(
            data,
            coverage_type="debt"
        )


# ==================================================
# Test 10: Invalid coverage type
# ==================================================

def test_government_coverage_invalid_type():
    """Verify that unsupported coverage types raise an error."""

    data = pd.DataFrame({
        "country": ["France", "France"],
        "year": [2000, 2001],
        "GG_debt": [0, 1]
    })

    with pytest.raises(
        ValueError,
        match="coverage_type must be"
    ):
        check_government_coverage(
            data,
            coverage_type="revenue"
        )


# ==================================================
# Test 11: Missing required columns
# ==================================================

def test_government_coverage_missing_columns():
    """Verify that missing coverage columns raise an error."""

    data = pd.DataFrame({
        "country": ["France", "France"],
        "year": [2000, 2001]
    })

    with pytest.raises(
        ValueError,
        match="Columns not found in the dataset"
    ):
        check_government_coverage(
            data,
            coverage_type="debt"
        )


# ==================================================
# Test 12: Empty input dataset
# ==================================================

def test_government_coverage_empty_dataframe():
    """Verify that an empty DataFrame raises an error."""

    data = pd.DataFrame()

    with pytest.raises(
        ValueError,
        match="The input DataFrame is empty"
    ):
        check_government_coverage(
            data,
            coverage_type="debt"
        )