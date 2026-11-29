import pandas as pd
import pytest

from src.data_continuity import check_data_continuity


# ==================================================
# Test 1: Identify internal gaps
# ==================================================

def test_data_continuity_with_gaps():
    """Verify that consecutive missing years are grouped correctly."""

    # Create a dataset with two separate gaps
    data = pd.DataFrame({
        "country": ["France"] * 8,
        "year": [2000, 2001, 2002, 2003, 2004, 2005, 2006, 2007],
        "d": [50.0, None, None, 53.0, 54.0, None, None, 57.0]
    })

    result = check_data_continuity(data, indicators="d")

    # Verify that two separate gaps are identified
    assert len(result) == 2

    # Verify the first gap
    assert result.loc[
        ("Public Debt", 1), "Gap Start"
    ] == 2001

    assert result.loc[
        ("Public Debt", 1), "Gap End"
    ] == 2002

    assert result.loc[
        ("Public Debt", 1), "Gap Length (Years)"
    ] == 2

    assert result.loc[
        ("Public Debt", 1), "Missing Years List"
    ] == [2001, 2002]

    # Verify the second gap
    assert result.loc[
        ("Public Debt", 2), "Gap Start"
    ] == 2005

    assert result.loc[
        ("Public Debt", 2), "Gap End"
    ] == 2006

    assert result.loc[
        ("Public Debt", 2), "Gap Length (Years)"
    ] == 2

    # Verify the continuity status
    assert result.loc[
        ("Public Debt", 1), "Continuity Status"
    ] == "Gaps Identified"


# ==================================================
# Test 2: Identify isolated missing years
# ==================================================

def test_data_continuity_isolated_missing_year():
    """Verify that an isolated missing year forms a gap of length one."""

    data = pd.DataFrame({
        "country": ["France"] * 5,
        "year": [2000, 2001, 2002, 2003, 2004],
        "d": [50.0, 51.0, None, 53.0, 54.0]
    })

    result = check_data_continuity(data, indicators="d")

    # Verify that exactly one gap is identified
    assert len(result) == 1

    assert result.loc[
        ("Public Debt", 1), "Gap Start"
    ] == 2002

    assert result.loc[
        ("Public Debt", 1), "Gap End"
    ] == 2002

    assert result.loc[
        ("Public Debt", 1), "Gap Length (Years)"
    ] == 1

    assert result.loc[
        ("Public Debt", 1), "Missing Years List"
    ] == [2002]


# ==================================================
# Test 3: Continuous observations
# ==================================================

def test_data_continuity_no_gaps():
    """Verify that complete observations are classified as continuous."""

    data = pd.DataFrame({
        "country": ["France"] * 4,
        "year": [2000, 2001, 2002, 2003],
        "d": [50.0, 51.0, 52.0, 53.0]
    })

    result = check_data_continuity(data, indicators="d")

    # Verify the continuity status
    assert result.loc[
        ("Public Debt", 1), "Continuity Status"
    ] == "Continuous"

    # A continuous series should have zero missing years
    assert result.loc[
        ("Public Debt", 1), "Gap Length (Years)"
    ] == 0

    # No gap boundaries should exist
    assert pd.isna(
        result.loc[("Public Debt", 1), "Gap Start"]
    )

    assert pd.isna(
        result.loc[("Public Debt", 1), "Gap End"]
    )

    # The missing years list should be empty
    assert result.loc[
        ("Public Debt", 1), "Missing Years List"
    ] == []


# ==================================================
# Test 4: No available observations
# ==================================================

def test_data_continuity_no_data():
    """Verify that indicators without observations are identified."""

    data = pd.DataFrame({
        "country": ["France"] * 4,
        "year": [2000, 2001, 2002, 2003],
        "d": [None, None, None, None]
    })

    result = check_data_continuity(data, indicators="d")

    # Verify that the indicator is classified as having no data
    assert result.loc[
        ("Public Debt", 1), "Continuity Status"
    ] == "No Data"

    # Gap length cannot be calculated without observations
    assert pd.isna(
        result.loc[("Public Debt", 1), "Gap Length (Years)"]
    )

    assert pd.isna(
        result.loc[("Public Debt", 1), "Gap Start"]
    )

    assert pd.isna(
        result.loc[("Public Debt", 1), "Gap End"]
    )


# ==================================================
# Test 5: Multiple indicators
# ==================================================

def test_data_continuity_multiple_indicators():
    """Verify that indicators are analyzed independently."""

    # Public debt contains a gap, while revenue is continuous
    data = pd.DataFrame({
        "country": ["France"] * 5,
        "year": [2000, 2001, 2002, 2003, 2004],
        "d": [50.0, None, None, 53.0, 54.0],
        "rev": [40.0, 41.0, 42.0, 43.0, 44.0]
    })

    result = check_data_continuity(
        data,
        indicators=["d", "rev"]
    )

    # Verify public debt has an internal gap
    assert result.loc[
        ("Public Debt", 1), "Continuity Status"
    ] == "Gaps Identified"

    assert result.loc[
        ("Public Debt", 1), "Gap Length (Years)"
    ] == 2

    # Verify government revenue is continuous
    assert result.loc[
        ("Government Revenue", 1), "Continuity Status"
    ] == "Continuous"

    assert result.loc[
        ("Government Revenue", 1), "Gap Length (Years)"
    ] == 0


# ==================================================
# Test 6: Multiple countries
# ==================================================

def test_data_continuity_multiple_countries():
    """Verify that continuity is calculated independently by country."""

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
            50.0, None, 52.0, 53.0,
            60.0, 61.0, 62.0, 63.0
        ]
    })

    result = check_data_continuity(
        data,
        indicators="d",
        by_country=True
    )

    # Verify the MultiIndex structure
    assert result.index.names == [
        "Country", "Indicator", "Gap Number"
    ]

    # France has one missing year
    assert result.loc[
        ("France", "Public Debt", 1), "Continuity Status"
    ] == "Gaps Identified"

    assert result.loc[
        ("France", "Public Debt", 1), "Missing Years List"
    ] == [2001]

    # Greece has continuous observations
    assert result.loc[
        ("Greece", "Public Debt", 1), "Continuity Status"
    ] == "Continuous"

    assert result.loc[
        ("Greece", "Public Debt", 1), "Gap Length (Years)"
    ] == 0


# ==================================================
# Test 7: Missing years absent from the dataset
# ==================================================

def test_data_continuity_absent_years():
    """Verify that absent calendar years are detected as gaps."""

    # The dataset skips 2002 and 2003 entirely
    data = pd.DataFrame({
        "country": ["France"] * 3,
        "year": [2000, 2001, 2004],
        "d": [50.0, 51.0, 54.0]
    })

    result = check_data_continuity(data, indicators="d")

    # Both absent years should be identified
    assert result.loc[
        ("Public Debt", 1), "Missing Years List"
    ] == [2002, 2003]

    assert result.loc[
        ("Public Debt", 1), "Gap Length (Years)"
    ] == 2


# ==================================================
# Test 8: Missing values outside observed period
# ==================================================

def test_data_continuity_external_missing_years():
    """Verify that years outside the observed period are excluded."""

    data = pd.DataFrame({
        "country": ["France"] * 5,
        "year": [2000, 2001, 2002, 2003, 2004],
        "d": [None, 51.0, 52.0, 53.0, None]
    })

    result = check_data_continuity(data, indicators="d")

    # Observations are continuous between 2001 and 2003
    assert result.loc[
        ("Public Debt", 1), "Continuity Status"
    ] == "Continuous"

    assert result.loc[
        ("Public Debt", 1), "Gap Length (Years)"
    ] == 0


# ==================================================
# Test 9: Invalid indicator
# ==================================================

def test_data_continuity_invalid_indicator():
    """Verify that unsupported indicators raise a ValueError."""

    data = pd.DataFrame({
        "country": ["France", "France"],
        "year": [2000, 2001],
        "d": [50.0, 51.0]
    })

    with pytest.raises(
        ValueError,
        match="Invalid economic indicators"
    ):
        check_data_continuity(
            data,
            indicators=["inflation"]
        )


# ==================================================
# Test 10: Empty indicator selection
# ==================================================

def test_data_continuity_empty_indicators():
    """Verify that an empty indicator list raises a ValueError."""

    data = pd.DataFrame({
        "country": ["France", "France"],
        "year": [2000, 2001],
        "d": [50.0, 51.0]
    })

    with pytest.raises(
        ValueError,
        match="At least one indicator must be provided"
    ):
        check_data_continuity(
            data,
            indicators=[]
        )


# ==================================================
# Test 11: Missing required columns
# ==================================================

def test_data_continuity_missing_columns():
    """Verify that missing dataset columns raise a ValueError."""

    data = pd.DataFrame({
        "country": ["France", "France"],
        "year": [2000, 2001],
        "rev": [40.0, 41.0]
    })

    # Public debt is supported but absent from the dataset
    with pytest.raises(
        ValueError,
        match="Columns not found in the dataset"
    ):
        check_data_continuity(
            data,
            indicators="d"
        )


# ==================================================
# Test 12: Empty input dataset
# ==================================================

def test_data_continuity_empty_dataframe():
    """Verify that an empty DataFrame raises a ValueError."""

    data = pd.DataFrame()

    with pytest.raises(
        ValueError,
        match="The input DataFrame is empty"
    ):
        check_data_continuity(
            data,
            indicators="d"
        )