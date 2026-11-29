import pandas as pd
import pytest

from src.data_availability import check_data_availability
from src.data_availability import (
    check_data_availability,
    get_availability_flags
)

def test_check_data_availability():
    """Verify availability calculations for selected indicators."""

    # Create a small dataset with deliberately missing values
    df = pd.DataFrame({
        "country": ["France", "France", "France", "France"],
        "year": [1980, 1981, 1982, 1983],
        "rev": [40.0, None, 42.0, 43.0],
        "d": [None, 30.0, 32.0, None]
    })

    result = check_data_availability(df, ["rev", "d"])

    # Verify revenue availability
    assert result.loc["Government Revenue", "Available Observations"] == 3
    assert result.loc["Government Revenue", "Missing Observations"] == 1
    assert result.loc["Government Revenue", "Availability (%)"] == 75.0

    # Verify public debt availability
    assert result.loc["Public Debt", "Available Observations"] == 2
    assert result.loc["Public Debt", "Availability (%)"] == 50.0

    # Verify the first and last years with nonmissing values
    assert result.loc["Government Revenue", "First Available Year"] == 1980
    assert result.loc["Government Revenue", "Last Available Year"] == 1983

    assert result.loc["Public Debt", "First Available Year"] == 1981
    assert result.loc["Public Debt", "Last Available Year"] == 1982


def test_check_data_availability_by_country():
    """Verify availability calculations are performed separately by country."""

    # Create a dataset with different missing values across countries
    df = pd.DataFrame({
        "country": ["France", "France", "Greece", "Greece"],
        "year": [1980, 1981, 1980, 1981],
        "rev": [40.0, 41.0, None, 30.0],
        "d": [20.0, None, 50.0, 55.0]
    })

    result = check_data_availability(
        df,
        ["rev", "d"],
        by_country=True
    )

    # Verify revenue availability for France
    assert result.loc[
        ("France", "Government Revenue"), "Available Observations"
    ] == 2

    # Verify revenue availability for Greece
    assert result.loc[
        ("Greece", "Government Revenue"), "Available Observations"
    ] == 1

    # Verify public debt availability for Greece
    assert result.loc[
        ("Greece", "Public Debt"), "Availability (%)"
    ] == 100.0

    # Verify that missing years are excluded from historical coverage
    assert result.loc[
        ("Greece", "Government Revenue"), "First Available Year"
    ] == 1981

    assert result.loc[
        ("France", "Public Debt"), "Last Available Year"
    ] == 1980


def test_invalid_indicator():
    """Verify that invalid economic indicators raise a ValueError."""

    df = pd.DataFrame({
        "country": ["France", "France"],
        "year": [1980, 1981],
        "rev": [40.0, 41.0],
        "GG_debt": [1, 1]
    })

    # Verify that government coverage variables are rejected
    with pytest.raises(ValueError, match="Invalid economic indicators"):
        check_data_availability(df, ["rev", "GG_debt"])

# ============================================================
# TEST: AVAILABILITY FLAGS
# ============================================================

def test_availability_flags():
    """
    Verify that the helper correctly identifies available
    and missing observations for multiple indicators.
    """

    # Create a dataset with different missing observations
    data = pd.DataFrame({
        "d": [60.0, None, 80.0],
        "rev": [40.0, 41.0, None]
    })

    # Calculate availability for both indicators
    result = get_availability_flags(
        data,
        indicators=["d", "rev"]
    )

    # Expected availability for public debt
    assert result["d"].tolist() == [True, False, True]

    # Expected availability for government revenue
    assert result["rev"].tolist() == [True, True, False]


# ============================================================
# TEST: SINGLE INDICATOR STRING
# ============================================================
def test_availability_flags_single_indicator():

    data = pd.DataFrame({
        "d": [100.0, None, 120.0]
    })

    result = get_availability_flags(
        data,
        indicators="d"
    )

    assert isinstance(result, pd.DataFrame)

    assert result.columns.tolist() == ["d"]

    assert result["d"].tolist() == [True, False, True]
# ============================================================
# TEST: INDEPENDENT AND JOINT AVAILABILITY
# ============================================================

def test_independent_and_joint_availability():
    """
    Verify that availability flags can be combined
    using independent or joint selection criteria.
    """

    data = pd.DataFrame({
        "d": [60.0, None, 80.0, None],
        "rev": [40.0, 41.0, None, None]
    })

    # Identify available observations for each indicator
    flags = get_availability_flags(
        data,
        indicators=["d", "rev"]
    )

    # Independent mode requires at least one available indicator
    independent_mask = flags.any(axis=1)

    # Joint mode requires all selected indicators to be available
    joint_mask = flags.all(axis=1)

    # Expected results
    assert independent_mask.tolist() == [
        True, True, True, False
    ]

    assert joint_mask.tolist() == [
        True, False, False, False
    ]

def test_availability_output_columns():

    data = pd.DataFrame({
        "year": [2000, 2001, 2002],
        "d": [100.0, None, 120.0]
    })

    result = check_data_availability(
        data,
        indicators="d"
    )

    assert result.columns.tolist() == [
        "Availability (%)",
        "Available Observations",
        "Missing Observations",
        "First Available Year",
        "Last Available Year"
    ]