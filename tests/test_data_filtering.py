import pandas as pd
import pytest

from src.data_filtering import filter_by_country


from src.data_filtering import filter_by_availability

from src.data_filtering import COVERAGE_MAPPING

from src.data_filtering import filter_by_indicator
from src.data_filtering import filter_by_government_coverage

from src.data_filtering import filter_by_comparability
# ============================================================
# TEST DATASETS
# ============================================================


# ============================================================
# FIXTURE 1: COUNTRY FILTERING
# ============================================================

@pytest.fixture
def sample_data():
    """
    Create a small dataset for testing country filtering.

    The dataset contains:
        3 countries: France, Greece, Italy
        3 years: 1980, 1981, 1982
        2 economic indicators:
            rev: Government Revenue
            d: Public Debt

    Each country has one observation per year.

    All economic observations are available.

    This fixture is used to test country selection,
    year ranges, input validation, and preservation
    of the original dataset.
    """

    return pd.DataFrame({

        # Country names
        "country": [
            "France", "France", "France",
            "Greece", "Greece", "Greece",
            "Italy", "Italy", "Italy"
        ],

        # Observation years
        "year": [
            1980, 1981, 1982,
            1980, 1981, 1982,
            1980, 1981, 1982
        ],

        # Government revenue as a percentage of GDP
        "rev": [
            40.0, 41.0, 42.0,
            30.0, 31.0, 32.0,
            35.0, 36.0, 37.0
        ],

        # Public debt as a percentage of GDP
        "d": [
            20.0, 21.0, 22.0,
            25.0, 26.0, 27.0,
            30.0, 31.0, 32.0
        ]
    })


# ============================================================
# FIXTURE 2: DATA AVAILABILITY FILTERING
# ============================================================

@pytest.fixture
def sample_data_availability():
    """
    Create a small dataset for testing availability filtering.

    The dataset contains:
        2 countries: France and Greece
        4 years: 2000, 2001, 2002, 2003
        8 observations in total

        3 economic indicators:
            rev: Government Revenue
            d: Public Debt
            rgc: Real GDP Growth

        2 government coverage columns:
            GG_debt: Government coverage for public debt
            GG_budg: Government coverage for revenue

    Each country has one observation per year.

    Missing values are deliberately included to test
    different availability filtering situations:

        1. All three indicators are available.
        2. Only two indicators are available.
        3. Only one indicator is available.
        4. All three indicators are missing.

    This allows us to test independent and joint
    availability filtering with multiple indicators.

    GDP growth is included because it does not have
    an associated government coverage column.

    Expected results for public debt and revenue:
        Independent mode: 5 observations
        Joint mode: 3 observations
        Public debt only: 4 observations
        Government revenue only: 4 observations

    Expected results for GDP growth:
        GDP growth only: 4 observations

    Expected results for all three indicators:
        Independent mode: 6 observations
        Joint mode: 2 observations

    Government coverage codes are illustrative
    and do not represent verified IMF classifications.
    """

    return pd.DataFrame({

        # ====================================================
        # COUNTRY AND YEAR IDENTIFIERS
        # ====================================================

        # Two countries with four observations each
        "country": [
            "France", "France", "France", "France",
            "Greece", "Greece", "Greece", "Greece"
        ],

        # Four consecutive years for each country
        "year": [
            2000, 2001, 2002, 2003,
            2000, 2001, 2002, 2003
        ],

        # ====================================================
        # ECONOMIC INDICATORS
        # ====================================================

        # Government revenue as a percentage of GDP
        #
        # France:
        # 2000: Available
        # 2001: Missing
        # 2002: Available
        # 2003: Missing
        #
        # Greece:
        # 2000: Available
        # 2001: Missing
        # 2002: Available
        # 2003: Missing

        "rev": [
            45.0, None, 47.0, None,
            40.0, None, 42.0, None
        ],

        # Public debt as a percentage of GDP
        #
        # France:
        # 2000: Available
        # 2001: Available
        # 2002: Missing
        # 2003: Missing
        #
        # Greece:
        # 2000: Available
        # 2001: Missing
        # 2002: Available
        # 2003: Missing

        "d": [
            60.0, 61.0, None, None,
            100.0, None, 105.0, None
        ],

        # Real GDP growth, annual percentage change
        #
        # France:
        # 2000: Available
        # 2001: Available
        # 2002: Missing
        # 2003: Missing
        #
        # Greece:
        # 2000: Available
        # 2001: Available
        # 2002: Missing
        # 2003: Missing
        #
        # Unlike debt and revenue, GDP growth does not
        # require a government coverage classification.

        "rgc": [
            3.5, 2.0, None, None,
            4.0, 3.0, None, None
        ],

        # ====================================================
        # GOVERNMENT COVERAGE INFORMATION
        # ====================================================

        # Coverage classification associated with public debt
        #
        # France has coverage code 1 for all years.
        # Greece has coverage code 0 in 2002 and 2003.
        #
        # These artificial values will help us test
        # government coverage filtering later.

        "GG_debt": [
            1, 1, 1, 1,
            1, 1, 0, 0
        ],

        # Coverage classification associated with revenue
        #
        # Different coverage codes are included to support
        # future government coverage and comparability tests.
        #
        # Coverage codes can exist even when the corresponding
        # economic indicator is missing in this test dataset.

        "GG_budg": [
            1, 1, 1, 1,
            1, 1, 0, 0
        ]
    })


@pytest.fixture
def indicator_data():
    return pd.DataFrame({
        "country": ["Greece", "Greece", "France"],
        "year": [2000, 2001, 2000],
        "rev": [40.0, None, 45.0],
        "exp": [42.0, 43.0, 47.0],
        "d": [100.0, 105.0, 60.0],
        "rgc": [3.0, 4.0, 2.5],
        "GG_budg": [1, 1, 1],
        "GG_debt": [1, 0, 1],
        "extra_column": [10, 20, 30]
    })


# ============================================================
# TEST 1: SINGLE COUNTRY
# ============================================================

def test_filter_single_country(sample_data):
    """
    Verify that filtering by one country returns
    only observations belonging to that country.
    """

    # Select France between 1980 and 1982
    result = filter_by_country(
        sample_data,
        country="France",
        start=1980,
        end=1982
    )

    # The result should contain only France
    assert result["country"].unique().tolist() == ["France"]

    # France has three observations
    assert len(result) == 3


# ============================================================
# TEST 2: MULTIPLE COUNTRIES
# ============================================================

def test_filter_multiple_countries(sample_data):
    """
    Verify that filtering accepts multiple countries.

    Expected:
        France and Greece are retained.
        Italy is excluded.
    """

    # Select France and Greece
    result = filter_by_country(
        sample_data,
        country=["France", "Greece"],
        start=1980,
        end=1982
    )

    # Verify that both requested countries are present
    assert set(result["country"]) == {
        "France",
        "Greece"
    }

    # Each country has three observations
    assert len(result) == 6

    # Italy should not appear
    assert "Italy" not in result["country"].values


# ============================================================
# TEST 3: THREE COUNTRIES
# ============================================================

def test_filter_three_countries(sample_data):
    """
    Verify that the function supports more than two countries.
    """

    # Select all three countries
    result = filter_by_country(
        sample_data,
        country=["France", "Greece", "Italy"],
        start=1980,
        end=1982
    )

    # All three countries should be present
    assert result["country"].nunique() == 3

    # Each country has three observations
    assert len(result) == 9


# ============================================================
# TEST 4: YEAR RANGE
# ============================================================

def test_filter_year_range(sample_data):
    """
    Verify that the function includes only years
    within the requested period.

    Both the starting and ending years should be included.
    """

    result = filter_by_country(
        sample_data,
        country=["France", "Greece"],
        start=1981,
        end=1982
    )

    # Only 1981 and 1982 should be retained
    assert set(result["year"]) == {1981, 1982}

    # Two countries and two years produce four observations
    assert len(result) == 4


# ============================================================
# TEST 5: PRESERVE ORIGINAL COLUMNS
# ============================================================

def test_preserve_columns(sample_data):
    """
    Verify that filtering preserves all original columns.

    Filtering by country should not remove economic indicators.
    """

    result = filter_by_country(
        sample_data,
        country="France",
        start=1980,
        end=1982
    )

    # Check that the resulting dataset has the same columns
    assert result.columns.tolist() == sample_data.columns.tolist()

    # Verify that the indicator values remain unchanged
    assert result["rev"].tolist() == [40.0, 41.0, 42.0]
    assert result["d"].tolist() == [20.0, 21.0, 22.0]


# ============================================================
# TEST 6: ORIGINAL DATAFRAME UNCHANGED
# ============================================================

def test_original_data_unchanged(sample_data):
    """
    Verify that filtering does not modify the original DataFrame.

    This is important because we will eventually apply
    several filtering functions sequentially.
    """

    # Create an independent copy of the original dataset
    original_data = sample_data.copy(deep=True)

    # Apply the country filter
    result = filter_by_country(
        sample_data,
        country="France",
        start=1980,
        end=1981
    )

    # Verify that the original dataset is unchanged
    pd.testing.assert_frame_equal(
        sample_data,
        original_data
    )

    # Verify that the filtered dataset is independent
    result.loc[0, "rev"] = 999

    # The original France observation should remain unchanged
    assert sample_data.loc[0, "rev"] == 40.0


# ============================================================
# TEST 7: INVALID COUNTRY
# ============================================================

def test_invalid_country(sample_data):
    """
    Verify that requesting a country not present
    in the dataset raises a ValueError.
    """

    # Atlantis does not exist in the sample dataset
    with pytest.raises(
        ValueError,
        match="Countries not found"
    ):

        filter_by_country(
            sample_data,
            country=["France", "Atlantis"],
            start=1980,
            end=1982
        )


# ============================================================
# TEST 8: DUPLICATE COUNTRIES
# ============================================================

def test_duplicate_countries(sample_data):
    """
    Verify that duplicate country names are rejected.

    This prevents ambiguous country selections.
    """

    with pytest.raises(
        ValueError,
        match="duplicates"
    ):

        filter_by_country(
            sample_data,
            country=["France", "France"],
            start=1980,
            end=1982
        )


# ============================================================
# TEST 9: EMPTY COUNTRY LIST
# ============================================================

def test_empty_country_list(sample_data):
    """
    Verify that an empty country selection is rejected.

    At least one country must be provided.
    """

    with pytest.raises(
        ValueError,
        match="At least one country"
    ):

        filter_by_country(
            sample_data,
            country=[],
            start=1980,
            end=1982
        )


# ============================================================
# TEST 10: INVALID COUNTRY INPUT TYPE
# ============================================================

def test_invalid_country_type(sample_data):
    """
    Verify that country names must be strings.

    The function should reject lists containing
    invalid country types.
    """

    with pytest.raises(
        TypeError,
        match="All country names must be strings"
    ):

        filter_by_country(
            sample_data,
            country=["France", 123],
            start=1980,
            end=1982
        )


# ============================================================
# TEST 11: INVALID YEAR RANGE
# ============================================================

def test_invalid_year_range(sample_data):
    """
    Verify that the starting year cannot be
    greater than the ending year.
    """

    with pytest.raises(
        ValueError,
        match="Start year cannot be greater than end year"
    ):

        filter_by_country(
            sample_data,
            country="France",
            start=1982,
            end=1980
        )


# ============================================================
# TEST 12: INVALID YEAR INPUT TYPE
# ============================================================

def test_invalid_year_type(sample_data):
    """
    Verify that year boundaries must be integers or None.
    """

    with pytest.raises(
        TypeError,
        match="Start year must be an integer or None"
    ):
        filter_by_country(
            sample_data,
            country="France",
            start="1980",
            end=1982
        )
def test_invalid_end_year_type(sample_data):

    with pytest.raises(
        TypeError,
        match="End year must be an integer or None"
    ):
        filter_by_country(
            sample_data,
            country="France",
            start=1980,
            end="1982"
        )

def test_filter_country_no_year_limits(sample_data):

    result = filter_by_country(
        sample_data,
        country="France"
    )

    assert result["year"].tolist() == [1980, 1981, 1982]


def test_filter_country_start_only(sample_data):

    result = filter_by_country(
        sample_data,
        country="France",
        start=1981
    )

    assert result["year"].tolist() == [1981, 1982]


def test_filter_country_end_only(sample_data):

    result = filter_by_country(
        sample_data,
        country="France",
        end=1981
    )

    assert result["year"].tolist() == [1980, 1981]


# ============================================================
# TEST 13: AVAILABILITY FILTER WITH A SINGLE INDICATOR
# ============================================================

def test_filter_availability_single_indicator(sample_data_availability):
    """
    Verify that filtering by a single indicator returns
    only observations where that indicator is available.

    We use public debt (d).

    Expected results:
        4 observations with available public debt data.

    The retained observations should be:
        France, 2000
        France, 2001
        Greece, 2000
        Greece, 2002
    """

    # Step 1: Filter the dataset for available public debt
    test_data = filter_by_availability(
        sample_data_availability,
        indicators="d"
    )

    # Step 2: Verify that exactly four observations remain
    assert test_data.shape[0] == 4

    # Step 3: Verify that every retained observation
    # contains an available public debt value
    assert test_data["d"].notna().all()

    # Step 4: Verify that the correct observations were retained
    expected_observations = {
        ("France", 2000),
        ("France", 2001),
        ("Greece", 2000),
        ("Greece", 2002)
    }

    actual_observations = set(
        zip(test_data["country"], test_data["year"])
    )
    assert actual_observations == expected_observations
# ============================================================
# TEST 14: INDEPENDENT AVAILABILITY WITH MULTIPLE INDICATORS
# ============================================================

def test_filter_availability_independent(sample_data_availability):
    """
    Verify that independent availability filtering retains
    observations where at least one selected indicator is available.

    Indicators examined:
        d: Public Debt
        rev: Government Revenue

    Expected results:
        6 observations should be retained.
    """

    # Step 1: Apply independent availability filtering.
    # An observation is retained if at least one of the
    # selected indicators contains an available value.

    test_data = filter_by_availability(
        sample_data_availability,
        indicators=["d", "rev"],
        mode="independent"
    )

    # Step 2: Verify that exactly five observations remain.
    assert test_data.shape[0] == 5

    # Step 3: Verify that every retained row has at least
    # one available indicator.
    #
    # [["d", "rev"]] selects the two indicator columns.
    #
    # .notna() returns a Boolean DataFrame:
    #     True  means the value is available.
    #     False means the value is missing.
    #
    # .any(axis=1) checks each row horizontally and returns
    # True if at least one of the two indicators is available.
    #
    # .all() checks that EVERY retained row satisfies
    # the previous condition.

    assert test_data[["d", "rev"]].notna().any(axis=1).all()

    # Step 4: Define the country and year combinations
    # that should remain after filtering.
    #
    # France 2001 is retained because debt is available.
    # France 2002 is retained because revenue is available.
    # Greece 2001 is excluded because both are missing.

    expected_observations = {
        ("France", 2000),
        ("France", 2001),
        ("France", 2002),
        ("Greece", 2000),
        ("Greece", 2002)
    }

    # Step 5: Extract the country and year combinations
    # from the filtered DataFrame.
    #
    # zip() pairs each country with its corresponding year.
    #
    # set() creates a collection of unique pairs.
    # Using a set allows us to compare observations
    # without depending on their order.

    actual_observations = set(
        zip(test_data["country"], test_data["year"])
    )

    # Step 6: Verify that the filter retained exactly
    # the expected country and year combinations.

    assert actual_observations == expected_observations
# ============================================================
# TEST 15: JOINT AVAILABILITY WITH MULTIPLE INDICATORS
# ============================================================

def test_filter_availability_joint(sample_data_availability):
    """
    Verify that joint availability filtering retains only
    observations where ALL selected indicators are available.

    Indicators examined:
        d: Public Debt
        rev: Government Revenue
        
    Expected results:
        3 observations should be retained.

    The retained observations should be:
        France, 2000
        Greece, 2000
        Greece, 2002

    All other observations should be excluded because
    at least one of the selected indicators is missing.
    """

    # Step 1: Apply joint availability filtering.
    # An observation is retained only if BOTH public debt
    # and government revenue contain available values.

    test_data = filter_by_availability(
        sample_data_availability,
        indicators=["d", "rev"],
        mode="joint"
    )

    # Step 2: Verify that exactly three observations remain.

    assert test_data.shape[0] == 3

    # Step 3: Verify that every retained row contains
    # available values for BOTH indicators.
    #
    # [["d", "rev"]] selects the two indicator columns.
    #
    # .notna() returns a Boolean DataFrame:
    #     True  means the value is available.
    #     False means the value is missing.
    #
    # .all(axis=1) checks each row horizontally and returns
    # True only if BOTH indicators are available.
    #
    # The final .all() verifies that EVERY retained row
    # satisfies the joint availability condition.

    assert test_data[["d", "rev"]].notna().all(axis=1).all()

    # Step 4: Define the country and year combinations
    # that should remain after filtering.
    #
    # France 2001 is excluded because revenue is missing.
    # France 2002 is excluded because public debt is missing.
    # Greece 2001 is excluded because both are missing.

    expected_observations = {
        ("France", 2000),
        ("Greece", 2000),
        ("Greece", 2002)
    }

    # Step 5: Extract the actual country and year combinations
    # from the filtered DataFrame.
    #
    # zip() pairs each country with its corresponding year.
    #
    # set() converts these pairs into a collection of unique
    # observations, allowing comparison regardless of row order.

    actual_observations = set(
        zip(test_data["country"], test_data["year"])
    )

    # Step 6: Verify that the retained observations
    # match exactly those we expected.

    assert actual_observations == expected_observations


# ============================================================
# TEST 16: PRESERVE ALL COLUMNS DURING AVAILABILITY FILTERING
# ============================================================

def test_filter_availability_preserve_columns(sample_data_availability):
    """
    Verify that availability filtering preserves all original
    columns when keep_all_columns=True.

    Indicator examined:
        d: Public Debt

    Expected results:
        4 observations should be retained.

    All original columns should remain in the filtered dataset:
        country
        year
        rev
        d
        GG_debt
        GG_budg

    This is important because other filtering functions
    may need columns that were not used in the current filter.
    """

    # Step 1: Filter observations based on public debt availability.
    #
    # keep_all_columns=True tells the function to preserve
    # every column from the original dataset, even if that
    # column was not used to determine which rows to retain.

    test_data = filter_by_availability(
        sample_data_availability,
        indicators="d",
        keep_all_columns=True
    )

    # Step 2: Verify that exactly four observations remain.
    #
    # Our fixture contains six observations, but two have
    # missing public debt values and should be excluded.

    assert test_data.shape[0] == 4

    # Step 3: Extract the column names from the filtered dataset.
    #
    # .columns returns the DataFrame's column labels.
    # .tolist() converts these labels into a Python list.

    expected_columns = test_data.columns.tolist()

    # Step 4: Extract the column names from the original dataset.
    #
    # We will compare these with the filtered dataset
    # to check that no columns were removed.

    original_columns = sample_data_availability.columns.tolist()

    # Step 5: Verify that both lists of column names are identical.
    #
    # == checks whether the lists contain exactly the same
    # elements in the same order.
    #
    # This ensures that the filter preserves every original
    # column and maintains the original column ordering.

    assert expected_columns == original_columns

# ============================================================
# TEST 17: AVAILABILITY FILTER WITH SELECTED COLUMNS ONLY
# ============================================================

def test_filter_availability_selected_columns(sample_data_availability):
    """
    Verify that availability filtering retains only the
    necessary columns when keep_all_columns=False.

    Indicator examined:
        d: Public Debt

    Expected results:
        4 observations should be retained.

    The resulting DataFrame should contain exactly 4 columns:
        country: Country name
        year: Observation year
        d: Public Debt
        GG_debt: Government coverage associated with public debt

    Government revenue (rev) and its associated coverage
    column (GG_budg) should be excluded.

    This ensures that the function removes unnecessary columns
    while preserving the information required for subsequent
    government coverage and comparability analysis.
    """

    # Step 1: Filter observations based on public debt availability.
    #
    # indicators="d" selects public debt as the indicator.
    #
    # keep_all_columns=False tells the function to retain
    # only the selected indicator, its associated government
    # coverage column, and the country and year identifiers.

    test_data = filter_by_availability(
        sample_data_availability,
        indicators="d",
        keep_all_columns=False
    )

    # Step 2: Verify that exactly four observations remain.
    #
    # The original fixture contains six observations.
    # Two have missing public debt values and should be removed.
   

    assert test_data.shape[0] == 4

    # Step 3: Verify that exactly four columns remain.

    assert test_data.shape[1] == 4

    # Step 4: Define the columns we expect the filter to retain.
    #
    # GG_debt is preserved because it contains the government
    # coverage information associated with public debt.
    #
    # rev and GG_budg should not appear because government
    # revenue was not selected.

    expected_columns = [
        "country",
        "year",
        "d",
        "GG_debt"
    ]

    # Step 5: Compare the actual columns with the expected columns.
    assert test_data.columns.tolist() == expected_columns

# ============================================================
# TEST 18: AVAILABILITY FILTER WITH SELECTED COLUMNS ONLY
# ============================================================

def test_filter_availability_multiple_selected_columns(sample_data_availability):
    """
    Verify that availability filtering retains only the
    necessary columns when keep_all_columns=False with multiple indicators

    Indicators examined:
        d: Public Debt
        rev: Government revenue

    Expected results:
        5 observations should be retained.
    """

    # Step 1: Filter observations 
    test_data = filter_by_availability(
        sample_data_availability,
        indicators=["d","rev"],mode = "independent",
        keep_all_columns=False
    )
    # Step 2: Verify that exactly 5 observations remain.
    assert test_data.shape[0] == 5
    # Step 3: Verify that exactly 6 columns remain.
    assert test_data.shape[1] == 6
    # Step 4: Compare the actual columns with the expected columns.
    assert test_data.columns.tolist() == [
        "country",
        "year",
        "d",
        "rev",
        "GG_debt",
        "GG_budg"
    ]
# ============================================================
# TEST 19: AVAILABILITY with no coverage
# ============================================================

def test_filter_availability_no_coverage(sample_data_availability): 
    test_data = filter_by_availability(sample_data_availability,indicators = "rgc", keep_all_columns = False)
    assert test_data.shape[0] == 4
    assert test_data.shape[1] == 3
    assert test_data.columns.tolist() == ["country","year","rgc"]
# ============================================================
# TEST 20: AVAILABILITY with mixed indicators
# ============================================================

def test_filter_availability_mixed_indicators(sample_data_availability): 
    test_data = filter_by_availability(sample_data_availability,indicators = ["d","rgc"], keep_all_columns = False)
    assert test_data.shape[0] == 5
    assert test_data.shape[1] == 5
    assert test_data.columns.tolist() == ["country","year","d","rgc","GG_debt"]


# ============================================================
# TEST 21: INVALID ECONOMIC INDICATOR
# ============================================================

def test_filter_availability_invalid_indicator(sample_data_availability):
    """
    Verify that the availability filter raises a ValueError
    when an unsupported economic indicator is requested.

    Indicator examined:
        unemployment: Not included in ECONOMIC_INDICATORS

    Expected result:
        The function raises a ValueError with a message
        indicating that the selected indicator is invalid.

    This prevents users from requesting indicators
    that are not supported by our filtering function.
    """

    # Step 1: Verify that the function raises a ValueError.
    # match checks that the error message contains
    # the text "Invalid indicators:".

    with pytest.raises(
        ValueError,
        match="Invalid indicators:"
    ):

        # Step 2: Attempt to filter using an invalid indicator.
        filter_by_availability(
            sample_data_availability,
            indicators="unemployment"
        )
# ============================================================
# TEST 22: INVALID filtering mode 
# ============================================================

def test_filter_availability_invalid_mode(sample_data_availability):
    """
    Verify that the availability filter raises a ValueError
    when an unsupported mode is requested.

    mode examined: combined 

    Expected result:
        The function raises a ValueError with a message
    """

    # Step 1: Verify that the function raises a ValueError.
    with pytest.raises(
        ValueError,
        match="Mode must be 'independent' or 'joint"
    ):

        # Step 2: Attempt to filter using an invalid mode.
        filter_by_availability(
            sample_data_availability, indicators=["d","rev"],
            mode="combined"
        )
# ============================================================
# TEST 23: INVALID KEEP_ALL_COLUMNS TYPE
# ============================================================

def test_filter_availability_invalid_keep_all_columns(sample_data_availability):
    """
    Verify that keep_all_columns accepts only Boolean values.

    Expected result:
        A TypeError is raised when a string is provided
        instead of True or False.
    """

    # The string "False" is not the same as the Boolean False.
    # The function should reject this incorrect input type.

    with pytest.raises(
        TypeError,
        match="keep_all_columns must be True or False"
    ):
        filter_by_availability(
            sample_data_availability,
            indicators="d",
            keep_all_columns="False"
        )


# ============================================================
# TEST 24: INVALID INDICATOR INPUT TYPE
# ============================================================

def test_filter_availability_invalid_indicator_type(sample_data_availability):
    """
    Verify that indicators must be provided as:
        A string
        A list
        A tuple
        None

    Expected result:
        A TypeError is raised when an integer is provided.
    """

    # The integer 123 is not a valid indicator selection.
    # The function should reject it before attempting
    # to examine the dataset.

    with pytest.raises(
        TypeError,
        match="Indicators must be a string, list, tuple, or None"
    ):
        filter_by_availability(
            sample_data_availability,
            indicators=123
        )


# ============================================================
# TEST 25: EMPTY INDICATOR LIST
# ============================================================

def test_filter_availability_empty_indicators(sample_data_availability):
    """
    Verify that the function rejects an empty indicator list.

    Expected result:
        A ValueError is raised because at least one
        economic indicator must be selected.
    """

    # An empty list is a valid Python list.
    # However, it does not contain any indicators.
    #
    # Therefore, this is a ValueError rather than a TypeError.

    with pytest.raises(
        ValueError,
        match="At least one indicator is required"
    ):
        filter_by_availability(
            sample_data_availability,
            indicators=[]
        )


# ============================================================
# TEST 26: INDICATOR COLUMN MISSING FROM DATASET
# ============================================================

def test_filter_availability_missing_column(sample_data_availability):
    """
    Verify that the function rejects a supported indicator
    when its corresponding column is missing from the dataset.

    Indicator examined:
        exp: Government Expenditure

    Expected result:
        A ValueError is raised because the fixture
        does not contain an exp column.
    """

    # "exp" is a supported IMF economic indicator.
    #
    # However, our test fixture does not contain
    # the corresponding column.
    #
    # This differs from Test 21, where the indicator
    # itself was not supported.

    with pytest.raises(
        ValueError,
        match="Missing columns:"
    ):
        filter_by_availability(
            sample_data_availability,
            indicators="exp"
        )


# ============================================================
# TEST 27: ORIGINAL DATAFRAME UNCHANGED
# ============================================================

def test_filter_availability_original_unchanged(sample_data_availability):
    """
    Verify that availability filtering does not modify
    the original DataFrame.

    Expected results:
        The original dataset remains unchanged.
        Modifying the filtered result does not alter
        the original dataset.

    This is important because our project will apply
    several filtering functions sequentially.
    """

    # Step 1: Create an independent copy of the original data.
    #
    # deep=True ensures that we create a separate DataFrame
    # containing the same original values.

    original_data = sample_data_availability.copy(deep=True)

    # Step 2: Apply availability filtering.

    test_data = filter_by_availability(
        sample_data_availability,
        indicators="d",
        keep_all_columns=False
    )

    # Step 3: Verify that filtering did not modify the input.
    #
    # assert_frame_equal compares the two DataFrames,
    # including their values, indexes, and column types.

    pd.testing.assert_frame_equal(
        sample_data_availability,
        original_data
    )

    # Step 4: Modify one value in the filtered DataFrame.
    #
    # This checks whether the result is independent
    # of the original dataset.

    test_data.iloc[0, test_data.columns.get_loc("d")] = 999.0

    # Step 5: Verify that the original dataset was not modified.

    pd.testing.assert_frame_equal(
        sample_data_availability,
        original_data
    )


# ============================================================
# TEST 28: DEFAULT INDEPENDENT MODE
# ============================================================

def test_filter_availability_default_mode(sample_data_availability):
    """
    Verify that independent filtering is the default behavior.

    Expected result:
        Selecting debt and revenue without specifying
        a mode retains five observations.

    This ensures that the function uses independent
    availability unless joint availability is requested.
    """

    # Step 1: Apply filtering without providing mode.
    #
    # The function should automatically use
    # mode="independent".

    test_data = filter_by_availability(
        sample_data_availability,
        indicators=["d", "rev"]
    )

    # Step 2: Verify that five observations remain.

    assert test_data.shape[0] == 5

    # Step 3: Verify that every retained observation
    # has at least one available economic indicator.

    assert test_data[["d", "rev"]].notna().any(axis=1).all()

    # Step 4: Compare the default result with an
    # explicit independent filtering operation.

    expected_data = filter_by_availability(
        sample_data_availability,
        indicators=["d", "rev"],
        mode="independent"
    )

    pd.testing.assert_frame_equal(
        test_data,
        expected_data
    )


# ============================================================
# TEST 29: ALL THREE INDICATORS
# ============================================================

def test_filter_availability_three_indicators(sample_data_availability):
    """
    Verify that independent and joint availability filtering
    work correctly when three indicators are selected.

    Indicators examined:
        d: Public Debt
        rev: Government Revenue
        rgc: Real GDP Growth

    Expected results:
        Independent mode: 6 observations
        Joint mode: 2 observations

    The fixture contains two observations in 2003
    where all three indicators are missing.
    """

    # Step 1: Select all three indicators.

    indicators = ["d", "rev", "rgc"]

    # Step 2: Apply independent availability filtering.
    #
    # An observation is retained when at least
    # one of the three indicators is available.

    independent_data = filter_by_availability(
        sample_data_availability,
        indicators=indicators,
        mode="independent"
    )

    # Step 3: Apply joint availability filtering.
    #
    # An observation is retained only when
    # all three indicators are available.

    joint_data = filter_by_availability(
        sample_data_availability,
        indicators=indicators,
        mode="joint"
    )

    # Step 4: Verify the expected numbers of observations.

    assert independent_data.shape[0] == 6
    assert joint_data.shape[0] == 2

    # Step 5: Verify independent availability.
    #
    # Every retained row must contain at least
    # one available economic indicator.

    assert independent_data[indicators].notna().any(axis=1).all()

    # Step 6: Verify joint availability.
    #
    # Every retained row must contain available
    # observations for all three indicators.

    assert joint_data[indicators].notna().all(axis=1).all()

    # Step 7: Verify that the independent filter
    # retains exactly the expected observations.

    expected_independent = {
        ("France", 2000),
        ("France", 2001),
        ("France", 2002),
        ("Greece", 2000),
        ("Greece", 2001),
        ("Greece", 2002)
    }

    actual_independent = set(
        zip(
            independent_data["country"],
            independent_data["year"]
        )
    )

    assert actual_independent == expected_independent

    # Step 8: Verify that the joint filter
    # retains exactly the expected observations.

    expected_joint = {
        ("France", 2000),
        ("Greece", 2000)
    }

    actual_joint = set(
        zip(
            joint_data["country"],
            joint_data["year"]
        )
    )

    assert actual_joint == expected_joint

# ============================================================
# TESTS: FILTER BY INDICATOR
# ============================================================


def test_filter_by_indicator_single(indicator_data):
    """Selecting one indicator preserves identifiers and coverage."""

    result = filter_by_indicator(
        indicator_data,
        indicators="d"
    )

    assert result.columns.tolist() == [
        "country",
        "year",
        "d",
        "GG_debt"
    ]

    assert len(result) == 3


def test_filter_by_indicator_multiple(indicator_data):
    """Multiple indicators are retained in the requested order."""

    result = filter_by_indicator(
        indicator_data,
        indicators=["d", "rgc", "rev"]
    )

    assert result.columns.tolist() == [
        "country",
        "year",
        "d",
        "rgc",
        "rev",
        "GG_debt",
        "GG_budg"
    ]


def test_filter_by_indicator_default(indicator_data):
    """None selects all recognized indicators present in the data."""

    result = filter_by_indicator(indicator_data)

    assert result.columns.tolist() == [
        "country",
        "year",
        "rev",
        "exp",
        "d",
        "rgc",
        "GG_budg",
        "GG_debt"
    ]

    assert "extra_column" not in result.columns


def test_filter_by_indicator_tuple(indicator_data):
    """A tuple of indicators is accepted."""

    result = filter_by_indicator(
        indicator_data,
        indicators=("rev", "d")
    )

    assert result.columns.tolist() == [
        "country",
        "year",
        "rev",
        "d",
        "GG_budg",
        "GG_debt"
    ]


def test_filter_by_indicator_preserves_missing_values(indicator_data):
    """Selecting indicators does not remove missing observations."""

    result = filter_by_indicator(
        indicator_data,
        indicators="rev"
    )

    assert len(result) == len(indicator_data)

    assert pd.isna(result.loc[1, "rev"])


def test_filter_by_indicator_preserves_rows(indicator_data):
    """The function preserves observation order and row indices."""

    result = filter_by_indicator(
        indicator_data,
        indicators=["d", "rgc"]
    )

    assert result.index.equals(indicator_data.index)

    assert result["country"].tolist() == (
        indicator_data["country"].tolist()
    )

    assert result["year"].tolist() == (
        indicator_data["year"].tolist()
    )


def test_filter_by_indicator_original_unchanged(indicator_data):
    """The original DataFrame remains unchanged."""

    original = indicator_data.copy(deep=True)

    result = filter_by_indicator(
        indicator_data,
        indicators="d"
    )

    result.loc[0, "d"] = 999.0

    pd.testing.assert_frame_equal(
        indicator_data,
        original
    )


def test_filter_by_indicator_invalid_name(indicator_data):
    """Unsupported indicators raise ValueError."""

    with pytest.raises(ValueError, match="Invalid indicators"):
        filter_by_indicator(
            indicator_data,
            indicators=["d", "invalid_indicator"]
        )


def test_filter_by_indicator_missing_column(indicator_data):
    """Explicitly requested indicators must exist in the DataFrame."""

    with pytest.raises(ValueError, match="Missing columns"):
        filter_by_indicator(
            indicator_data,
            indicators="pb"
        )


def test_filter_by_indicator_empty_list(indicator_data):
    """An empty indicator selection raises ValueError."""

    with pytest.raises(ValueError):
        filter_by_indicator(
            indicator_data,
            indicators=[]
        )


def test_filter_by_indicator_invalid_type(indicator_data):
    """Unsupported input types raise TypeError."""

    with pytest.raises(TypeError):
        filter_by_indicator(
            indicator_data,
            indicators=123
        )


def test_filter_by_indicator_duplicate_indicators(indicator_data):
    """Duplicate indicator selections are rejected."""

    with pytest.raises(ValueError, match="duplicates"):
        filter_by_indicator(
            indicator_data,
            indicators=["d", "d"]
        )


def test_filter_by_indicator_no_available_indicators():
    """Default selection fails if no recognized indicators exist."""

    data = pd.DataFrame({
        "country": ["Greece"],
        "year": [2000],
        "unknown": [100]
    })

    with pytest.raises(ValueError):
        filter_by_indicator(data)


def test_filter_by_indicator_missing_coverage_column(indicator_data):
    """The function works when a coverage column is absent."""

    data = indicator_data.drop(columns="GG_debt")

    result = filter_by_indicator(
        data,
        indicators="d"
    )

    assert result.columns.tolist() == [
        "country",
        "year",
        "d"
    ]


def test_filter_by_indicator_without_identifiers():
    """Missing country and year columns are tolerated."""

    data = pd.DataFrame({
        "d": [100.0, 105.0],
        "rgc": [3.0, 4.0]
    })

    result = filter_by_indicator(
        data,
        indicators=["d", "rgc"]
    )

    assert result.columns.tolist() == [
        "d",
        "rgc"
    ]


def test_filter_by_indicator_empty_dataframe():
    """An empty DataFrame with valid columns returns an empty result."""

    data = pd.DataFrame({
        "country": pd.Series(dtype="object"),
        "year": pd.Series(dtype="int64"),
        "d": pd.Series(dtype="float64"),
        "GG_debt": pd.Series(dtype="float64")
    })

    result = filter_by_indicator(
        data,
        indicators="d"
    )

    assert result.empty

    assert result.columns.tolist() == [
        "country",
        "year",
        "d",
        "GG_debt"
    ]

@pytest.fixture
def coverage_data():
    return pd.DataFrame({
        "country": ["Greece", "Greece", "France", "France"],
        "year": [2000, 2001, 2000, 2001],
        "rev": [40.0, 42.0, 45.0, 46.0],
        "d": [100.0, 105.0, 60.0, 62.0],
        "rgc": [3.0, 4.0, 2.0, 2.5],
        "GG_budg": [1, 0, 1, 0],
        "GG_debt": [1, 1, 0, 0]
    })


def test_filter_coverage_general_budget(coverage_data):

    result = filter_by_government_coverage(
        coverage_data,
        coverage_column="GG_budg",
        government_level="General"
    )

    assert len(result) == 2
    assert (result["GG_budg"] == 1).all()


def test_filter_coverage_central_budget(coverage_data):

    result = filter_by_government_coverage(
        coverage_data,
        coverage_column="GG_budg",
        government_level="Central"
    )

    assert len(result) == 2
    assert (result["GG_budg"] == 0).all()


def test_filter_coverage_general_debt(coverage_data):

    result = filter_by_government_coverage(
        coverage_data,
        coverage_column="GG_debt",
        government_level="General"
    )

    assert len(result) == 2
    assert (result["GG_debt"] == 1).all()


def test_filter_coverage_invalid_column(coverage_data):

    with pytest.raises(ValueError):
        filter_by_government_coverage(
            coverage_data,
            coverage_column="invalid"
        )


def test_filter_coverage_missing_column(coverage_data):

    data = coverage_data.drop(columns="GG_debt")

    with pytest.raises(ValueError):
        filter_by_government_coverage(
            data,
            coverage_column="GG_debt"
        )


def test_filter_coverage_invalid_level(coverage_data):

    with pytest.raises(ValueError):
        filter_by_government_coverage(
            coverage_data,
            government_level="Regional"
        )


def test_filter_coverage_preserves_columns(coverage_data):

    result = filter_by_government_coverage(
        coverage_data,
        coverage_column="GG_budg"
    )

    assert result.columns.tolist() == coverage_data.columns.tolist()


def test_filter_coverage_original_unchanged(coverage_data):

    original = coverage_data.copy(deep=True)

    filter_by_government_coverage(
        coverage_data,
        coverage_column="GG_debt"
    )

    pd.testing.assert_frame_equal(coverage_data, original)


def test_filter_coverage_missing_values(coverage_data):

    data = coverage_data.copy()
    data.loc[0, "GG_budg"] = None

    result = filter_by_government_coverage(
        data,
        coverage_column="GG_budg",
        government_level="General"
    )

    assert len(result) == 1
    assert result["year"].iloc[0] == 2000
    assert result["country"].iloc[0] == "France"



@pytest.fixture
def comparability_data():
    return pd.DataFrame({
        "country": [
            "Greece", "Greece", "Greece",
            "France", "France", "France"
        ],
        "year": [2000, 2001, 2002, 2000, 2001, 2002],
        "d": [100.0, 105.0, 110.0, 60.0, 65.0, 70.0],
        "rgc": [3.0, 4.0, None, 2.0, 2.5, 3.0],
        "GG_debt": [1, 1, 1, 1, 0, 1]
    })


def test_comparability_same_coverage(comparability_data):

    result = filter_by_comparability(
        comparability_data,
        indicators="d"
    )

    assert result["year"].unique().tolist() == [2000, 2002]
    assert len(result) == 4


def test_comparability_multiple_indicators(comparability_data):

    result = filter_by_comparability(
        comparability_data,
        indicators=["d", "rgc"]
    )

    assert result["year"].unique().tolist() == [2000]
    assert len(result) == 2


def test_comparability_without_coverage(comparability_data):

    result = filter_by_comparability(
        comparability_data,
        indicators="d",
        require_same_coverage=False
    )

    assert result["year"].unique().tolist() == [2000, 2001, 2002]
    assert len(result) == 6


def test_comparability_single_country(comparability_data):

    result = filter_by_comparability(
        comparability_data,
        indicators="d",
        countries="Greece"
    )

    assert len(result) == 3
    assert result["country"].eq("Greece").all()


def test_comparability_missing_values(comparability_data):

    result = filter_by_comparability(
        comparability_data,
        indicators="rgc"
    )

    assert result["year"].unique().tolist() == [2000, 2001]
    assert len(result) == 4


def test_comparability_missing_year(comparability_data):

    data = comparability_data.loc[
        ~(
            (comparability_data["country"] == "France")
            & (comparability_data["year"] == 2001)
        )
    ]

    result = filter_by_comparability(
        data,
        indicators="rgc"
    )

    assert result["year"].unique().tolist() == [2000]


def test_comparability_missing_coverage(comparability_data):

    data = comparability_data.copy()
    data.loc[0, "GG_debt"] = None

    result = filter_by_comparability(
        data,
        indicators="d"
    )

    assert result["year"].unique().tolist() == [2002]


def test_comparability_invalid_indicator(comparability_data):

    with pytest.raises(ValueError):
        filter_by_comparability(
            comparability_data,
            indicators="invalid"
        )


def test_comparability_missing_country(comparability_data):

    with pytest.raises(ValueError):
        filter_by_comparability(
            comparability_data,
            indicators="d",
            countries=["Greece", "Italy"]
        )


def test_comparability_duplicate_observations(comparability_data):

    data = pd.concat(
        [comparability_data, comparability_data.iloc[[0]]],
        ignore_index=True
    )

    with pytest.raises(ValueError):
        filter_by_comparability(
            data,
            indicators="d"
        )


def test_comparability_original_unchanged(comparability_data):

    original = comparability_data.copy(deep=True)

    filter_by_comparability(
        comparability_data,
        indicators="d"
    )

    pd.testing.assert_frame_equal(comparability_data, original)
