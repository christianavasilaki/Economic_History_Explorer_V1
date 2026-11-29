import pandas as pd

from src.data_availability import (
    ECONOMIC_INDICATORS,
    get_availability_flags
)
from src.government_coverage import COVERAGE_MAPPING

def filter_by_country(data, country, start=None, end=None):
    """
    Filter a dataset by one or multiple countries and a year range.

    Parameters
    ----------
    data : pd.DataFrame
        Dataset containing country and year columns.

    country : str, list, or tuple
        One or multiple countries to select.

    start : int
        First year to include.

    end : int
        Last year to include.

    Returns
    -------
    pd.DataFrame
        Filtered dataset containing the selected countries
        and years, preserving all original columns.
    """

    # Step 1: Normalize the country argument

    if isinstance(country, str):
        countries = [country]

    elif isinstance(country, (list, tuple)):
        countries = list(country)

    else:
        raise TypeError(
            "Country must be a string, list, or tuple."
        )

    # Step 2: Validate the country selection

    # Ensure that at least one country was requested
    if not countries:
        raise ValueError(
            "At least one country must be provided."
        )

    # Ensure that every requested country is a string
    if not all(isinstance(c, str) for c in countries):
        raise TypeError(
            "All country names must be strings."
        )

    # Reject duplicate countries
    if len(countries) != len(set(countries)):
        raise ValueError(
            "Country selection contains duplicates."
        )

    # Step 3: Validate the year range

    if start is not None and not isinstance(start, int):
        raise TypeError(
            "Start year must be an integer or None."
        )

    if end is not None and not isinstance(end, int):
        raise TypeError(
            "End year must be an integer or None."
        )

    if start is not None and end is not None:
        if start > end:
            raise ValueError(
            "Start year cannot be greater than end year."
            )
    
    # Step 4: Validate the required columns

    required_columns = {"country", "year"}

    missing_columns = required_columns - set(data.columns)

    if missing_columns:
        raise ValueError(
            f"Missing columns: {missing_columns}"
        )

    # Step 5: Validate that the selected countries exist

    missing_countries = set(countries) - set(
        data["country"].dropna()
    )

    if missing_countries:
        raise ValueError(
            f"Countries not found: {missing_countries}"
        )

    # Step 6: Filter countries and years

    mask = data["country"].isin(countries)

    if start is not None:
        mask &= data["year"] >= start

    if end is not None:
        mask &= data["year"] <= end

    filtered_data = data.loc[mask].copy()

    # Step 7: Return the filtered dataset

    return filtered_data.sort_values(
        ["country", "year"]
    ).reset_index(drop=True)

def filter_by_availability(
    data,
    indicators=None,
    mode="independent",
    keep_all_columns=True
):
    """
    Filter observations according to economic indicator availability.

    Parameters
    ----------
    data : pd.DataFrame
        Input economic dataset.

    indicators : str, list, tuple, or None
        Economic indicators to examine.
        None selects all eight economic indicators.

    mode : str, default "independent"
        "independent": Keep rows where at least one selected
        indicator is available.

        "joint": Keep rows where every selected
        indicator is available.

    keep_all_columns : bool, default True
        True: Preserve all original columns.

        False: Return only country, year, selected indicators,
        and their corresponding government coverage columns.

    Returns
    -------
    pd.DataFrame
        Filtered dataset containing observations that satisfy
        the selected availability criteria.
    """

    # ========================================================
    # STEP 1: NORMALIZE THE INDICATOR SELECTION
    # ========================================================

    if indicators is None:
        indicators = [
            indicator
            for indicator in ECONOMIC_INDICATORS
            if indicator in data.columns
        ]
    elif isinstance(indicators, str):
        indicators = [indicators]

    elif isinstance(indicators, (list, tuple)):
        indicators = list(indicators)

    else:
        raise TypeError(
            "Indicators must be a string, list, tuple, or None."
        )

    # ========================================================
    # STEP 2: VALIDATE THE INPUTS
    # ========================================================

    if not indicators:
        raise ValueError("At least one indicator is required.")

    # Check for unsupported indicators
    invalid_indicators = [
        indicator
        for indicator in indicators
        if indicator not in ECONOMIC_INDICATORS
    ]

    if invalid_indicators:
        raise ValueError(
            f"Invalid indicators: {invalid_indicators}"
        )

    # Check the availability mode
    if mode not in ("independent", "joint"):
        raise ValueError(
            "Mode must be 'independent' or 'joint'."
        )

    # Check the column selection parameter
    if not isinstance(keep_all_columns, bool):
        raise TypeError(
            "keep_all_columns must be True or False."
        )

    # Verify that all selected indicator columns exist
    missing_columns = set(indicators) - set(data.columns)

    if missing_columns:
        raise ValueError(
            f"Missing columns: {missing_columns}"
        )

    # ========================================================
    # STEP 3: CALCULATE AVAILABILITY
    # ========================================================

    # Reuse the helper from data_availability.py
    # It returns True or False for every observation
    # and every selected indicator.

    availability_flags = get_availability_flags(
        data,
        indicators
    )

    # ========================================================
    # STEP 4: APPLY THE AVAILABILITY CRITERION
    # ========================================================

    if mode == "independent":

        # Keep observations with at least one available indicator
        mask = availability_flags.any(axis=1)

    else:

        # Keep observations where every indicator is available
        mask = availability_flags.all(axis=1)

    # Create a separate DataFrame containing qualifying rows
    filtered_data = data.loc[mask].copy()

    # ========================================================
    # STEP 5: SELECT OUTPUT COLUMNS
    # ========================================================

    if not keep_all_columns:

        # Preserve the identifiers needed for later analysis
        columns = [
            column
            for column in ["country", "year"]
            if column in filtered_data.columns
        ]

        # Include the selected economic indicators
        columns.extend(indicators)

        # Identify relevant government coverage columns
        coverage_columns = [
            COVERAGE_MAPPING[indicator]
            for indicator in indicators
            if indicator in COVERAGE_MAPPING
        ]

        # Add coverage columns that exist in the dataset
        for column in coverage_columns:

            if (
                column in filtered_data.columns
                and column not in columns
            ):
                columns.append(column)

        # Return only the selected columns
        filtered_data = filtered_data[columns].copy()

    # ========================================================
    # STEP 6: RETURN THE FILTERED DATASET
    # ========================================================

    return filtered_data



def filter_by_indicator(data, indicators=None):
    """
    Select economic indicators while preserving identifying columns
    and their corresponding government coverage information.

    Parameters
    ----------
    data : pd.DataFrame
        Input economic dataset.

    indicators : str, list, tuple, or None
        Economic indicators to retain.

        None selects all recognized economic indicators
        available in the input dataset.

    Returns
    -------
    pd.DataFrame
        Dataset containing country, year, selected indicators,
        and their corresponding government coverage columns.

    Notes
    -----
    Missing indicator values are preserved.
    The original DataFrame is not modified.
    """

    # ========================================================
    # STEP 1: NORMALIZE THE INDICATOR SELECTION
    # ========================================================

    if indicators is None:

        # Select all recognized indicators present in the dataset
        indicators = [
            indicator
            for indicator in ECONOMIC_INDICATORS
            if indicator in data.columns
        ]

    elif isinstance(indicators, str):
        indicators = [indicators]

    elif isinstance(indicators, (list, tuple)):
        indicators = list(indicators)

    else:
        raise TypeError(
            "Indicators must be a string, list, tuple, or None."
        )

    # ========================================================
    # STEP 2: VALIDATE THE INDICATORS
    # ========================================================

    if not indicators:
        raise ValueError(
            "At least one economic indicator must be available."
        )

    # Check for unsupported indicators
    invalid_indicators = [
        indicator
        for indicator in indicators
        if indicator not in ECONOMIC_INDICATORS
    ]

    if invalid_indicators:
        raise ValueError(
            f"Invalid indicators: {invalid_indicators}"
        )

    # Reject duplicate indicators
    if len(indicators) != len(set(indicators)):
        raise ValueError(
            "Indicator selection contains duplicates."
        )

    # Verify that explicitly selected indicators exist
    missing_columns = set(indicators) - set(data.columns)

    if missing_columns:
        raise ValueError(
            f"Missing columns: {missing_columns}"
        )

    # ========================================================
    # STEP 3: SELECT IDENTIFYING COLUMNS
    # ========================================================

    columns = [
        column
        for column in ["country", "year"]
        if column in data.columns
    ]

    # ========================================================
    # STEP 4: ADD SELECTED ECONOMIC INDICATORS
    # ========================================================

    columns.extend(indicators)

    # ========================================================
    # STEP 5: INCLUDE GOVERNMENT COVERAGE COLUMNS
    # ========================================================

    for indicator in indicators:

        if indicator in COVERAGE_MAPPING:

            coverage_column = COVERAGE_MAPPING[indicator]

            if (
                coverage_column in data.columns
                and coverage_column not in columns
            ):
                columns.append(coverage_column)

    # ========================================================
    # STEP 6: RETURN THE FILTERED DATASET
    # ========================================================

    return data.loc[:, columns].copy()
def filter_by_government_coverage(
    data,
    coverage_column="GG_budg",
    government_level="General"
):
    """
    Filter observations by government coverage.

    Parameters
    ----------
    data : pd.DataFrame
        Input dataset.

    coverage_column : str
        Either "GG_budg" or "GG_debt".

    government_level : str
        Either "General" or "Central".

    Returns
    -------
    pd.DataFrame
        Observations matching the requested government coverage.
    """

    valid_columns = ["GG_budg", "GG_debt"]

    government_levels = {
        "Central": 0,
        "General": 1
    }

    if coverage_column not in valid_columns:
        raise ValueError(
            f"Coverage column must be one of {valid_columns}"
        )

    if coverage_column not in data.columns:
        raise ValueError(
            f"Column '{coverage_column}' not found in dataset."
        )

    if government_level not in government_levels:
        raise ValueError(
            f"Government level must be one of {list(government_levels)}"
        )

    coverage_code = government_levels[government_level]

    mask = data[coverage_column] == coverage_code

    return data.loc[mask].copy()


def filter_by_comparability(
    data,
    indicators,
    countries=None,
    require_same_coverage=True
):
    """
    Retain years with complete and comparable observations
    across the selected countries.
    """

    if isinstance(indicators, str):
        indicators = [indicators]
    elif isinstance(indicators, (list, tuple)):
        indicators = list(indicators)
    else:
        raise TypeError("Indicators must be a string, list, or tuple.")

    if not indicators:
        raise ValueError("At least one indicator is required.")

    if len(indicators) != len(set(indicators)):
        raise ValueError("Duplicate indicators are not allowed.")

    if not set(indicators).issubset(ECONOMIC_INDICATORS):
        raise ValueError("Invalid economic indicators.")

    if countries is None:
        countries = data["country"].dropna().unique().tolist()
    elif isinstance(countries, str):
        countries = [countries]
    elif isinstance(countries, (list, tuple)):
        countries = list(countries)
    else:
        raise TypeError("Countries must be a string, list, tuple, or None.")

    if not countries or len(countries) != len(set(countries)):
        raise ValueError("Countries must be nonempty and unique.")

    required_columns = ["country", "year"] + indicators

    if require_same_coverage:
        required_columns.extend(
            COVERAGE_MAPPING[indicator]
            for indicator in indicators
            if indicator in COVERAGE_MAPPING
        )

    missing_columns = set(required_columns) - set(data.columns)

    if missing_columns:
        raise ValueError(f"Missing columns: {missing_columns}")

    missing_countries = set(countries) - set(data["country"].dropna())

    if missing_countries:
        raise ValueError(f"Countries not found: {missing_countries}")

    filtered = data.loc[data["country"].isin(countries)].copy()

    if filtered.duplicated(["country", "year"]).any():
        raise ValueError("Duplicate country and year observations found.")

    filtered = filtered.dropna(subset=indicators + ["year"])

    valid_years = (
        filtered.groupby("year")["country"]
        .nunique()
        .loc[lambda counts: counts == len(countries)]
        .index
    )

    filtered = filtered.loc[filtered["year"].isin(valid_years)].copy()

    if require_same_coverage:

        coverage_columns = {
            COVERAGE_MAPPING[indicator]
            for indicator in indicators
            if indicator in COVERAGE_MAPPING
        }

        for column in coverage_columns:

            valid_years = (
                filtered.groupby("year")[column]
                .agg(
                    lambda values: (
                    values.isin([0, 1]).all()
                    and values.nunique() == 1
                    )
            )
        )

            filtered = filtered.loc[
                filtered["year"].isin(
                valid_years.index[valid_years]
            )
        ].copy()

    return filtered.sort_values(["country", "year"]).reset_index(drop=True)