import pandas as pd
# ============================================================
# ECONOMIC INDICATORS
# ============================================================

# IMF economic indicators used throughout the analysis.
# These codes correspond to columns in the original dataset.

ECONOMIC_INDICATORS = [
    "rev",
    "exp",
    "ie",
    "prim_exp",
    "pb",
    "d",
    "rltir",
    "rgc"
]


# Descriptive names for the economic indicators.
# These names are used to make diagnostic reports readable.

INDICATOR_NAMES = {
    "rev": "Government Revenue",
    "exp": "Government Expenditure",
    "ie": "Interest Expenditure",
    "prim_exp": "Primary Expenditure",
    "pb": "Primary Balance",
    "d": "Public Debt",
    "rltir": "Real Long Term Interest Rate",
    "rgc": "Real GDP Growth"
}


# ============================================================
# HELPER FUNCTION: AVAILABILITY FLAGS
# ============================================================

def get_availability_flags(data, indicators):
    """
    Identify available observations for selected economic indicators.

    Parameters
    ----------
    data : pd.DataFrame
        Input dataset containing economic indicators.

    indicators : str, list, or tuple
        One or multiple economic indicators to examine.

    Returns
    -------
    pd.DataFrame
        Boolean DataFrame indicating whether each observation
        is available for the selected indicators.

        True indicates an available observation.
        False indicates a missing observation.

    Notes
    -----
    The function always returns a DataFrame and preserves
    the original row indices.

    The original DataFrame is not modified.
    """

    # Step 1: Normalise indicator selection
    if isinstance(indicators, str):
        indicators = [indicators]

    elif isinstance(indicators, tuple):
        indicators = list(indicators)

    # Step 2: Calculate availability
    availability_flags = data[indicators].notna()

    # Step 3: Return the Boolean DataFrame
    return availability_flags
# ============================================================
# MAIN FUNCTION: DATA AVAILABILITY DIAGNOSTICS
# ============================================================

def check_data_availability(data, indicators=None, by_country=False):
    """
    Summarize data availability for selected IMF economic indicators.

    Parameters
    ----------
    data : pd.DataFrame
        Input DataFrame containing economic observations.

    indicators : str, list, tuple, or None
        Economic indicators to examine.

        A string selects one indicator.
        A list or tuple selects multiple indicators.
        None selects all eight IMF economic indicators.

    by_country : bool, default False
        If True, calculate availability separately for each country.

        Otherwise, calculate availability across the entire dataset.

    Returns
    -------
    pd.DataFrame
        Summary containing:

        Total Observations
        Available Observations
        Missing Observations
        Availability (%)
        First Available Year
        Last Available Year

        When by_country=True, the result uses a MultiIndex
        containing country and indicator names.

    Raises
    ------
    ValueError
        If the DataFrame is empty, indicators are invalid,
        or required columns are missing.
    """

    # ========================================================
    # STEP 1: NORMALIZE THE INDICATOR SELECTION
    # ========================================================

    # Use all economic indicators if none are specified.

    if indicators is None:
        indicators = list(ECONOMIC_INDICATORS)

    # Convert a single indicator string into a list.

    elif isinstance(indicators, str):
        indicators = [indicators]

    # Accept lists and tuples containing multiple indicators.

    elif isinstance(indicators, (list, tuple)):
        indicators = list(indicators)

    else:
        raise TypeError(
            "Indicators must be a string, list, tuple, or None."
        )

    # ========================================================
    # STEP 2: VALIDATE INPUT DATA
    # ========================================================

    # Reject an empty DataFrame.

    if data.empty:
        raise ValueError("The input DataFrame is empty")

    # Ensure at least one indicator was selected.

    if not indicators:
        raise ValueError(
            "At least one indicator must be provided"
        )

    # Identify unsupported economic indicators.

    invalid_indicators = [
        indicator
        for indicator in indicators
        if indicator not in ECONOMIC_INDICATORS
    ]

    if invalid_indicators:
        raise ValueError(
            f"Invalid economic indicators: {invalid_indicators}"
        )

    # ========================================================
    # STEP 3: VALIDATE REQUIRED COLUMNS
    # ========================================================

    # The year column is always required.
    # The country column is required when grouping by country.

    required_columns = list(indicators) + ["year"]

    if by_country:
        required_columns.append("country")

    # Identify columns missing from the input dataset.

    missing_columns = [
        column
        for column in required_columns
        if column not in data.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Columns not found in the dataset: {missing_columns}"
        )

    # ========================================================
    # STEP 4: CALCULATE OBSERVATION AVAILABILITY
    # ========================================================

    # Use the shared helper to identify available observations.
    # Each selected indicator receives a Boolean column.

    availability_flags = get_availability_flags(
        data,
        indicators
    )

    # ========================================================
    # STEP 5: CALCULATE AVAILABILITY BY COUNTRY
    # ========================================================

    if by_country:

        # Count the total number of rows for each country.

        total = data.groupby("country").size()

        # Count nonmissing observations for each indicator.
        # Summing Boolean values counts the True observations.

        available = availability_flags.groupby(
            data["country"]
        ).sum()

        # Calculate missing observations.
        # rsub subtracts available counts from total counts.

        missing = available.rsub(total, axis=0)

        # Calculate the availability percentage.
        # Each indicator is evaluated independently.

        availability_percentage = (
            available.div(total, axis=0) * 100
        ).round(2)

        # ----------------------------------------------------
        # RESHAPE THE COUNTRY RESULTS
        # ----------------------------------------------------

        # Convert wide indicator columns into a MultiIndex
        # containing country and indicator.

        availability_summary = pd.DataFrame({
            "available": available.stack(),
            "missing": missing.stack(),
            "availability_percentage": (
                availability_percentage.stack()
            )
        })

        # Calculate the total observations per indicator.

        availability_summary["total"] = (
            availability_summary["available"]
            + availability_summary["missing"]
        )

        # ----------------------------------------------------
        # IDENTIFY THE FIRST AND LAST AVAILABLE YEARS
        # ----------------------------------------------------

        # Create a DataFrame containing the year
# wherever the corresponding indicator is available.

        available_years = pd.DataFrame(
            {
        indicator: data["year"].where(
            availability_flags[indicator]
                    )
        for indicator in indicators
            },
            index=data.index
         )

# Calculate the first and last available years
# for all indicators, grouped by country.

        first_year = available_years.groupby(
                    data["country"]
                    ).min()

        last_year = available_years.groupby(
                    data["country"]
                    ).max()

# Convert the results into Series indexed
# by country and indicator.

        first_year = first_year.stack(future_stack=True)
        last_year = last_year.stack(future_stack=True)
        availability_summary["first_year"] = first_year
        availability_summary["last_year"] = last_year

        # Replace indicator codes with descriptive names.

        availability_summary = availability_summary.rename(
            index=INDICATOR_NAMES,
            level=1
        )

        # Give the MultiIndex readable labels.

        availability_summary.index.names = [
            "country",
            "indicator"
        ]

    # ========================================================
    # STEP 6: CALCULATE AGGREGATE AVAILABILITY
    # ========================================================

    else:

        # Count all rows in the dataset.

        total = len(data)

        # Count available observations for each indicator.

        available = availability_flags.sum()

        # Calculate missing observations.

        missing = total - available

        # Calculate availability percentages.

        availability_percentage = (
            available / total * 100
        ).round(2)

        # Construct the initial availability summary.

        availability_summary = pd.DataFrame({
            "total": total,
            "available": available,
            "missing": missing,
            "availability_percentage": availability_percentage
        })

        # ----------------------------------------------------
        # IDENTIFY THE FIRST AND LAST AVAILABLE YEARS
        # ----------------------------------------------------

        first_year = {}
        last_year = {}

        for indicator in indicators:

            # Retrieve years with available observations
            # using the shared availability flags.

            available_years = data.loc[
                availability_flags[indicator],
                "year"
            ]

            # Identify the earliest and latest available years.

            first_year[indicator] = available_years.min()
            last_year[indicator] = available_years.max()

        # Add the first and last available years.

        availability_summary["first_year"] = pd.Series(
            first_year
        )

        availability_summary["last_year"] = pd.Series(
            last_year
        )

        # Replace indicator codes with descriptive names.

        availability_summary = availability_summary.rename(
            index=INDICATOR_NAMES
        )

        availability_summary.index.name = "indicator"

    # ========================================================
    # STEP 7: STANDARDIZE THE OUTPUT
    # ========================================================

    # Ensure consistent column ordering in both modes.

    availability_summary = availability_summary[
        [
            "availability_percentage",
            "available",
            "missing",
            "first_year",
            "last_year"
        ]
    ]

    # --------------------------------------------------------
    # PRESERVE INTEGER YEAR FORMATTING
    # --------------------------------------------------------

    # Nullable Int64 allows years to remain integers
    # while supporting missing values when no data exists.

    availability_summary["first_year"] = (
        availability_summary["first_year"].astype("Int64")
    )

    availability_summary["last_year"] = (
        availability_summary["last_year"].astype("Int64")
    )

    # --------------------------------------------------------
    # RENAME OUTPUT COLUMNS
    # --------------------------------------------------------

    # Replace internal calculation names with readable labels.

    availability_summary = availability_summary.rename(
        columns={
            "availability_percentage": "Availability (%)",
            "available": "Available Observations",
            "missing": "Missing Observations",
            "first_year": "First Available Year",
            "last_year": "Last Available Year"
        }
    )

    # ========================================================
    # STEP 8: RETURN THE AVAILABILITY SUMMARY
    # ========================================================

    return availability_summary