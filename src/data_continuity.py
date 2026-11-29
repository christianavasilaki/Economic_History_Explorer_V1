import pandas as pd

# Import the supported indicators and their descriptive names
from src.data_availability import ECONOMIC_INDICATORS, INDICATOR_NAMES


def check_data_continuity(data, indicators=None, by_country=False):
    """
    Analyze the continuity of economic indicators over time.

    The function identifies missing years between the first and last
    available observations for each selected economic indicator.

    Parameters
    ----------
    data : pd.DataFrame
        Input dataset containing economic observations.

    indicators : str or list of str, optional
        Economic indicators to examine.
        Defaults to all supported economic indicators.

    by_country : bool, default False
        Whether to analyze continuity separately for each country.

    Returns
    -------
    pd.DataFrame
        Summary containing the start, end, and length of each gap,
        the individual missing years, and the continuity status.

        Possible continuity statuses:
        - "No Data": No available observations.
        - "Continuous": No internal gaps between available observations.
        - "Gaps Identified": One or more internal gaps exist.
    """

    # --------------------------------------------------
    # 1. Validate the input dataset
    # --------------------------------------------------

    # Ensure the input DataFrame contains observations
    if data.empty:
        raise ValueError("The input DataFrame is empty")

    # Handle three possible indicator inputs:
    # None: select all supported economic indicators
    # String: convert a single indicator into a list
    # List: use the indicators provided by the user

    if indicators is None:
        indicators = [
            indicator
            for indicator in ECONOMIC_INDICATORS
            if indicator in data.columns
        ]

    if isinstance(indicators, str):
        indicators = [indicators]

    # Ensure at least one indicator has been selected
    if not indicators:
        raise ValueError("At least one indicator must be provided")

    # Identify indicators that are not supported
    invalid_indicators = [
        indicator for indicator in indicators
        if indicator not in ECONOMIC_INDICATORS
    ]

    # Raise an error if unsupported indicators were requested
    if invalid_indicators:
        raise ValueError(
            f"Invalid economic indicators: {invalid_indicators}"
        )

    # --------------------------------------------------
    # 2. Validate the required columns
    # --------------------------------------------------

    # The analysis requires the selected indicators and the year column
    required_columns = list(indicators) + ["year"]

    # Country information is required when grouping by country
    if by_country:
        required_columns.append("country")

    # Identify any required columns missing from the dataset
    missing_columns = [
        column for column in required_columns
        if column not in data.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Columns not found in the dataset: {missing_columns}"
        )

    # --------------------------------------------------
    # 3. Prepare country groups
    # --------------------------------------------------

    if by_country:

        # Separate the dataset into individual countries
        country_groups = data.groupby("country")

    else:

        # Treat the entire dataset as a single group.
        # The list contains one tuple: (country identifier, DataFrame).
        # None indicates that no specific country is selected.
        # This allows the same loop to process grouped and ungrouped data.
        country_groups = [(None, data)]

    # --------------------------------------------------
    # 4. Calculate data continuity
    # --------------------------------------------------

    # Initialize a list to store the continuity results
    continuity_results = []

    # Process each country or the entire dataset
    for country, country_data in country_groups:

        # Process each selected indicator independently
        for indicator in indicators:

            # Select years where the indicator has available observations
            available_years = country_data.loc[
                country_data[indicator].notna(),
                "year"
            ]

            # ------------------------------------------
            # Case 1: No available observations
            # ------------------------------------------

            if available_years.empty:

                # Create a placeholder row indicating no available data
                gap_summary = pd.DataFrame({
                    "gap_start": [pd.NA],
                    "gap_end": [pd.NA],
                    "missing_years": [pd.NA],
                    "missing_years_list": [[]],
                    "continuity_status": ["No Data"]
                })

                # Assign a placeholder index for consistency
                gap_summary.index = pd.Index(
                    [1],
                    name="Gap Number"
                )

                # Store the result for this country and indicator
                continuity_results.append(
                    ((country, indicator), gap_summary)
                )

                # Move to the next indicator
                continue

            # ------------------------------------------
            # Identify internal missing years
            # ------------------------------------------

            # Determine the first and last available observations
            first_year = available_years.min()
            last_year = available_years.max()

            # Generate all expected years within the observed period
            expected_years = set(
                range(first_year, last_year + 1)
            )

            # Identify years with actual observations
            observed_years = set(available_years)

            # Find missing years between the first and last observations
            missing_years = sorted(
                expected_years - observed_years
            )

            # ------------------------------------------
            # Case 2: Continuous observations
            # ------------------------------------------

            if not missing_years:

                # Create a placeholder row indicating no internal gaps
                gap_summary = pd.DataFrame({
                    "gap_start": [pd.NA],
                    "gap_end": [pd.NA],
                    "missing_years": [0],
                    "missing_years_list": [[]],
                    "continuity_status": ["Continuous"]
                })

                # Assign a placeholder index for consistency
                gap_summary.index = pd.Index(
                    [1],
                    name="Gap Number"
                )

                # Store the result for this country and indicator
                continuity_results.append(
                    ((country, indicator), gap_summary)
                )

                # Move to the next indicator
                continue

            # ------------------------------------------
            # Case 3: Internal gaps identified
            # ------------------------------------------

            # Convert the missing years into a Pandas Series
            missing_series = pd.Series(missing_years)

            # Identify separate groups of consecutive missing years
            # A difference greater than 1 indicates a new gap
            gap_groups = (
                missing_series.diff() != 1
            ).cumsum()

            # Calculate the start, end, length, and years of each gap
            gap_summary = missing_series.groupby(gap_groups).agg(
                gap_start="min",
                gap_end="max",
                missing_years="count",
                missing_years_list=list
            )

            # Assign a descriptive name to the gap index
            gap_summary.index.name = "Gap Number"

            # Label the observations as having internal gaps
            gap_summary["continuity_status"] = "Gaps Identified"

            # Store the results for this country and indicator
            continuity_results.append(
                ((country, indicator), gap_summary)
            )

    # --------------------------------------------------
    # 5. Combine continuity results
    # --------------------------------------------------

    # Return an empty DataFrame if no results were generated
    if not continuity_results:
        return pd.DataFrame()

    if by_country:

        # Create a dictionary indexed by country and indicator
        continuity_results = {
            (country, indicator): summary
            for (country, indicator), summary in continuity_results
        }

        # Combine summaries into a DataFrame with three index levels
        combined_summary = pd.concat(
            continuity_results,
            names=["Country", "Indicator", "Gap Number"]
        )

    else:

        # Create a dictionary indexed only by indicator
        continuity_results = {
            indicator: summary
            for (_, indicator), summary in continuity_results
        }

        # Combine summaries into a DataFrame with two index levels
        combined_summary = pd.concat(
            continuity_results,
            names=["Indicator", "Gap Number"]
        )

    # --------------------------------------------------
    # 6. Format the final output
    # --------------------------------------------------

    # Replace indicator codes with descriptive names
    combined_summary = combined_summary.rename(
        index=INDICATOR_NAMES,
        level="Indicator"
    )

    # Rename columns for readability
    combined_summary = combined_summary.rename(
        columns={
            "gap_start": "Gap Start",
            "gap_end": "Gap End",
            "missing_years": "Gap Length (Years)",
            "missing_years_list": "Missing Years List",
            "continuity_status": "Continuity Status"
        }
    )

    # Preserve integer formatting while allowing missing values
    year_columns = [
        "Gap Start",
        "Gap End",
        "Gap Length (Years)"
    ]

    for column in year_columns:
        combined_summary[column] = (
            combined_summary[column].astype("Int64")
        )

    # Sort the results by their index levels
    combined_summary = combined_summary.sort_index()

    return combined_summary
        