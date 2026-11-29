import pandas as pd

from src.government_coverage import COVERAGE_MAPPING
from src.data_availability import ECONOMIC_INDICATORS, INDICATOR_NAMES


def check_data_comparability(data, countries, indicators=None):
    """
    Check data availability and government coverage comparability
    between two or more countries for one or multiple indicators.

    Parameters
    ----------
    data : pd.DataFrame
        Dataset containing country, year, and economic indicators.

    countries : list or tuple
        Countries to compare.

    indicators : str, list, or None
        Economic indicators to examine.

        A string selects one indicator.
        A list selects multiple indicators.
        None selects all available economic indicators.

    Returns
    -------
    pd.DataFrame
        Annual comparability report containing:

        1. Data availability across selected countries.
        2. Government coverage compatibility, where applicable.
        3. Overall comparability status.
        4. Indicator values for each country.
        5. Government coverage classifications, where applicable.

        A single indicator produces a DataFrame indexed by year.

        Multiple indicators produce a DataFrame indexed by
        indicator name and year.

    Notes
    -----
    Fiscal indicators require matching government coverage.

    Real GDP growth (rgc) and real long term interest rates (rltir)
    do not require government coverage classifications.

    Comparability refers to overlapping observations and
    matching government coverage, where applicable.
    """

    # ============================================================
    # STEP 1: NORMALIZE THE INDICATORS ARGUMENT
    # ============================================================

    # If no indicators are specified, examine all indicators
    if indicators is None:
        indicators = list(ECONOMIC_INDICATORS)

    # Convert a single indicator into a list
    elif isinstance(indicators, str):
        indicators = [indicators]

    # Ensure that multiple indicators are provided as a list or tuple
    elif not isinstance(indicators, (list, tuple)):
        raise TypeError(
            "Indicators must be a string, list, tuple, or None."
        )

    # Prevent an empty indicator selection
    if not indicators:
        raise ValueError("At least one indicator is required.")

    # Prevent duplicate indicators
    if len(indicators) != len(set(indicators)):
        raise ValueError("Indicators must not contain duplicates.")

    # ============================================================
    # STEP 2: VALIDATE COUNTRIES AND INDICATORS
    # ============================================================

    # Check that countries are provided as a list or tuple
    if not isinstance(countries, (list, tuple)):
        raise TypeError(
            "Countries must be provided as a list or tuple."
        )

    # Comparability requires at least two countries
    if len(countries) < 2:
        raise ValueError("At least two countries are required.")

    # Prevent duplicate country names
    if len(countries) != len(set(countries)):
        raise ValueError("Countries must not contain duplicates.")

    # Identify indicators that do not exist in our indicator list
    invalid_indicators = [
        indicator
        for indicator in indicators
        if indicator not in ECONOMIC_INDICATORS
    ]

    if invalid_indicators:
        raise ValueError(
            f"Invalid indicators: {invalid_indicators}"
        )

    # Validate the columns required for country selection
    missing_columns = {"country", "year"} - set(data.columns)

    if missing_columns:
        raise ValueError(
            f"Missing columns: {missing_columns}"
        )

    # Check whether all selected countries exist in the dataset
    missing_countries = set(countries) - set(
        data["country"].dropna()
    )

    if missing_countries:
        raise ValueError(
            f"Countries not found: {missing_countries}"
        )

    # ============================================================
    # STEP 3: CREATE A DICTIONARY TO STORE THE REPORTS
    # ============================================================

    # Each indicator will produce its own comparability report
    reports = {}

    # ============================================================
    # STEP 4: PROCESS EACH INDICATOR
    # ============================================================

    for indicator in indicators:

        # --------------------------------------------------------
        # 4.1: Identify the appropriate government coverage column
        # --------------------------------------------------------

        # Fiscal indicators use GG_debt or GG_budg
        # Other indicators do not require government coverage
        coverage_column = COVERAGE_MAPPING.get(indicator)

        # Select the columns required for this indicator
        required_columns = ["country", "year", indicator]

        if coverage_column is not None:
            required_columns.append(coverage_column)

        # Verify that the required columns exist
        missing_columns = set(required_columns) - set(data.columns)

        if missing_columns:
            raise ValueError(
                f"Missing columns: {missing_columns}"
            )

        # --------------------------------------------------------
        # 4.2: Select the relevant observations
        # --------------------------------------------------------

        comparison_data = data.loc[
            data["country"].isin(countries),
            required_columns
        ].copy()

        # --------------------------------------------------------
        # 4.3: Reshape the indicator values
        # --------------------------------------------------------

        # Rows represent years
        # Columns represent countries
        # Values represent the selected economic indicator
        indicator_values = comparison_data.pivot(
            index="year",
            columns="country",
            values=indicator
        ).reindex(columns=countries)

        # --------------------------------------------------------
        # 4.4: Check whether all countries have observations
        # --------------------------------------------------------

        # True only when every selected country has data
        data_available = indicator_values.notna().all(axis=1)

        # --------------------------------------------------------
        # 4.5: Check government coverage when applicable
        # --------------------------------------------------------

        if coverage_column is not None:

            # Create a table containing government coverage codes
            indicator_coverage = comparison_data.pivot(
                index="year",
                columns="country",
                values=coverage_column
            ).reindex(columns=countries)

            # Coverage matches when:
            # 1. Every country has a known coverage classification
            # 2. All countries have the same classification
            coverage_matching = (
                indicator_coverage.notna().all(axis=1)
                & (indicator_coverage.nunique(axis=1) == 1)
            )

            # Observations qualify only if both conditions hold
            comparable_years = (
                data_available & coverage_matching
            )

        else:

            # Government coverage is not applicable
            coverage_matching = pd.Series(
                pd.NA,
                index=indicator_values.index,
                dtype="boolean"
            )

            # Comparability is based on overlapping data
            comparable_years = data_available

        # --------------------------------------------------------
        # 4.6: Construct the report for this indicator
        # --------------------------------------------------------

        comparability_report = pd.DataFrame({
            "Data Available": data_available,
            "Coverage Matching": coverage_matching,
            "Comparable": comparable_years
        })

        # Add the actual economic values for each country
        comparability_report = comparability_report.join(
            indicator_values.add_suffix(" Value")
        )

        # Add government coverage classifications when applicable
        if coverage_column is not None:
            comparability_report = comparability_report.join(
                indicator_coverage.add_suffix(" Coverage")
            )

        # --------------------------------------------------------
        # 4.7: Store the report using a readable indicator name
        # --------------------------------------------------------

        indicator_name = INDICATOR_NAMES[indicator]

        reports[indicator_name] = comparability_report.sort_index()

    # ============================================================
    # STEP 5: RETURN THE FINAL REPORT
    # ============================================================

    # Preserve the existing output format for a single indicator
    # This allows the original tests to continue working
    if len(indicators) == 1:
        return next(iter(reports.values()))

    # Combine reports for multiple indicators
    # The resulting DataFrame has a MultiIndex:
    # Indicator, Year
    combined_report = pd.concat(
        reports,
        names=["Indicator", "Year"]
    )

    return combined_report.sort_index()

def summarize_data_comparability(comparability_report):
    """
    Summarize data availability and comparability across countries.

    Supports reports containing either one indicator
    or multiple indicators.

    Parameters
    ----------
    comparability_report : pd.DataFrame
        Output generated by check_data_comparability().

    Returns
    -------
    pd.DataFrame
        Summary of available, missing, and comparable years.

        For multiple indicators, each indicator has its own row.
    """

    # ============================================================
    # STEP 1: DEFINE A FUNCTION TO CALCULATE SUMMARY STATISTICS
    # ============================================================

    def calculate_summary(report):
        """
        Calculate summary statistics for one indicator.
        """

        # Count the years examined
        total_years = len(report)

        # Count years where all countries have observations
        available_years = int(
            report["Data Available"].sum()
        )

        # Count years satisfying the comparability criteria
        comparable_years = int(
            report["Comparable"].sum()
        )

        # Count years with missing observations
        missing_years = total_years - available_years

        # Count years where data exists but coverage differs
        incompatible_years = available_years - comparable_years

        # Calculate the percentage of comparable years
        if total_years > 0:
            comparability_percentage = (
                comparable_years / total_years
            ) * 100
        else:
            comparability_percentage = 0

        # Return the calculated statistics as a dictionary
        return {
            "Total Years": total_years,
            "Years with Available Data": available_years,
            "Years with Missing Data": missing_years,
            "Comparable Years": comparable_years,
            "Available but Incompatible Years": incompatible_years,
            "Comparability (%)": comparability_percentage
        }

    # ============================================================
    # STEP 2: CHECK WHETHER THE REPORT HAS MULTIPLE INDICATORS
    # ============================================================

    # Multiple indicator reports use a MultiIndex
    if isinstance(comparability_report.index, pd.MultiIndex):

        summaries = {}

        # Calculate summary statistics for each indicator separately
        for indicator_name, indicator_report in (
            comparability_report.groupby(level="Indicator")
        ):

            summaries[indicator_name] = calculate_summary(
                indicator_report
            )

        # Convert the dictionary into a DataFrame
        summary = pd.DataFrame.from_dict(
            summaries,
            orient="index"
        )

        # Name the index for readability
        summary.index.name = "Indicator"

    else:

        # Single indicator reports are summarized directly
        summary = pd.DataFrame([
            calculate_summary(comparability_report)
        ])

    # ============================================================
    # STEP 3: RETURN THE SUMMARY
    # ============================================================

    return summary