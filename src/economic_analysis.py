import pandas as pd
from src.data_availability import INDICATOR_NAMES
from src.government_coverage import COVERAGE_MAPPING

from src.input_validation import (
    validate_top_n,
    validate_indicators
)
import plotly.graph_objects as go

def rank_countries_by_year(
    data,
    indicator,
    year,
    top_n=5,
    ascending=False,
    government_coverage=None
):
    """
    Rank countries by an economic indicator in a selected year.

    Countries with identical values receive the same rank.
    All countries tied at the ranking cutoff are included.
    """

    # Validate inputs
        # Validate inputs
    if indicator not in data.columns:
        raise ValueError(f"Indicator '{indicator}' not found.")

    validate_top_n(top_n)

    if government_coverage not in ("General", "Central", None):
        raise ValueError("Invalid government coverage.")

    # Filter observations for the selected year
    year_data = data[data["year"] == year].copy()

    # Apply government coverage filtering when relevant
    coverage_column = COVERAGE_MAPPING.get(indicator)

    if coverage_column is not None and government_coverage is not None:

        coverage_codes = {"General": 1, "Central": 0}
        coverage_code = coverage_codes[government_coverage]

        year_data = year_data[
            year_data[coverage_column] == coverage_code
        ]

    # Check for duplicate country and year observations
    if year_data.duplicated(subset=["country", "year"]).any():
        raise ValueError(
            "Duplicate country and year observations detected."
        )

    # Select eligible observations
    ranking_data = (
        year_data[["country", indicator]]
        .dropna(subset=[indicator])
        .copy()
    )

    # Calculate reference statistics across all eligible countries
    country_average = ranking_data[indicator].mean()
    country_count = ranking_data["country"].nunique()

    # Calculate competition ranks
    ranking_data["Rank"] = (
        ranking_data[indicator]
        .rank(method="min", ascending=ascending)
        .astype(int)
    )

    # Include all countries tied at the cutoff
    ranked_countries = (
        ranking_data[ranking_data["Rank"] <= top_n]
        .sort_values(
            by=[indicator, "country"],
            ascending=[ascending, True]
        )
        .set_index("Rank")
        .copy()
    )

    # Calculate percentage differences from the reference average
    difference_column = "Difference from average (%)"

    if pd.notna(country_average) and country_average != 0:

        ranked_countries[difference_column] = (
            (ranked_countries[indicator] - country_average)
            / abs(country_average)
        ) * 100

    else:
        ranked_countries[difference_column] = float("nan")

    # Replace indicator codes with descriptive names
    indicator_name = INDICATOR_NAMES.get(indicator, indicator)

    ranked_countries = ranked_countries.rename(
        columns={
            "country": "Country",
            indicator: indicator_name
        }
    )

    # Generate title and metadata
    direction = "Lowest" if ascending else "Highest"

    ranked_countries.attrs["title"] = (
        f"{len(ranked_countries)} Countries with the {direction} "
        f"{indicator_name}, {year}"
    )

    ranked_countries.attrs["average"] = country_average
    ranked_countries.attrs["country_count"] = country_count
    ranked_countries.attrs["year"] = year
    ranked_countries.attrs["indicator"] = indicator
    ranked_countries.attrs["government_coverage"] = (
        government_coverage if coverage_column is not None else None
    )

    return ranked_countries
def rank_countries_by_period(
    data,
    indicator,
    start,
    end,
    top_n=5,
    ascending=False,
    min_coverage=0.8,
    government_coverage=None
):
    """
    Rank countries by their average indicator value over a selected period.

    Only countries meeting the minimum data coverage requirement are included.
    """

    # Validate inputs
    if indicator not in data.columns:
        raise ValueError(f"Indicator '{indicator}' not found.")

    if start > end:
        raise ValueError("Start year cannot exceed end year.")

    if not 0 <= min_coverage <= 1:
        raise ValueError("min_coverage must be between 0 and 1.")

   
    validate_top_n(top_n)
    
    if government_coverage not in ("General", "Central", None):
        raise ValueError("Invalid government coverage.")

    # Filter the selected period
    period_data = data[
        data["year"].between(start, end)
    ].copy()

    total_years = end - start + 1

    # Apply government coverage filtering when relevant
    coverage_column = COVERAGE_MAPPING.get(indicator)

    if coverage_column is not None and government_coverage is not None:

        coverage_codes = {"General": 1, "Central": 0}
        coverage_code = coverage_codes[government_coverage]

        period_data = period_data[
            period_data[coverage_column] == coverage_code
        ]

    # Select relevant columns
    period_data = period_data[
        ["country", "year", indicator]
    ].copy()

    # Prevent duplicate country and year observations
    if period_data.duplicated(subset=["country", "year"]).any():
        raise ValueError(
            "Duplicate country and year observations detected."
        )

    # Calculate statistics for each country
    country_statistics = (
        period_data
        .groupby("country")[indicator]
        .agg(["mean", "count"])
        .reset_index()
    )

    # Calculate the proportion of available observations
    country_statistics["coverage"] = (
        country_statistics["count"] / total_years
    )

    # Retain countries meeting the coverage requirement
    eligible_countries = country_statistics[
        (country_statistics["coverage"] >= min_coverage)
        & (country_statistics["count"] > 0)
    ].copy()

    # Calculate the reference average across eligible countries
    country_average = eligible_countries["mean"].mean()
    country_count = len(eligible_countries)

    # Sort countries by their average indicator value
    # Assign competition ranks using the full precision of period averages
    eligible_countries["Rank"] = (
            eligible_countries["mean"]
            .rank(method="min", ascending=ascending)
            .astype(int)
    )

# Include every country tied at the cutoff
    ranked_countries = (
        eligible_countries[eligible_countries["Rank"] <= top_n]
        .sort_values(by=["mean", "country"],
        ascending=[ascending, True]
    ).set_index("Rank").copy()
    )
    
    

    # Calculate percentage differences from the reference average
    difference_column = "Difference from average (%)"

    if pd.notna(country_average) and country_average != 0:
        ranked_countries[difference_column] = (
            (ranked_countries["mean"] - country_average)
            / abs(country_average)
        ) * 100
    else:
        ranked_countries[difference_column] = float("nan")

    

    # Rename columns for presentation
    indicator_name = INDICATOR_NAMES.get(indicator, indicator)

    ranked_countries = ranked_countries.rename(
        columns={
            "country": "Country",
            "mean": f"Average {indicator_name}",
            "count": "Available Years",
            "coverage": "Data Coverage"
        }
    )
    # Reorder columns
    ranked_countries = ranked_countries[
    [
        "Country",
        f"Average {indicator_name}",
        "Difference from average (%)",
        "Available Years",
        "Data Coverage"
    ]
]

    # Generate title and metadata
    direction = "Lowest" if ascending else "Highest"

    ranked_countries.attrs["title"] = (
        f"{len(ranked_countries)} Countries with the {direction} "
        f"Average {indicator_name}, {start} to {end}"
    )

    ranked_countries.attrs["average"] = country_average
    ranked_countries.attrs["country_count"] = country_count
    ranked_countries.attrs["start"] = start
    ranked_countries.attrs["end"] = end
    ranked_countries.attrs["indicator"] = indicator
    ranked_countries.attrs["min_coverage"] = min_coverage

    return ranked_countries
def calculate_descriptive_statistics(
    data,
    countries,
    indicators,
    start,
    end,
    government_coverage=None
):
    """
Calculate descriptive statistics for selected countries and economic
indicators over a specified historical period.

The function calculates the mean, median, minimum, maximum, population
standard deviation, and data coverage for each country and indicator.

Parameters
----------
data : pd.DataFrame
    Input dataset containing economic observations, country names,
    years, and government coverage classifications.

countries : str or list of str
    Country or countries to include in the analysis.

    A single country can be provided as a string, while multiple
    countries can be provided as a list.

indicators : str or list of str
    Economic indicator or indicators to analyse.

    Indicators must correspond to columns in the input dataset.
    Both individual indicators and lists of indicators are supported.

start : int
    First year of the historical period.

end : int
    Last year of the historical period.

    The selected period includes both the starting and ending years
    and must contain at least two calendar years.

government_coverage : str or None, default None
    Government coverage classification used for fiscal indicators.

    "General" : Include only general government observations.
    "Central" : Include only central government observations.
    None      : Include all available observations regardless of
                government coverage classification.

    Government coverage filtering is not applied to nonfiscal
    economic indicators.

Returns
-------
pd.DataFrame
    Descriptive statistics for each selected country and indicator.

    The results use a hierarchical index with two levels:

    1. Indicator
    2. Country

    The output contains the following columns:

    Mean
        Arithmetic mean of available observations.

    Median
        Median of available observations.

    Minimum
        Lowest available observation.

    Maximum
        Highest available observation.

    Std. Deviation
        Population standard deviation of available observations,
        calculated using ddof=0.

    Data Coverage
        Proportion of years within the selected historical period
        containing available observations.

Notes
-----
Missing economic observations are excluded from the calculation
of descriptive statistics.

The population standard deviation (ddof=0) describes the dispersion
of the available historical observations rather than estimating
the variability of an underlying population.

Data coverage is calculated as the number of available observations
divided by the total number of calendar years in the selected period.

When government_coverage=None, fiscal statistics may combine central
and general government observations. Changes in institutional coverage
should therefore be considered when interpreting historical results.

The function does not modify the original input DataFrame.
"""

    # Validate inputs
    if start >= end:
        raise ValueError(
            "The historical period must contain at least two years."
        )
   
    if government_coverage not in ("General", "Central", None):
        raise ValueError("Invalid government coverage.")

    # Accept one or multiple countries and indicators
    indicators = validate_indicators(
        indicators,
        data=data
        )
    if isinstance(countries, str):
         countries = [countries]

    # Filter selected countries and historical period
    period_data = data[
        data["country"].isin(countries)
        & data["year"].between(start, end)
    ].copy()

    # Check duplicate country and year observations
    if period_data.duplicated(["country", "year"]).any():
        raise ValueError(
            "Duplicate country and year observations detected."
        )

    total_years = end - start + 1
    results = []

    # Calculate statistics separately for each indicator
    for indicator in indicators:

        indicator_data = period_data.copy()

        coverage_column = COVERAGE_MAPPING.get(indicator)

        # Apply government coverage where relevant
        if (
            coverage_column is not None
            and government_coverage is not None
        ):
            coverage_code = {
                "General": 1,
                "Central": 0
            }[government_coverage]

            indicator_data = indicator_data[
                indicator_data[coverage_column] == coverage_code
            ]

        # Calculate statistics by country
        statistics = (
            indicator_data
            .groupby("country")[indicator]
            .agg(
                Mean="mean",
                Median="median",
                Minimum="min",
                Maximum="max",
                Std_Deviation=lambda x: x.std(ddof=0),
                Available_Years="count"
            )
            .reset_index()
        )

        # Calculate data coverage
        statistics["Data Coverage"] = (
            statistics["Available_Years"] / total_years
        )

        # Add descriptive indicator name
        statistics["Indicator"] = INDICATOR_NAMES.get(
            indicator, indicator
        )

        results.append(statistics)

    # Combine results
    summary = pd.concat(results, ignore_index=True)

    # Rename columns
    summary = summary.rename(
        columns={
            "country": "Country",
            "Std_Deviation": "Std. Deviation",
            "Available_Years": "Available Years"
        }
    )

    # Preserve selected indicator and country order
    indicator_order = [
        INDICATOR_NAMES.get(indicator, indicator)
        for indicator in indicators
    ]

    summary["Indicator"] = pd.Categorical(
        summary["Indicator"],
        categories=indicator_order,
        ordered=True
    )

    summary["Country"] = pd.Categorical(
        summary["Country"],
        categories=countries,
        ordered=True
    )

    summary = summary.sort_values(
        ["Indicator", "Country"]
    )

    # Create hierarchical index
    summary = summary.set_index(
        ["Indicator", "Country"]
    )

    # Arrange columns
    summary = summary[
        [
            "Mean",
            "Median",
            "Minimum",
            "Maximum",
            "Std. Deviation",
            "Data Coverage"
        ]
    ]

    # Generate title and metadata
    summary.attrs["title"] = (
        f"Descriptive Economic Statistics, {start} to {end}"
    )

    summary.attrs["start"] = start
    summary.attrs["end"] = end
    summary.attrs["government_coverage"] = government_coverage

    return summary

def calculate_period_statistics(
    data,
    countries,
    indicators,
    start,
    end,
    period_length=10,
    government_coverage=None
):
    """
    Calculate descriptive statistics across calendar aligned historical periods.

    Parameters
    ----------
    data : pd.DataFrame
        Economic dataset containing country, year and indicator columns.

    countries : str or list of str
        Countries to include in the analysis.

    indicators : str or list of str
        Economic indicators to analyse.

    start : int
        First year of the selected historical interval.

    end : int
        Last year of the selected historical interval.

    period_length : int, default 10
        Length of each calendar aligned period.

    government_coverage : str or None, default None
        Government coverage classification for fiscal indicators.

        "General" : General government observations.
        "Central" : Central government observations.
        None      : All available observations.

    Returns
    -------
    pd.DataFrame
        Descriptive statistics organised by Indicator, Country and Period.

        Columns:
            Mean
            Median
            Minimum
            Maximum
            Std. Deviation
            Available Years
            Expected Years
            Missing Years
            Data Coverage
            Period Complete

    Notes
    -----
    Periods follow fixed calendar boundaries.

    For example, period_length=10 produces decades such as
    1980 to 1989 and 1990 to 1999.

    Statistics use only observations within the selected years.

    Missing observations are excluded from statistical calculations.

    Population standard deviation is calculated using ddof=0.

    Data Coverage measures available observations relative to the
    number of selected years within each period.

    Period Complete indicates whether the entire calendar period
    falls within the selected historical interval.

    The original DataFrame is not modified.
    """

    # ========================================================
    # STEP 1: VALIDATE INPUTS
    # ========================================================

    if start > end:
        raise ValueError(
            "Start year cannot exceed end year."
        )

    if (
        not isinstance(period_length, int)
        or isinstance(period_length, bool)
        or period_length < 1
    ):
        raise ValueError(
            "period_length must be a positive integer."
        )

    if government_coverage not in ("General", "Central", None):
        raise ValueError(
            "Invalid government coverage."
        )

    indicators = validate_indicators(
        indicators,
        data=data
    )

    if isinstance(countries, str):
        countries = [countries]
    else:
        countries = list(countries)

    if not countries:
        raise ValueError(
            "Select at least one country."
        )

    required_columns = {"country", "year"}

    if not required_columns.issubset(data.columns):
        raise ValueError(
            "The dataset must contain country and year columns."
        )

    # ========================================================
    # STEP 2: FILTER THE HISTORICAL INTERVAL
    # ========================================================

    period_data = data[
        data["country"].isin(countries)
        & data["year"].between(start, end)
    ].copy()

    if period_data.duplicated(
        subset=["country", "year"]
    ).any():
        raise ValueError(
            "Duplicate country and year observations detected."
        )

    # ========================================================
    # STEP 3: DEFINE CALENDAR ALIGNED PERIODS
    # ========================================================

    first_period = (start // period_length) * period_length

    periods = []

    for period_start in range(
        first_period,
        end + 1,
        period_length
    ):

        period_end = period_start + period_length - 1

        selected_start = max(start, period_start)
        selected_end = min(end, period_end)

        expected_years = selected_end - selected_start + 1

        period_complete = (
            selected_start == period_start
            and selected_end == period_end
        )

        periods.append({
            "Period": f"{period_start} to {period_end}",
            "Start": selected_start,
            "End": selected_end,
            "Expected Years": expected_years,
            "Period Complete": period_complete
        })

    # ========================================================
    # STEP 4: CALCULATE PERIOD STATISTICS
    # ========================================================

    results = []

    for indicator in indicators:

        indicator_data = period_data.copy()

        coverage_column = COVERAGE_MAPPING.get(indicator)

        # Apply government coverage where relevant.

        if (
            coverage_column is not None
            and government_coverage is not None
        ):

            coverage_code = {
                "General": 1,
                "Central": 0
            }[government_coverage]

            indicator_data = indicator_data[
                indicator_data[coverage_column] == coverage_code
            ]

        indicator_name = INDICATOR_NAMES.get(
            indicator,
            indicator
        )

        for country in countries:

            country_data = indicator_data[
                indicator_data["country"] == country
            ]

            for period in periods:

                observations = country_data[
                    country_data["year"].between(
                        period["Start"],
                        period["End"]
                    )
                ][indicator].dropna()

                available_years = len(observations)

                expected_years = period["Expected Years"]

                missing_years = (
                    expected_years - available_years
                )

                data_coverage = (
                    available_years / expected_years
                )

                # Calculate descriptive statistics.

                if available_years > 0:

                    mean = observations.mean()
                    median = observations.median()
                    minimum = observations.min()
                    maximum = observations.max()

                    std_deviation = observations.std(
                        ddof=0
                    )

                else:

                    mean = float("nan")
                    median = float("nan")
                    minimum = float("nan")
                    maximum = float("nan")
                    std_deviation = float("nan")

                results.append({

                    "Indicator": indicator_name,

                    "Country": country,

                    "Period": period["Period"],

                    "Mean": mean,

                    "Median": median,

                    "Minimum": minimum,

                    "Maximum": maximum,

                    "Std. Deviation": std_deviation,

                    "Available Years": available_years,

                    "Expected Years": expected_years,

                    "Missing Years": missing_years,

                    "Data Coverage": data_coverage,

                    "Period Complete": period["Period Complete"]

                })

    # ========================================================
    # STEP 5: PREPARE THE RESULTS
    # ========================================================

    summary = pd.DataFrame(results)

    summary = summary.set_index(
        ["Indicator", "Country", "Period"]
    )

    summary.attrs["title"] = (
        f"Historical Period Statistics, {start} to {end}"
    )

    summary.attrs["start"] = start
    summary.attrs["end"] = end
    summary.attrs["period_length"] = period_length
    summary.attrs["government_coverage"] = government_coverage

    return summary
def find_historical_extremes(
    data,
    indicator,
    start,
    end,
    top_n=5,
    ascending=False,
    government_coverage="General",
    countries=None
):
    """
    Identify the highest or lowest historical observations for an
    economic indicator over a selected period.

    Parameters
    ----------
    data : pd.DataFrame
        Economic dataset containing country, year and indicator columns.

    indicator : str
        Economic indicator to analyse.

    start : int
        First year of the historical period.

    end : int
        Last year of the historical period.

    top_n : int, default 5
        Number of ranking positions to return.
        Observations tied at the cutoff are included.

    ascending : bool, default False
        False returns the highest observations.
        True returns the lowest observations.

    government_coverage : str or None, default "General"
        "General", "Central" or None.
        Government coverage is applied only to fiscal indicators.

    countries : str, list or None, default None
        Country or countries to include in the analysis.
        None includes all countries.

    Returns
    -------
    pd.DataFrame
        Historical observations ranked using competition ranking.
        The index represents Rank.
    """

    # Validate indicator
    if indicator not in data.columns:
        raise ValueError(
            f"Indicator '{indicator}' not found."
        )

    # Validate historical period
    if start > end:
        raise ValueError(
            "Start year cannot exceed end year."
        )

    # Validate number of observations
    if (
        not isinstance(top_n, int)
        or isinstance(top_n, bool)
        or top_n < 1
    ):
        raise ValueError(
            "top_n must be a positive integer."
        )

    # Validate government coverage
    if government_coverage not in ("General", "Central", None):
        raise ValueError(
            "Invalid government coverage."
        )

    # Validate selected countries
    if countries is not None:

        if isinstance(countries, str):
            countries = [countries]

        countries = list(countries)

        if not countries:
            raise ValueError(
                "Select at least one country."
            )

    # Filter historical period
    period_data = data[
        data["year"].between(start, end)
    ].copy()

    # Filter selected countries
    if countries is not None:

        period_data = period_data[
            period_data["country"].isin(countries)
        ].copy()

    # Apply government coverage filtering
    coverage_column = COVERAGE_MAPPING.get(indicator)

    if (
        coverage_column is not None
        and government_coverage is not None
    ):

        coverage_code = {
            "General": 1,
            "Central": 0
        }[government_coverage]

        period_data = period_data[
            period_data[coverage_column] == coverage_code
        ]

    # Check for duplicate country and year observations
    if period_data.duplicated(["country", "year"]).any():
        raise ValueError(
            "Duplicate country and year observations detected."
        )

    # Remove missing indicator observations
    observations = (
        period_data[["country", "year", indicator]]
        .dropna(subset=[indicator])
        .copy()
    )

    # Calculate competition ranks
    observations["Rank"] = (
        observations[indicator]
        .rank(
            method="min",
            ascending=ascending
        )
        .astype(int)
    )

    # Select the highest or lowest observations
    extremes = (
        observations[
            observations["Rank"] <= top_n
        ]
        .sort_values(
            by=[indicator, "country", "year"],
            ascending=[ascending, True, True]
        )
        .set_index("Rank")
        .copy()
    )

    # Retrieve descriptive indicator name
    indicator_name = INDICATOR_NAMES.get(
        indicator,
        indicator
    )

    # Rename columns
    extremes = extremes.rename(
        columns={
            "country": "Country",
            "year": "Year",
            indicator: indicator_name
        }
    )

    # Construct title
    direction = "Lowest" if ascending else "Highest"

    if countries is None:
        country_description = "All Countries"

    elif len(countries) == 1:
        country_description = countries[0]

    else:
        country_description = ", ".join(countries)

    extremes.attrs["title"] = (
        f"{len(extremes)} {direction} Observations for "
        f"{indicator_name}, {country_description}, "
        f"{start} to {end}"
    )

    # Store metadata
    extremes.attrs["indicator"] = indicator
    extremes.attrs["start"] = start
    extremes.attrs["end"] = end
    extremes.attrs["countries"] = countries

    extremes.attrs["government_coverage"] = (
        government_coverage
        if coverage_column is not None
        else None
    )

    return extremes
def calculate_correlation(
    data,
    indicator_x,
    indicator_y,
    start=None,
    end=None
):
    """
Calculate the Pearson correlation coefficient between two economic
indicators using paired observations.

The function measures the strength and direction of the linear
association between two economic indicators over a selected
historical period.

Parameters
----------
data : pd.DataFrame
    Input dataset containing economic observations and a year column.

    Country selection should be performed before calling this
    function using the existing data filtering functions.

indicator_x : str
    Code identifying the first economic indicator.

    The indicator must exist as a column in the input DataFrame.

indicator_y : str
    Code identifying the second economic indicator.

    The indicator must exist as a column in the input DataFrame.

start : int or None, default None
    First year of the historical period.

    If None, no lower year boundary is applied.

end : int or None, default None
    Last year of the historical period.

    If None, no upper year boundary is applied.

Returns
-------
pd.DataFrame
    A DataFrame containing one row with the correlation results.

    Indicator X
        Descriptive name of the first economic indicator.

    Indicator Y
        Descriptive name of the second economic indicator.

    Pearson Correlation
        Pearson correlation coefficient calculated using
        paired observations.

    Paired Observations
        Number of observations for which both indicators
        contain available values.

    First Year
        Earliest year among the paired observations.

    Last Year
        Latest year among the paired observations.

Raises
------
ValueError
    If a required column is missing or fewer than three
    paired observations are available.

Notes
-----
Only observations containing valid values for both indicators
are included in the calculation.

The Pearson correlation coefficient ranges from -1 to +1.

Positive values indicate a positive linear association.
Negative values indicate a negative linear association.
Values close to zero indicate a weak linear association.

A correlation does not establish a causal relationship between
economic indicators.

Historical correlations may be influenced by economic trends,
structural changes, exceptional events and differences in
government coverage.

When either indicator has zero variance, the Pearson
correlation coefficient is undefined and Pandas returns NaN.

The function does not modify the original input DataFrame.
"""

    required = ["year", indicator_x, indicator_y]

    missing = set(required) - set(data.columns)

    if missing:
        raise ValueError(f"Missing columns: {missing}")

    filtered = data[required].copy()

    if start is not None:
        filtered = filtered[
            filtered["year"] >= start
        ]

    if end is not None:
        filtered = filtered[
            filtered["year"] <= end
        ]

    filtered = filtered.dropna(
        subset=[indicator_x, indicator_y]
    )

    if len(filtered) < 3:
        raise ValueError(
            "At least three paired observations are required."
        )

    correlation = filtered[
        indicator_x
    ].corr(filtered[indicator_y])

    result = pd.DataFrame({
    "Indicator X": [INDICATOR_NAMES.get(indicator_x, indicator_x)],
    "Indicator Y": [INDICATOR_NAMES.get(indicator_y, indicator_y)],
    "Pearson Correlation": [correlation],
    "Paired Observations": [len(filtered)],
    "First Year": [int(filtered["year"].min())],
    "Last Year": [int(filtered["year"].max())]
    })

    return result