import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from plotly.subplots import make_subplots

from src.data_availability import ECONOMIC_INDICATORS, INDICATOR_NAMES
from src.data_filtering import filter_by_comparability
from src.government_coverage import (COVERAGE_MAPPING, check_government_coverage)

from src.data_availability import check_data_availability
from src.data_continuity import check_data_continuity
from src.data_filtering import filter_by_comparability
from src.economic_analysis import (
    rank_countries_by_year,
    rank_countries_by_period,
    calculate_descriptive_statistics,
    find_historical_extremes
)

import numpy as np
from src.data_availability import INDICATOR_NAMES

GDP_PERCENTAGE_INDICATORS = {
    "rev", "exp", "ie", "prim_exp", "pb", "d"
}

NONNEGATIVE_INDICATORS = {
    "rev", "exp", "ie", "prim_exp", "d"
}

SIGNED_INDICATORS = {
    "pb", "rgc", "rltir"
}


def format_economic_axes(
    fig,
    start,
    end,
    indicator,
    year_tick_interval=5,
    values=None,
    row=None,
    col=None
):
    """Format economic chart axes."""

    if (
        isinstance(year_tick_interval, bool)
        or not isinstance(year_tick_interval, int)
        or year_tick_interval <= 0
    ):
        raise ValueError(
            "year_tick_interval must be a positive integer."
        )

    position = {} if row is None else {"row": row, "col": col}

    fig.update_xaxes(
        tickmode="linear",
        tick0=start,
        dtick=year_tick_interval,
        range=[start, end],
        showline=True,
        linewidth=1.5,
        linecolor="black",
        ticks="outside",
        tickcolor="black",
        tickfont=dict(color="black"),
        showgrid=True,
        gridcolor="lightgrey",
        **position
    )

    yaxis_settings = {
        "showline": True,
        "linewidth": 1.5,
        "linecolor": "black",
        "ticks": "outside",
        "tickcolor": "black",
        "tickfont": dict(color="black"),
        "showgrid": True,
        "gridcolor": "lightgrey",
        "zeroline": False
    }

    if indicator in NONNEGATIVE_INDICATORS:

        if values is not None:
            maximum = pd.to_numeric(
                values,
                errors="coerce"
            ).max()

            upper = (
                max(1, maximum * 1.08)
                if pd.notna(maximum)
                else 1
            )

            yaxis_settings["range"] = [0, upper]

        else:
            yaxis_settings["rangemode"] = "tozero"

    elif indicator in SIGNED_INDICATORS:
        yaxis_settings["rangemode"] = "tozero"

    fig.update_yaxes(
        **yaxis_settings,
        **position
    )

    return fig


def add_missing_year_connections(
    fig,
    data,
    indicator,
    row=None,
    col=None,
    trace_name=None
):
    """
    Connect observations separated by missing calendar years.

    Supports both country comparison figures and individual
    indicator subplots.

    Parameters
    ----------
    fig : plotly.graph_objects.Figure
        Figure containing the original observations.

    data : pd.DataFrame
        Data containing the observations.

    indicator : str
        Economic indicator to examine.

    row, col : int or None
        Subplot position when working with multiple indicators.

    trace_name : str or None
        Name of the trace to process.

        If None, traces are interpreted as countries.

        If provided, only the matching trace is processed,
        allowing the helper to work with indicator subplots.

    Returns
    -------
    plotly.graph_objects.Figure
        Figure with dotted connections across internal gaps.
    """

    position = {}

    if row is not None and col is not None:
        position = {"row": row, "col": col}

    # Create a snapshot of the original traces.
    # This prevents newly added dotted traces from being processed.

    original_traces = list(fig.data)

    for trace in original_traces:

        if trace.type != "scatter":
            continue

        if trace.mode != "lines+markers":
            continue

        # When a specific trace is requested, process only that trace.

        if trace_name is not None:

            if trace.name != trace_name:
                continue

            # Indicator subplots contain observations for one country.
            trace_data = data.sort_values("year")

        else:

            # Country comparison traces are named after countries.

            trace_data = data.loc[
                data["country"].eq(trace.name)
            ].sort_values("year")

        valid = trace_data.dropna(subset=[indicator])

        years = valid["year"].to_numpy()
        values = valid[indicator].to_numpy()

        for i in range(len(years) - 1):

            if years[i + 1] - years[i] > 1:

                fig.add_trace(
                    go.Scatter(
                        x=[years[i], years[i + 1]],
                        y=[values[i], values[i + 1]],
                        mode="lines",
                        line=dict(
                            color=trace.line.color,
                            dash="dot",
                            width=2
                        ),
                        showlegend=False,
                        hoverinfo="skip"
                    ),
                    **position
                )

    return fig
def add_reference_lines(
    fig,
    data,
    indicator,
    row=None,
    col=None
):
    """Add relevant economic reference lines."""

    position = {} if row is None else {"row": row, "col": col}

    if indicator in SIGNED_INDICATORS:

        fig.add_hline(
            y=0,
            line_color="black",
            line_width=1.5,
            **position
        )

    if indicator in GDP_PERCENTAGE_INDICATORS:

        if data[indicator].gt(100).any():

            fig.add_hline(
                y=100,
                line_color="grey",
                line_dash="dash",
                line_width=1.5,
                **position
            )

    return fig


def get_comparison_report(
    data,
    countries,
    indicator,
    start,
    end
):
    """
    Generate a concise HTML report describing data availability,
    continuity and comparability for selected countries.

    Reuses the existing diagnostic and comparability functions.

    Missing years are evaluated against the complete selected period,
    including years before the first and after the last observation.

    Government coverage differences are reported only for indicators
    associated with a government coverage classification.

    Returns
    -------
    str
        HTML formatted diagnostic report.
    """

    # --------------------------------------------------
    # 1. Prepare the selected historical period
    # --------------------------------------------------

    if isinstance(countries, str):
        countries = [countries]

    total_years = end - start + 1

    expected_years = list(range(start, end + 1))

    filtered = data.loc[
        data["country"].isin(countries)
        & data["year"].between(start, end)
    ].copy()

    if filtered.duplicated(["country", "year"]).any():
        raise ValueError(
            "Duplicate country and year observations detected."
        )

    # Include every calendar year for every selected country.
    # This ensures leading, internal and trailing missing
    # observations are represented.

    full_index = pd.MultiIndex.from_product(
        [countries, expected_years],
        names=["country", "year"]
    )

    filtered = (
        filtered
        .set_index(["country", "year"])
        .reindex(full_index)
        .reset_index()
    )

    indicator_name = INDICATOR_NAMES.get(
        indicator,
        indicator
    )

    # --------------------------------------------------
    # 2. Reuse availability diagnostics
    # --------------------------------------------------

    availability = check_data_availability(
        filtered,
        indicators=indicator,
        by_country=True
    )

    # --------------------------------------------------
    # 3. Reuse continuity diagnostics
    # --------------------------------------------------

    continuity = check_data_continuity(
        filtered,
        indicators=indicator,
        by_country=True
    )

    report_lines = []

    for country in countries:

        availability_row = availability.loc[
            (country, indicator_name)
        ]

        first_year = availability_row["First Available Year"]
        last_year = availability_row["Last Available Year"]

        # Retrieve internal missing years.

        country_continuity = continuity.xs(
            (country, indicator_name),
            level=["Country", "Indicator"]
        )

        internal_gaps = []

        for missing in country_continuity["Missing Years List"]:
            internal_gaps.extend(missing)

        # Include missing years at the beginning and end
        # of the requested historical period.

        if pd.isna(first_year):

            missing_years = expected_years.copy()

        else:

            leading_years = list(
                range(start, int(first_year))
            )

            trailing_years = list(
                range(int(last_year) + 1, end + 1)
            )

            missing_years = sorted(
                set(
                    leading_years
                    + internal_gaps
                    + trailing_years
                )
            )

        # Format missing years into consecutive periods.

        missing_periods = format_missing_periods(
                                    missing_years
                            )

        if missing_years:

            report_lines.append(
            f"{country}: Missing periods: {missing_periods}"
    )

        else:

            report_lines.append(
            f"{country}: No missing years"
            )

    # --------------------------------------------------
    # 4. Reuse comparability filtering
    # --------------------------------------------------

    # First identify years with complete observations,
    # regardless of government coverage.

    complete_data = filter_by_comparability(
        filtered,
        indicators=indicator,
        countries=countries,
        require_same_coverage=False
    )

    complete_years = complete_data["year"].nunique()

    missing_data_years = total_years - complete_years

    coverage_column = COVERAGE_MAPPING.get(indicator)

    # Government coverage matters only for fiscal indicators.

    if coverage_column is not None:

        if coverage_column in filtered.columns:

            comparable_data = filter_by_comparability(
                filtered,
                indicators=indicator,
                countries=countries,
                require_same_coverage=True
            )

            comparable_years = comparable_data["year"].nunique()

        else:

            # Without coverage classifications, fiscal
            # comparability cannot be established.

            comparable_years = 0

        coverage_issues = complete_years - comparable_years

    else:

        comparable_years = complete_years

    # --------------------------------------------------
    # 5. Construct the HTML report
    # --------------------------------------------------

    report = (
        "<b>Data availability and continuity</b><br>"
        + "<br>".join(report_lines)
        + "<br><b>Comparability</b><br>"
        + f"Comparable years: {comparable_years}/{total_years}"
        + f"<br>Missing data years: {missing_data_years}"
    )

    if coverage_column is not None:

        report += (
            f"<br>Government coverage differences: "
            f"{coverage_issues}"
        )

    return report

def format_missing_periods(missing_years):
    """
    Format consecutive missing years as readable periods.

    Examples
    --------
    [1960, 1961, 1962, 1990]
        -> "1960 to 1962, 1990"

    [2000, 2002, 2003, 2004]
        -> "2000, 2002 to 2004"
    """

    if not missing_years:
        return "No missing years"

    years = sorted(set(missing_years))

    periods = []

    period_start = years[0]
    period_end = years[0]

    for year in years[1:]:

        if year == period_end + 1:

            period_end = year

        else:

            if period_start == period_end:
                periods.append(str(period_start))

            else:
                periods.append(
                    f"{period_start} to {period_end}"
                )

            period_start = year
            period_end = year

    # Add the final period.

    if period_start == period_end:
        periods.append(str(period_start))

    else:
        periods.append(
            f"{period_start} to {period_end}"
        )

    return ", ".join(periods)
def plot_country_comparison(
    data,
    countries,
    indicator,
    start=1980,
    end=2024,
    comparability="strict",
    year_tick_interval=5
):
    """
    Compare an economic indicator across selected countries.

    Supports strict and exploratory comparisons, missing
    observation connections, and government coverage notes.
    """

    # ========================================================
    # STEP 1: VALIDATE INPUTS
    # ========================================================

    if isinstance(countries, str):
        countries = [countries]

    if not countries:
        raise ValueError("At least one country is required.")

    if indicator not in ECONOMIC_INDICATORS:
        raise ValueError(f"Invalid indicator: {indicator}")

    if indicator not in data.columns:
        raise ValueError(f"Column not found: {indicator}")

    if start > end:
        raise ValueError("Start year must not exceed end year.")

    if comparability not in ("strict", "exploratory"):
        raise ValueError(
            "Comparability must be 'strict' or 'exploratory'."
        )

    if (
        isinstance(year_tick_interval, bool)
        or not isinstance(year_tick_interval, int)
        or year_tick_interval <= 0
    ):
        raise ValueError(
            "year_tick_interval must be a positive integer."
        )

    if data.duplicated(["country", "year"]).any():
        raise ValueError(
            "Duplicate country and year observations found."
        )

    missing_countries = (
        set(countries) - set(data["country"].dropna())
    )

    if missing_countries:
        raise ValueError(
            f"Countries not found: {missing_countries}"
        )

    # ========================================================
    # STEP 2: FILTER THE HISTORICAL PERIOD
    # ========================================================

    filtered = data.loc[
        data["country"].isin(countries)
        & data["year"].between(start, end)
    ].copy()

    # ========================================================
    # STEP 3: GENERATE COMPARABILITY REPORT
    # ========================================================

    report = get_comparison_report(
        data=filtered,
        countries=countries,
        indicator=indicator,
        start=start,
        end=end
    )

    # ========================================================
    # STEP 4: APPLY COMPARABILITY FILTERING
    # ========================================================

    if comparability == "strict":

        filtered = filter_by_comparability(
            filtered,
            indicators=indicator,
            countries=countries,
            require_same_coverage=True
        )

    if filtered.empty or filtered[indicator].notna().sum() == 0:
        raise ValueError(
            "No observations satisfy the selected criteria."
        )

    filtered = filtered.sort_values(
        ["country", "year"]
    )

    # ========================================================
    # STEP 5: REPRESENT MISSING CALENDAR YEARS
    # ========================================================

    full_index = pd.MultiIndex.from_product(
        [countries, range(start, end + 1)],
        names=["country", "year"]
    )

    filtered = (
        filtered
        .set_index(["country", "year"])
        .reindex(full_index)
        .reset_index()
    )

    indicator_name = INDICATOR_NAMES.get(
        indicator,
        indicator
    )

    # ========================================================
    # STEP 6: CREATE COUNTRY TRACES
    # ========================================================

    colours = px.colors.qualitative.Plotly

    fig = go.Figure()

    for i, country in enumerate(countries):

        colour = colours[i % len(colours)]

        country_data = filtered.loc[
            filtered["country"].eq(country)
        ].sort_values("year")

        fig.add_trace(
            go.Scatter(
                x=country_data["year"],
                y=country_data[indicator],
                mode="lines+markers",
                name=country,
                connectgaps=False,
                line=dict(
                    color=colour,
                    width=2
                ),
                marker=dict(
                    color=colour,
                    size=5
                )
            )
        )

    # ========================================================
    # STEP 7: ADD MISSING YEAR CONNECTIONS
    # ========================================================

    fig = add_missing_year_connections(
        fig=fig,
        data=filtered,
        indicator=indicator
    )

    # ========================================================
    # STEP 8: FORMAT THE FIGURE
    # ========================================================

    fig.update_layout(
        title=(
            f"{indicator_name}: Country Comparison"
            f"<br><sup>{start} to {end} | "
            f"{comparability.capitalize()} mode</sup>"
        ),
        xaxis_title="<b>Year</b>",
        yaxis_title=(
            f"<b>{indicator_name} (% of GDP)</b>"
            if indicator in GDP_PERCENTAGE_INDICATORS
            else f"<b>{indicator_name} (%)</b>"
        ),
        hovermode="x unified",
        template="plotly_white",
        height=600,
        margin=dict(
            l=70,
            r=40,
            t=100,
            b=250
        )
    )

    # ========================================================
    # STEP 9: FORMAT ECONOMIC AXES
    # ========================================================

    format_economic_axes(
        fig=fig,
        start=start,
        end=end,
        indicator=indicator,
        year_tick_interval=year_tick_interval,
        values=filtered[indicator]
    )

    # ========================================================
    # STEP 10: ADD ECONOMIC REFERENCE LINES
    # ========================================================

    add_reference_lines(
        fig=fig,
        data=filtered,
        indicator=indicator
    )

    # ========================================================
    # STEP 11: IDENTIFY GOVERNMENT COVERAGE TRANSITIONS
    # ========================================================

    # IMPORTANT CORRECTION:
    # Initialise the list before checking the indicator.
    # This ensures it exists for nonfiscal indicators.

    transition_notes = []

    coverage_column = COVERAGE_MAPPING.get(indicator)

    if coverage_column is not None:

        coverage_type = (
            "debt"
            if coverage_column == "GG_debt"
            else "budget"
        )

        coverage_data = data.loc[
            data["country"].isin(countries)
        ].copy()

        coverage_report = check_government_coverage(
            data=coverage_data,
            coverage_type=coverage_type,
            by_country=True
        )

        for country in countries:

            country_coverage = coverage_report.xs(
                country,
                level="Country"
            ).iloc[0]

            if (
                country_coverage["Coverage Pattern"]
                == "Central to General"
                and pd.notna(
                    country_coverage["Transition Year"]
                )
            ):

                transition_year = int(
                    country_coverage["Transition Year"]
                )

                if start <= transition_year <= end:

                    transition_notes.append(
                        f"{country}: Transition to general government "
                        f"coverage in {transition_year}."
                    )

    # ========================================================
    # STEP 12: ADD DIAGNOSTIC REPORT
    # ========================================================

    fig.add_annotation(
        text=report,
        xref="paper",
        yref="paper",
        x=0,
        y=-0.25,
        xanchor="left",
        yanchor="top",
        showarrow=False,
        align="left",
        font=dict(
            size=11,
            color="black"
        )
    )

    # ========================================================
    # STEP 13: ADD GOVERNMENT COVERAGE NOTES
    # ========================================================

    # Only add the annotation when transitions exist.

    if transition_notes:

        transition_text = (
            "<b>Government coverage notes</b><br>"
            + "<br>".join(transition_notes)
        )

        fig.add_annotation(
            text=transition_text,
            xref="paper",
            yref="paper",
            x=1,
            y=-0.25,
            xanchor="right",
            yanchor="top",
            showarrow=False,
            align="right",
            font=dict(
                size=10,
                color="grey"
            )
        )

    return fig
def plot_country_indicators(
    data,
    country,
    indicators,
    start=1980,
    end=2024,
    year_tick_interval=5
):
    """
    Plot multiple economic indicators for a selected country.

    Each indicator is displayed in a separate subplot with its
    own vertical scale.

    Missing observations are represented by dotted connections.
    Missing calendar years are reported as consecutive periods.

    Government coverage transitions are identified using
    check_government_coverage() and displayed as notes beneath
    the figure.

    Parameters
    ----------
    data : pd.DataFrame
        Input dataset containing economic observations.

    country : str
        Country to examine.

    indicators : str or list of str
        Economic indicators to visualise.

    start : int, default 1980
        First year of the historical period.

    end : int, default 2024
        Last year of the historical period.

    year_tick_interval : int, default 5
        Interval between horizontal axis ticks.

    Returns
    -------
    plotly.graph_objects.Figure
        Interactive figure containing the selected indicators.
    """

    # ========================================================
    # STEP 1: VALIDATE INPUTS
    # ========================================================

    if isinstance(indicators, str):
        indicators = [indicators]

    if not indicators:
        raise ValueError(
            "At least one indicator is required."
        )

    if len(indicators) != len(set(indicators)):
        raise ValueError(
            "Duplicate indicators are not allowed."
        )

    invalid = set(indicators) - set(ECONOMIC_INDICATORS)

    if invalid:
        raise ValueError(
            f"Invalid indicators: {invalid}"
        )

    if start > end:
        raise ValueError(
            "Start year must not exceed end year."
        )

    if country not in data["country"].values:
        raise ValueError(
            f"Country not found: {country}"
        )

    missing = set(indicators) - set(data.columns)

    if missing:
        raise ValueError(
            f"Missing columns: {missing}"
        )

    # ========================================================
    # STEP 2: FILTER THE HISTORICAL PERIOD
    # ========================================================

    filtered = data.loc[
        data["country"].eq(country)
        & data["year"].between(start, end)
    ].sort_values("year").copy()

    if filtered.empty:
        raise ValueError(
            "No observations in the selected period."
        )

    if filtered.duplicated(["country", "year"]).any():
        raise ValueError(
            "Duplicate country and year observations found."
        )

    # Include every calendar year in the selected period.

    filtered = (
        filtered
        .set_index("year")
        .reindex(range(start, end + 1))
        .rename_axis("year")
        .reset_index()
    )

    # Restore the selected country for reindexed observations.

    filtered["country"] = country

    # ========================================================
    # STEP 3: PREPARE THE SUBPLOT GRID
    # ========================================================

    ncols = min(2, len(indicators))

    nrows = (
        len(indicators) + ncols - 1
    ) // ncols

    fig = make_subplots(
        rows=nrows,
        cols=ncols,
        subplot_titles=[
            INDICATOR_NAMES.get(indicator, indicator)
            for indicator in indicators
        ],
        horizontal_spacing=0.15,
        vertical_spacing=0.12
    )

    colours = px.colors.qualitative.Plotly

    report_lines = []
    transition_notes = []

    total_years = end - start + 1

    expected_years = set(
        range(start, end + 1)
    )

    # ========================================================
    # STEP 4: PREPARE GOVERNMENT COVERAGE DIAGNOSTICS
    # ========================================================

    # Use the complete historical dataset for the selected
    # country rather than the restricted plotting period.

    country_history = data.loc[
        data["country"].eq(country)
    ].copy()

    coverage_reports = {}

    coverage_types = {
        "GG_budg": "budget",
        "GG_debt": "debt"
    }

    for indicator in indicators:

        coverage_column = COVERAGE_MAPPING.get(indicator)

        if coverage_column is None:
            continue

        coverage_type = coverage_types[coverage_column]

        # Calculate each coverage diagnostic only once.

        if coverage_type not in coverage_reports:

            coverage_reports[coverage_type] = (
                check_government_coverage(
                    data=country_history,
                    coverage_type=coverage_type,
                    by_country=True
                )
            )

    # ========================================================
    # STEP 5: CREATE INDICATOR SUBPLOTS
    # ========================================================
    
    for i, indicator in enumerate(indicators):

        row = i // ncols + 1
        col = i % ncols + 1

        colour = colours[i % len(colours)]

        indicator_name = INDICATOR_NAMES.get(
            indicator,
            indicator
        )

        # ----------------------------------------------------
        # 5A. Plot the observed values
        # ----------------------------------------------------

        fig.add_trace(
            go.Scatter(
                x=filtered["year"],
                y=filtered[indicator],
                mode="lines+markers",
                name=indicator_name,
                connectgaps=False,
                line=dict(
                    color=colour,
                    width=2
                ),
                marker=dict(
                    color=colour,
                    size=5
                )
            ),
            row=row,
            col=col
        )

        # ----------------------------------------------------
        # 5B. Add missing year connections
        # ----------------------------------------------------

        fig = add_missing_year_connections(
            fig=fig,
            data=filtered,
            indicator=indicator,
            row=row,
            col=col,
            trace_name=indicator_name
        )

        # ----------------------------------------------------
        # 5C. Format the economic axes
        # ----------------------------------------------------

        format_economic_axes(
            fig=fig,
            start=start,
            end=end,
            indicator=indicator,
            year_tick_interval=year_tick_interval,
            values=filtered[indicator],
            row=row,
            col=col
        )

        # ----------------------------------------------------
        # 5D. Add economic reference lines
        # ----------------------------------------------------

        add_reference_lines(
            fig=fig,
            data=filtered,
            indicator=indicator,
            row=row,
            col=col
        )

        # ----------------------------------------------------
        # 5E. Standardise axis labels
        # ----------------------------------------------------

        if indicator in GDP_PERCENTAGE_INDICATORS:

            yaxis_title = (
                f"<b>{indicator_name} (% of GDP)</b>"
            )

        else:

            yaxis_title = (
                f"<b>{indicator_name} (%)</b>"
            )

        fig.update_xaxes(
            title_text="<b>Year</b>",
            title_font=dict(size=12),
            row=row,
            col=col
        )

        fig.update_yaxes(
            title_text=yaxis_title,
            title_font=dict(size=12),
            row=row,
            col=col
        )

        # ----------------------------------------------------
        # 5F. Identify missing observations
        # ----------------------------------------------------

        available_years = set(
            filtered.loc[
                filtered[indicator].notna(),
                "year"
            ]
        )

        missing_years = sorted(
            expected_years - available_years
        )

        missing_periods = format_missing_periods(
            missing_years
        )

        if missing_years:

            availability_text = (
                f"Missing periods: {missing_periods}"
            )

        else:

            availability_text = "No missing years"

        report_lines.append(
            f"<b>{indicator_name}</b>: "
            f"{availability_text}"
        )

        # ----------------------------------------------------
        # 5G. Identify government coverage transitions
        # ----------------------------------------------------
        

        coverage_column = COVERAGE_MAPPING.get(indicator)

        if coverage_column is not None:

            coverage_type = coverage_types[coverage_column]

            coverage_report = coverage_reports[
                coverage_type
            ]

            # Select the government coverage classification
            # corresponding to this country and coverage type.

            coverage_label = coverage_type.capitalize()

            coverage_index = (
                country,
                coverage_label
            )

            if coverage_index in coverage_report.index:

                coverage = coverage_report.loc[
                    coverage_index
                ]

                # Report only genuine transitions.

                if (
                    coverage["Coverage Pattern"]
                    == "Central to General"
                    and pd.notna(coverage["Transition Year"])
                ):

                    transition_year = int(
                        coverage["Transition Year"]
                    )

                    if start <= transition_year <= end:

                        transition_notes.append(
                            f"{indicator_name}: "
                            f"Transition to general government "
                            f"coverage in {transition_year}."
                        )

    # ========================================================
    # STEP 6: FORMAT THE FIGURE
    # ========================================================

    fig.update_layout(
        title=(
            f"<b>{country}: Economic Indicators </b>"
            f"({start} to {end})"
        ),
        height=max(
            550,
            380 * nrows + 250
        ),
        width=1100,
        template="plotly_white",
        hovermode="closest",
        showlegend=False,
        margin=dict(
            l=110,
            r=60,
            t=110,
            b=170 + 30 * len(indicators)
        )
    )

    # ========================================================
    # STEP 7: ADD DATA AVAILABILITY REPORT
    # ========================================================

    report = (
        "<b>Data availability and continuity</b><br>"
        + "<br>".join(report_lines)
    )

    fig.add_annotation(
        text=report,
        xref="paper",
        yref="paper",
        x=0,
        y=-0.12,
        xanchor="left",
        yanchor="top",
        showarrow=False,
        align="left",
        font=dict(
            size=11,
            color="black"
        )
    )

    # ========================================================
    # STEP 8: ADD GOVERNMENT COVERAGE NOTES
    # ========================================================

    if transition_notes:

        transition_text = (
            "<b>Government coverage notes</b><br>"
            + "<br>".join(transition_notes)
        )

        fig.add_annotation(
            text=transition_text,
            xref="paper",
            yref="paper",
            x=1,
            y=-0.12,
            xanchor="right",
            yanchor="top",
            showarrow=False,
            align="right",
            font=dict(
                size=10,
                color="grey"
            )
        )

    return fig

def plot_comparison_dashboard(
    data,
    countries,
    indicators,
    start=1980,
    end=2024,
    comparability="strict",
    year_tick_interval=5
):
    """Compare multiple indicators across selected countries."""

    if isinstance(countries, str):
        countries = [countries]

    if isinstance(indicators, str):
        indicators = [indicators]

    if not countries:
        raise ValueError(
            "At least one country is required."
        )

    if not indicators:
        raise ValueError(
            "At least one indicator is required."
        )

    if comparability not in ["strict", "exploratory"]:
        raise ValueError(
            "Comparability must be 'strict' or 'exploratory'."
        )

    figures = {}

    for indicator in indicators:

        figures[indicator] = plot_country_comparison(
            data=data,
            countries=countries,
            indicator=indicator,
            start=start,
            end=end,
            comparability=comparability,
            year_tick_interval=year_tick_interval
        )

    return figures



def plot_country_ranking(
    ranking,
    orientation="horizontal",
    show_average=True
):
    """
    Plot annual or period country rankings.

    Supports horizontal and vertical bar charts.

    The reference line represents the unweighted average
    across all eligible countries, not only those displayed.

    Government coverage information is displayed for
    fiscal indicators.
    """

    # ========================================================
    # STEP 1: VALIDATE INPUTS
    # ========================================================

    if orientation not in ("horizontal", "vertical"):
        raise ValueError(
            "orientation must be 'horizontal' or 'vertical'."
        )

    if ranking.empty:
        raise ValueError("Cannot plot an empty ranking.")

    # ========================================================
    # STEP 2: RETRIEVE RANKING METADATA
    # ========================================================

    title = ranking.attrs.get(
        "title",
        "Country Rankings"
    )

    average = ranking.attrs.get(
        "average",
        float("nan")
    )

    country_count = ranking.attrs.get(
        "country_count"
    )

    indicator_code = ranking.attrs.get(
        "indicator"
    )

    government_coverage = ranking.attrs.get(
        "government_coverage"
    )

    # ========================================================
    # STEP 3: IDENTIFY THE ECONOMIC INDICATOR
    # ========================================================

    excluded_columns = {
        "Country",
        "Difference from average (%)",
        "Available Years",
        "Data Coverage"
    }

    indicator_columns = [
        column
        for column in ranking.columns
        if column not in excluded_columns
    ]

    if len(indicator_columns) != 1:
        raise ValueError(
            "Ranking must contain exactly one indicator value column."
        )

    indicator_name = indicator_columns[0]

    # Determine the appropriate economic unit.

    if indicator_code in GDP_PERCENTAGE_INDICATORS:

        axis_title = (
            f"<b>{indicator_name} (% of GDP)</b>"
        )

    else:

        axis_title = (
            f"<b>{indicator_name} (%)</b>"
        )

    # ========================================================
    # STEP 4: EXTRACT RANKING VALUES
    # ========================================================

    countries = ranking["Country"].tolist()

    values = ranking[indicator_name].tolist()

    # ========================================================
    # STEP 5: PREPARE THE REFERENCE AVERAGE LABEL
    # ========================================================

    average_text = None

    if show_average and pd.notna(average):

        if country_count is not None:

            average_text = (
                f"Average across {country_count} "
                f"eligible countries: {average:.2f}%"
            )

        else:

            average_text = (
                f"Average: {average:.2f}%"
            )

    # ========================================================
    # STEP 6: CREATE THE FIGURE
    # ========================================================

    fig = go.Figure()

    if orientation == "horizontal":

        # ----------------------------------------------------
        # 6A. Horizontal ranking
        # ----------------------------------------------------

        fig.add_trace(
            go.Bar(
                x=values,
                y=countries,
                orientation="h",
                name=indicator_name,
                text=[
                    f"{value:.2f}"
                    for value in values
                ],
                textposition="auto",
                hovertemplate=(
                    "%{y}<br>"
                    f"{indicator_name}: "
                    "%{x:.2f}%<extra></extra>"
                )
            )
        )

        # Highest ranked country at the top.

        fig.update_yaxes(
            autorange="reversed",
            title=None
        )

        fig.update_xaxes(
            title_text=axis_title,
            zeroline=True
        )

        # ----------------------------------------------------
        # 6B. Add reference average
        # ----------------------------------------------------

        if average_text is not None:

            fig.add_vline(
                x=average,
                line_dash="dash",
                line_color="grey"
            )

            # Position the average label above the plot.

            fig.add_annotation(
                x=average,
                y=1.04,
                xref="x",
                yref="paper",
                text=average_text,
                showarrow=False,
                xanchor="left",
                yanchor="bottom",
                font=dict(
                    size=11,
                    color="grey"
                )
            )

    else:

        # ----------------------------------------------------
        # 6C. Vertical ranking
        # ----------------------------------------------------

        fig.add_trace(
            go.Bar(
                x=countries,
                y=values,
                orientation="v",
                name=indicator_name,
                text=[
                    f"{value:.2f}"
                    for value in values
                ],
                textposition="auto",
                hovertemplate=(
                    "%{x}<br>"
                    f"{indicator_name}: "
                    "%{y:.2f}%<extra></extra>"
                )
            )
        )

        fig.update_xaxes(
            title=None
        )

        fig.update_yaxes(
            title_text=axis_title,
            zeroline=True
        )

        # ----------------------------------------------------
        # 6D. Add reference average
        # ----------------------------------------------------

        if average_text is not None:

            fig.add_hline(
                y=average,
                line_dash="dash",
                line_color="grey"
            )

            fig.add_annotation(
                x=1,
                y=average,
                xref="paper",
                yref="y",
                text=average_text,
                showarrow=False,
                xanchor="right",
                yanchor="bottom",
                yshift=15,
                font=dict(
                    size=11,
                    color="grey"
                )
            )

    # ========================================================
    # STEP 7: FORMAT THE FIGURE
    # ========================================================

    fig.update_layout(
        title=dict(
            text=f"<b>{title}</b>",
            x=0.5,
            xanchor="center",
            font=dict(size=17)
        ),
        template="plotly_white",
        width=950,
        height=(
            max(500, len(countries) * 45)
            if orientation == "horizontal"
            else 600
        ),
        showlegend=False,
        margin=dict(
            l=110,
            r=70,
            t=150,
            b=130
        )
    )

    # ========================================================
    # STEP 8: ADD GOVERNMENT COVERAGE INFORMATION
    # ========================================================

    coverage_column = COVERAGE_MAPPING.get(
        indicator_code
    )

    if coverage_column is not None:

        if government_coverage == "General":

            coverage_text = (
                "Government coverage: General government"
            )

        elif government_coverage == "Central":

            coverage_text = (
                "Government coverage: Central government"
            )

        else:

            coverage_text = (
                "Government coverage: Not restricted. "
                "Central and general government "
                "observations may be included."
            )

        fig.add_annotation(
            text=coverage_text,
            xref="paper",
            yref="paper",
            x=1,
            y=-0.18,
            xanchor="right",
            yanchor="top",
            showarrow=False,
            align="right",
            font=dict(
                size=10,
                color="grey"
            )
        )

    return fig


def plot_period_growth(
    data,
    country,
    period_length=10,
    start=1960,
    end=2024,
    year_tick_interval=10
):
    """
    Plot annual real GDP growth alongside cumulative
    real GDP growth over five year periods or decades.

    Cumulative growth is calculated using compound growth.

    Only periods containing all required annual observations
    are assigned a cumulative growth value.

    Missing observations and incomplete periods are
    reported beneath the figure.

    Parameters
    ----------
    data : pd.DataFrame
        Dataset containing country, year and rgc.

    country : str
        Country to examine.

    period_length : int, default 10
        Length of periods. Must be 5 or 10.

    start : int, default 1960
        First year of the historical period.

    end : int, default 2024
        Last year of the historical period.

    year_tick_interval : int, default 10
        Interval between horizontal axis ticks.

    Returns
    -------
    plotly.graph_objects.Figure
        Figure displaying annual and cumulative real GDP growth.
    """

    # ========================================================
    # STEP 1: VALIDATE INPUTS
    # ========================================================

    required_columns = {"country", "year", "rgc"}

    missing_columns = required_columns - set(data.columns)

    if missing_columns:
        raise ValueError(
            f"Missing columns: {missing_columns}"
        )

    if period_length not in (5, 10):
        raise ValueError(
            "period_length must be 5 or 10."
        )

    if start > end:
        raise ValueError(
            "Start year must not exceed end year."
        )

    if country not in data["country"].values:
        raise ValueError(
            f"Country not found: {country}"
        )

    # ========================================================
    # STEP 2: FILTER THE HISTORICAL DATA
    # ========================================================

    filtered = data.loc[
        data["country"].eq(country)
        & data["year"].between(start, end)
    ].copy()

    if filtered.empty:
        raise ValueError(
            "No observations in the selected period."
        )

    if filtered["year"].duplicated().any():
        raise ValueError(
            "Duplicate year observations found."
        )

    filtered = filtered.sort_values("year")

    # ========================================================
    # STEP 3: REPRESENT ALL CALENDAR YEARS
    # ========================================================

    filtered = (
        filtered
        .set_index("year")
        .reindex(range(start, end + 1))
        .rename_axis("year")
        .reset_index()
    )

    filtered["country"] = country

    if filtered["rgc"].notna().sum() == 0:
        raise ValueError(
            "No real GDP growth observations are available."
        )

    # ========================================================
    # STEP 4: CALCULATE ANNUAL GROWTH FACTORS
    # ========================================================

    filtered["growth_factor"] = (
        1 + filtered["rgc"] / 100
    )

    # ========================================================
    # STEP 5: IDENTIFY HISTORICAL PERIODS
    # ========================================================

    filtered["period"] = (
        filtered["year"] // period_length
    ) * period_length

    # ========================================================
    # STEP 6: CALCULATE CUMULATIVE GROWTH
    # ========================================================

    period_growth = (
        filtered
        .groupby("period")
        .agg(
            observations=("rgc", "count"),
            compounded_factor=(
                "growth_factor",
                lambda x: x.prod(min_count=1)
            )
        )
        .reset_index()
    )

    # Calculate cumulative growth using compounding.

    period_growth["cumulative_growth"] = (
        period_growth["compounded_factor"] - 1
    ) * 100

    # ========================================================
    # STEP 7: IDENTIFY COMPLETE AND INCOMPLETE PERIODS
    # ========================================================

    # A complete period must:
    #
    # 1. Fall entirely within the selected historical range.
    # 2. Contain all required annual growth observations.

    period_growth["period_end"] = (
        period_growth["period"] + period_length - 1
    )

    period_growth["complete_calendar_period"] = (
        (period_growth["period"] >= start)
        & (period_growth["period_end"] <= end)
    )

    period_growth["complete_observations"] = (
        period_growth["observations"] == period_length
    )

    period_growth["complete_period"] = (
        period_growth["complete_calendar_period"]
        & period_growth["complete_observations"]
    )

    # Do not report cumulative growth for incomplete periods.

    period_growth["cumulative_growth"] = (
        period_growth["cumulative_growth"].where(
            period_growth["complete_period"]
        )
    )

    # ========================================================
    # STEP 8: PREPARE PERIOD LABELS
    # ========================================================

    period_growth["period_label"] = (
        period_growth["period"].astype(str)
        + " to "
        + period_growth["period_end"].astype(str)
    )

    period_name = (
        "Decade"
        if period_length == 10
        else "Five Year Period"
    )

    # ========================================================
    # STEP 9: PREPARE THE SUBPLOTS
    # ========================================================

    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=[
            "Annual Real GDP Growth",
            f"Cumulative Real GDP Growth by {period_name}"
        ],
        horizontal_spacing=0.15
    )

    # ========================================================
    # STEP 10: PLOT ANNUAL REAL GDP GROWTH
    # ========================================================

    fig.add_trace(
        go.Scatter(
            x=filtered["year"],
            y=filtered["rgc"],
            mode="lines+markers",
            name="Annual Real GDP Growth",
            connectgaps=False,
            line=dict(
                color="blue",
                width=2
            ),
            marker=dict(
                color="blue",
                size=4
            ),
            hovertemplate=(
                "Year: %{x}<br>"
                "Annual growth: %{y:.2f}%"
                "<extra></extra>"
            )
        ),
        row=1,
        col=1
    )

    # ========================================================
    # STEP 11: CONNECT OBSERVATIONS ACROSS INTERNAL GAPS
    # ========================================================

    # Reuse the helper developed for the other visualisations.

    fig = add_missing_year_connections(
        fig=fig,
        data=filtered,
        indicator="rgc",
        row=1,
        col=1,
        trace_name="Annual Real GDP Growth"
    )

    # ========================================================
    # STEP 12: PLOT CUMULATIVE REAL GDP GROWTH
    # ========================================================

    # Positive growth is blue.
    # Negative growth is red.
    # Incomplete periods have no bar.

    bar_colours = [
        (
            "blue"
            if value >= 0
            else "red"
        )
        if pd.notna(value)
        else "lightgrey"
        for value in period_growth["cumulative_growth"]
    ]

    fig.add_trace(
        go.Bar(
            x=period_growth["period_label"],
            y=period_growth["cumulative_growth"],
            name="Cumulative Real GDP Growth",
            marker_color=bar_colours,
            text=period_growth["cumulative_growth"].round(1),
            texttemplate="%{text:+.1f}%",
            textposition="outside",
            hovertemplate=(
                "Period: %{x}<br>"
                "Cumulative growth: %{y:+.2f}%"
                "<extra></extra>"
            )
        ),
        row=1,
        col=2
    )

    # ========================================================
    # STEP 13: ADD REFERENCE LINES
    # ========================================================

    add_reference_lines(
        fig=fig,
        data=filtered,
        indicator="rgc",
        row=1,
        col=1
    )

    fig.add_hline(
        y=0,
        line_color="black",
        line_width=1.5,
        row=1,
        col=2
    )

    # ========================================================
    # STEP 14: STANDARDISE AXES
    # ========================================================

    format_economic_axes(
        fig=fig,
        start=start,
        end=end,
        indicator="rgc",
        year_tick_interval=year_tick_interval,
        values=filtered["rgc"],
        row=1,
        col=1
    )

    fig.update_xaxes(
        title_text="<b>Year</b>",
        title_font=dict(size=12),
        row=1,
        col=1
    )

    fig.update_yaxes(
        title_text="<b>Annual Real GDP Growth (%)</b>",
        title_font=dict(size=12),
        ticksuffix="%",
        row=1,
        col=1
    )

    fig.update_xaxes(
        title_text=f"<b>{period_name}</b>",
        title_font=dict(size=12),
        tickangle=45,
        showline=True,
        linewidth=1.5,
        linecolor="black",
        row=1,
        col=2
    )

    fig.update_yaxes(
        title_text="<b>Cumulative Real GDP Growth (%)</b>",
        title_font=dict(size=12),
        ticksuffix="%",
        showline=True,
        linewidth=1.5,
        linecolor="black",
        showgrid=True,
        gridcolor="lightgrey",
        row=1,
        col=2
    )

    fig.update_yaxes(
        automargin=True
    )

    # ========================================================
    # STEP 15: PREPARE MISSING YEAR DIAGNOSTICS
    # ========================================================

    expected_years = set(
        range(start, end + 1)
    )

    available_years = set(
        filtered.loc[
            filtered["rgc"].notna(),
            "year"
        ]
    )

    missing_years = sorted(
        expected_years - available_years
    )

    if missing_years:

        missing_periods = format_missing_periods(
            missing_years
        )

        availability_text = (
            f"Missing periods: {missing_periods}"
        )

    else:

        availability_text = "No missing years"

    # ========================================================
    # STEP 16: IDENTIFY INCOMPLETE PERIODS
    # ========================================================

    incomplete_periods = period_growth.loc[
        ~period_growth["complete_period"]
    ]

    incomplete_labels = (
        incomplete_periods["period_label"].tolist()
    )

    if incomplete_labels:

        incomplete_text = (
            "Incomplete periods: "
            + ", ".join(incomplete_labels)
        )

    else:

        incomplete_text = "No incomplete periods"

    # ========================================================
    # STEP 17: FORMAT THE FIGURE
    # ========================================================

    fig.update_layout(
        title=dict(
            text=(
                f"<b>{country}: Historical Real GDP Growth</b>"
                f"<br><sup>{start} to {end}</sup>"
            ),
            x=0.5,
            xanchor="center",
            font=dict(size=18)
        ),
        template="plotly_white",
        width=1500,
        height=800,
        showlegend=False,
        hovermode="closest",
        margin=dict(
            l=110,
            r=60,
            t=140,
            b=260
        )
    )

    # ========================================================
    # STEP 18: ADD DIAGNOSTIC REPORT
    # ========================================================

    report = (
        "<b>Data availability and continuity</b><br>"
        + f"Annual Real GDP Growth: {availability_text}"
        + "<br>"
        + "<br><b>Cumulative growth diagnostics</b><br>"
        + incomplete_text
        + "<br>"
        + "Cumulative growth is reported only for "
        "complete periods."
    )

    fig.add_annotation(
        text=report,
        xref="paper",
        yref="paper",
        x=0,
        y=-0.25,
        xanchor="left",
        yanchor="top",
        showarrow=False,
        align="left",
        font=dict(
            size=11,
            color="black"
        )
    )

    return fig

def plot_fiscal_indicators(
    data,
    country,
    start,
    end,
    year_tick_interval=10
):
    """
    Plot government revenue, expenditure and fiscal balances.

    The first subplot displays government revenue, primary
    expenditure and total expenditure.

    The second subplot displays the primary fiscal balance
    and the overall fiscal balance.

    Missing observations are connected with dotted lines.

    Data availability and government coverage information
    are displayed beneath the figure.

    Parameters
    ----------
    data : pd.DataFrame
        Dataset containing fiscal indicators.

    country : str
        Country to examine.

    start : int
        First year of the historical period.

    end : int
        Last year of the historical period.

    year_tick_interval : int, default 10
        Interval between horizontal axis ticks.

    Returns
    -------
    plotly.graph_objects.Figure
        Interactive figure containing fiscal indicators.
    """

    # ========================================================
    # STEP 1: VALIDATE INPUTS
    # ========================================================

    indicators = ["rev", "exp", "prim_exp", "pb"]

    required_columns = {"year", *indicators}

    missing_columns = required_columns - set(data.columns)

    if missing_columns:
        raise ValueError(
            f"Missing columns: {missing_columns}"
        )

    if start > end:
        raise ValueError(
            "Start year must not exceed end year."
        )

    # ========================================================
    # STEP 2: FILTER THE HISTORICAL PERIOD
    # ========================================================

    if "country" in data.columns:

        filtered = data.loc[
            data["country"].eq(country)
            & data["year"].between(start, end)
        ].copy()

    else:

        filtered = data.loc[
            data["year"].between(start, end)
        ].copy()

    if filtered.empty:
        raise ValueError(
            "No observations in the selected period."
        )

    if filtered["year"].duplicated().any():
        raise ValueError(
            "Duplicate year observations found."
        )

    filtered = filtered.sort_values("year")

    # ========================================================
    # STEP 3: CALCULATE THE OVERALL FISCAL BALANCE
    # ========================================================

    # Overall fiscal balance = Revenue - Total Expenditure

    filtered["fb"] = (
        filtered["rev"] - filtered["exp"]
    )

    # ========================================================
    # STEP 4: REPRESENT ALL CALENDAR YEARS
    # ========================================================

    filtered = (
        filtered
        .set_index("year")
        .reindex(range(start, end + 1))
        .rename_axis("year")
        .reset_index()
    )

    # ========================================================
    # STEP 5: PREPARE THE SUBPLOTS
    # ========================================================

    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=[
            "Government Revenue and Expenditure",
            "Fiscal Balances"
        ],
        horizontal_spacing=0.12
    )

    # ========================================================
    # STEP 6: DEFINE INDICATOR STYLES
    # ========================================================

    styles = {
        "rev": {
            "name": "Government Revenue",
            "color": "blue",
            "dash": "solid",
            "col": 1
        },
        "prim_exp": {
            "name": "Primary Expenditure",
            "color": "red",
            "dash": "solid",
            "col": 1
        },
        "exp": {
            "name": "Total Expenditure",
            "color": "red",
            "dash": "dash",
            "col": 1
        },
        "pb": {
            "name": "Primary Balance",
            "color": "green",
            "dash": "solid",
            "col": 2
        },
        "fb": {
            "name": "Overall Fiscal Balance",
            "color": "green",
            "dash": "dash",
            "col": 2
        }
    }

    # ========================================================
    # STEP 7: PLOT THE FISCAL INDICATORS
    # ========================================================

    for indicator, style in styles.items():

        # ----------------------------------------------------
        # 7A. Plot observed values
        # ----------------------------------------------------

        fig.add_trace(
            go.Scatter(
                x=filtered["year"],
                y=filtered[indicator],
                mode="lines",
                name=style["name"],
                connectgaps=False,
                line=dict(
                    color=style["color"],
                    dash=style["dash"],
                    width=2
                )
            ),
            row=1,
            col=style["col"]
        )

        # ----------------------------------------------------
        # 7B. Connect observations across internal gaps
        # ----------------------------------------------------

        valid = filtered.dropna(
            subset=[indicator]
        )

        years = valid["year"].to_numpy()
        values = valid[indicator].to_numpy()

        for i in range(len(years) - 1):

            if years[i + 1] - years[i] > 1:

                fig.add_trace(
                    go.Scatter(
                        x=[
                            years[i],
                            years[i + 1]
                        ],
                        y=[
                            values[i],
                            values[i + 1]
                        ],
                        mode="lines",
                        line=dict(
                            color=style["color"],
                            dash="dot",
                            width=2
                        ),
                        showlegend=False,
                        hoverinfo="skip"
                    ),
                    row=1,
                    col=style["col"]
                )

    # ========================================================
    # STEP 8: STANDARDISE ECONOMIC AXES
    # ========================================================

    # Government revenue and expenditure

    format_economic_axes(
        fig=fig,
        start=start,
        end=end,
        indicator="rev",
        year_tick_interval=year_tick_interval,
        values=filtered["rev"],
        row=1,
        col=1
    )

    # Fiscal balances

    format_economic_axes(
        fig=fig,
        start=start,
        end=end,
        indicator="pb",
        year_tick_interval=year_tick_interval,
        values=filtered["pb"],
        row=1,
        col=2
    )

    # Add zero reference line for fiscal balances.

    add_reference_lines(
        fig=fig,
        data=filtered,
        indicator="pb",
        row=1,
        col=2
    )

    # Standardise horizontal axis titles.

    fig.update_xaxes(
        title_text="<b>Year</b>",
        title_font=dict(size=12)
    )

    # Standardise vertical axis titles.

    fig.update_yaxes(
        title_text="<b>Percentage of GDP (%)</b>",
        title_font=dict(size=12),
        ticksuffix="%",
        row=1,
        col=1
    )

    fig.update_yaxes(
        title_text="<b>Fiscal Balance (% of GDP)</b>",
        title_font=dict(size=12),
        ticksuffix="%",
        row=1,
        col=2
    )

    # Allow sufficient space for axis labels.

    fig.update_yaxes(
        autorange=True,
        automargin=True
    )

    # ========================================================
    # STEP 9: PREPARE DATA AVAILABILITY DIAGNOSTICS
    # ========================================================

    expected_years = set(
        range(start, end + 1)
    )

    report_lines = []

    for indicator, style in styles.items():

        available_years = set(
            filtered.loc[
                filtered[indicator].notna(),
                "year"
            ]
        )

        missing_years = sorted(
            expected_years - available_years
        )

        if missing_years:

            missing_periods = format_missing_periods(
                missing_years
            )

            availability_text = (
                f"Missing periods: {missing_periods}"
            )

        else:

            availability_text = "No missing years"

        report_lines.append(
            f"<b>{style['name']}</b>: "
            f"{availability_text}"
        )

    # ========================================================
    # STEP 10: CHECK GOVERNMENT COVERAGE
    # ========================================================

    transition_notes = []

    # All indicators in this figure use budget coverage.

    if (
        "country" in data.columns
        and "GG_budg" in data.columns
    ):

        country_history = data.loc[
            data["country"].eq(country)
        ].copy()

        coverage_report = check_government_coverage(
            data=country_history,
            by_country=True
        )

        coverage_index = (
            country,
            "Budget"
        )

        if coverage_index in coverage_report.index:

            coverage = coverage_report.loc[
                coverage_index
            ]

            if (
                coverage["Coverage Pattern"]
                == "Central to General"
                and pd.notna(
                    coverage["Transition Year"]
                )
            ):

                transition_year = int(
                    coverage["Transition Year"]
                )

                if start <= transition_year <= end:

                    transition_notes.append(
                        "Transition to general government "
                        f"coverage in {transition_year}."
                    )

    # ========================================================
    # STEP 11: FORMAT THE FIGURE
    # ========================================================

    fig.update_layout(
        title=dict(
            text=(
                f"<b>{country}: Government Revenue, "
                "Expenditure and Fiscal Balances</b>"
            ),
            x=0.5,
            xanchor="center",
            font=dict(size=18)
        ),
        template="plotly_white",
        height=850,
        width=1500,
        hovermode="x unified",
        legend=dict(
            orientation="h",
            yanchor="top",
            y=-0.13,
            xanchor="center",
            x=0.5,
            font=dict(size=12)
        ),
        margin=dict(
            l=110,
            r=60,
            t=160,
            b=320
        )
    )

    # ========================================================
    # STEP 12: ADD DATA AVAILABILITY REPORT
    # ========================================================

    report = (
        "<b>Data availability and continuity</b><br>"
        + "<br>".join(report_lines)
    )

    fig.add_annotation(
        text=report,
        xref="paper",
        yref="paper",
        x=0,
        y=-0.30,
        xanchor="left",
        yanchor="top",
        showarrow=False,
        align="left",
        font=dict(
            size=11,
            color="black"
        )
    )

    # ========================================================
    # STEP 13: ADD GOVERNMENT COVERAGE NOTES
    # ========================================================

    if transition_notes:

        transition_text = (
            "<b>Government coverage notes</b><br>"
            + "<br>".join(transition_notes)
        )

        fig.add_annotation(
            text=transition_text,
            xref="paper",
            yref="paper",
            x=0,
            y=-0.70,
            xanchor="left",
            yanchor="top",
            showarrow=False,
            align="left",
            font=dict(
                size=10,
                color="grey"
            )
        )

    return fig



def plot_interest_expenditure(
    data,
    country,
    start,
    end,
    year_tick_interval=10
):
    """
    Plot historical government interest expenditure.

    The first subplot displays interest expenditure as a
    percentage of GDP.

    The second subplot displays interest expenditure as a
    percentage of total government expenditure.

    Missing observations are connected with dotted lines.

    Data availability and government coverage information
    are displayed beneath the figure.

    Parameters
    ----------
    data : pd.DataFrame
        Dataset containing interest expenditure and
        total government expenditure.

    country : str
        Country to examine.

    start : int
        First year of the historical period.

    end : int
        Last year of the historical period.

    year_tick_interval : int, default 10
        Interval between horizontal axis ticks.

    Returns
    -------
    plotly.graph_objects.Figure
        Interactive figure containing interest expenditure.
    """

    # ========================================================
    # STEP 1: VALIDATE INPUTS
    # ========================================================

    required_columns = {"year", "ie", "exp"}

    missing_columns = required_columns - set(data.columns)

    if missing_columns:
        raise ValueError(
            f"Missing columns: {missing_columns}"
        )

    if start > end:
        raise ValueError(
            "Start year must not exceed end year."
        )

    # ========================================================
    # STEP 2: FILTER THE HISTORICAL PERIOD
    # ========================================================

    if "country" in data.columns:

        filtered = data.loc[
            data["country"].eq(country)
            & data["year"].between(start, end)
        ].copy()

    else:

        filtered = data.loc[
            data["year"].between(start, end)
        ].copy()

    if filtered.empty:
        raise ValueError(
            "No observations in the selected period."
        )

    if filtered["year"].duplicated().any():
        raise ValueError(
            "Duplicate year observations found."
        )

    filtered = filtered.sort_values("year")

    # ========================================================
    # STEP 3: CALCULATE THE INTEREST EXPENDITURE SHARE
    # ========================================================

    # Interest share = Interest expenditure / Total expenditure

    # Both original indicators are expressed as percentages
    # of GDP, so their ratio gives the share of expenditure.

    filtered["interest_share"] = (
        filtered["ie"]
        / filtered["exp"].where(filtered["exp"] > 0)
        * 100
    )

    # ========================================================
    # STEP 4: REPRESENT ALL CALENDAR YEARS
    # ========================================================

    filtered = (
        filtered
        .set_index("year")
        .reindex(range(start, end + 1))
        .rename_axis("year")
        .reset_index()
    )

    # ========================================================
    # STEP 5: PREPARE THE SUBPLOTS
    # ========================================================

    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=[
            "Interest Expenditure as % of GDP",
            "Interest Expenditure as % of Government Expenditure"
        ],
        horizontal_spacing=0.12
    )

    # ========================================================
    # STEP 6: DEFINE INDICATOR STYLES
    # ========================================================

    styles = {
        "ie": {
            "name": "Interest Expenditure (% of GDP)",
            "color": "red",
            "col": 1
        },
        "interest_share": {
            "name": "Interest Share of Expenditure",
            "color": "blue",
            "col": 2
        }
    }

    # ========================================================
    # STEP 7: PLOT THE INTEREST EXPENDITURE INDICATORS
    # ========================================================

    for indicator, style in styles.items():

        # ----------------------------------------------------
        # 7A. Plot observed values
        # ----------------------------------------------------

        fig.add_trace(
            go.Scatter(
                x=filtered["year"],
                y=filtered[indicator],
                mode="lines",
                name=style["name"],
                connectgaps=False,
                line=dict(
                    color=style["color"],
                    width=2
                )
            ),
            row=1,
            col=style["col"]
        )

        # ----------------------------------------------------
        # 7B. Connect observations across internal gaps
        # ----------------------------------------------------

        valid = filtered.dropna(
            subset=[indicator]
        )

        years = valid["year"].to_numpy()
        values = valid[indicator].to_numpy()

        for i in range(len(years) - 1):

            if years[i + 1] - years[i] > 1:

                fig.add_trace(
                    go.Scatter(
                        x=[
                            years[i],
                            years[i + 1]
                        ],
                        y=[
                            values[i],
                            values[i + 1]
                        ],
                        mode="lines",
                        line=dict(
                            color=style["color"],
                            dash="dot",
                            width=2
                        ),
                        showlegend=False,
                        hoverinfo="skip"
                    ),
                    row=1,
                    col=style["col"]
                )

    # ========================================================
    # STEP 8: STANDARDISE ECONOMIC AXES
    # ========================================================

    # Interest expenditure as a percentage of GDP.

    format_economic_axes(
        fig=fig,
        start=start,
        end=end,
        indicator="ie",
        year_tick_interval=year_tick_interval,
        values=filtered["ie"],
        row=1,
        col=1
    )

    # Interest expenditure as a share of government expenditure.

    format_economic_axes(
        fig=fig,
        start=start,
        end=end,
        indicator="interest_share",
        year_tick_interval=year_tick_interval,
        values=filtered["interest_share"],
        row=1,
        col=2
    )

    # Standardise horizontal axis titles.

    fig.update_xaxes(
        title_text="<b>Year</b>",
        title_font=dict(size=12)
    )

    # Standardise vertical axis titles.

    fig.update_yaxes(
        title_text="<b>Interest Expenditure (% of GDP)</b>",
        title_font=dict(size=12),
        ticksuffix="%",
        row=1,
        col=1
    )

    fig.update_yaxes(
        title_text="<b>Share of Government Expenditure (%)</b>",
        title_font=dict(size=12),
        ticksuffix="%",
        row=1,
        col=2
    )

    # Ensure sufficient space for axis labels.

    fig.update_yaxes(
        automargin=True
    )

    # ========================================================
    # STEP 9: PREPARE DATA AVAILABILITY DIAGNOSTICS
    # ========================================================

    expected_years = set(
        range(start, end + 1)
    )

    report_lines = []

    for indicator, style in styles.items():

        available_years = set(
            filtered.loc[
                filtered[indicator].notna(),
                "year"
            ]
        )

        missing_years = sorted(
            expected_years - available_years
        )

        if missing_years:

            missing_periods = format_missing_periods(
                missing_years
            )

            availability_text = (
                f"Missing periods: {missing_periods}"
            )

        else:

            availability_text = "No missing years"

        report_lines.append(
            f"<b>{style['name']}</b>: "
            f"{availability_text}"
        )

    # ========================================================
    # STEP 10: CHECK GOVERNMENT COVERAGE
    # ========================================================

    transition_notes = []

    # Both interest expenditure and total expenditure
    # use the budget government coverage classification.

    if (
        "country" in data.columns
        and "GG_budg" in data.columns
    ):

        country_history = data.loc[
            data["country"].eq(country)
        ].copy()

        coverage_report = check_government_coverage(
            data=country_history,
            by_country=True
        )

        coverage_index = (
            country,
            "Budget"
        )

        if coverage_index in coverage_report.index:

            coverage = coverage_report.loc[
                coverage_index
            ]

            if (
                coverage["Coverage Pattern"]
                == "Central to General"
                and pd.notna(
                    coverage["Transition Year"]
                )
            ):

                transition_year = int(
                    coverage["Transition Year"]
                )

                if start <= transition_year <= end:

                    transition_notes.append(
                        "Transition to general government "
                        f"coverage in {transition_year}."
                    )

    # ========================================================
    # STEP 11: FORMAT THE FIGURE
    # ========================================================

    fig.update_layout(
        title=dict(
            text=(
                f"<b>{country}: Historical "
                "Interest Expenditure</b>"
            ),
            x=0.5,
            xanchor="center",
            font=dict(size=18)
        ),
        template="plotly_white",
        height=850,
        width=1500,
        hovermode="x unified",
        legend=dict(
            orientation="h",
            yanchor="top",
            y=-0.13,
            xanchor="center",
            x=0.5,
            font=dict(size=12)
        ),
        margin=dict(
            l=110,
            r=60,
            t=160,
            b=320
        )
    )

    # ========================================================
    # STEP 12: ADD DATA AVAILABILITY REPORT
    # ========================================================

    report = (
        "<b>Data availability and continuity</b><br>"
        + "<br>".join(report_lines)
    )

    fig.add_annotation(
        text=report,
        xref="paper",
        yref="paper",
        x=0,
        y=-0.30,
        xanchor="left",
        yanchor="top",
        showarrow=False,
        align="left",
        font=dict(
            size=11,
            color="black"
        )
    )

    # ========================================================
    # STEP 13: ADD GOVERNMENT COVERAGE NOTES
    # ========================================================

    if transition_notes:

        transition_text = (
            "<b>Government coverage notes</b><br>"
            + "<br>".join(transition_notes)
        )

        fig.add_annotation(
            text=transition_text,
            xref="paper",
            yref="paper",
            x=0,
            y=-0.55,
            xanchor="left",
            yanchor="top",
            showarrow=False,
            align="left",
            font=dict(
                size=10,
                color="grey"
            )
        )

    return fig
def plot_period_statistics(
    statistics,
    indicator=None,
    statistic="Mean",
    orientation="vertical",
    title=None
):
    """
    Visualise historical period statistics using a bar chart.

    Parameters
    ----------
    statistics : pd.DataFrame
        Output from calculate_period_statistics().

        Expected index levels:
            Indicator
            Country
            Period

    indicator : str or None, default None
        Descriptive indicator name to visualise.

        If the input contains only one indicator, it is
        selected automatically.

    statistic : str, default "Mean"
        Statistic to visualise.

        Supported values:
            Mean
            Median
            Minimum
            Maximum
            Std. Deviation

    orientation : str, default "vertical"
        Bar chart orientation.

        "vertical"   : Historical periods on the horizontal axis.
        "horizontal" : Historical periods on the vertical axis.

    title : str or None, default None
        Optional custom chart title.

    Returns
    -------
    plotly.graph_objects.Figure
        Interactive Plotly bar chart.

    Notes
    -----
    Countries are displayed using grouped bars.

    Data coverage and observation counts are provided
    in the hover information.

    Historical periods follow the ordering of the input
    DataFrame.

    The original statistics DataFrame is not modified.
    """

    # ========================================================
    # STEP 1: VALIDATE INPUTS
    # ========================================================

    supported_statistics = [
        "Mean",
        "Median",
        "Minimum",
        "Maximum",
        "Std. Deviation"
    ]

    if statistic not in supported_statistics:
        raise ValueError(
            f"Unsupported statistic: {statistic}"
        )

    if orientation not in ("vertical", "horizontal"):
        raise ValueError(
            "orientation must be 'vertical' or 'horizontal'."
        )

    required_levels = {
        "Indicator",
        "Country",
        "Period"
    }

    if (
        not isinstance(statistics.index, pd.MultiIndex)
        or not required_levels.issubset(statistics.index.names)
    ):
        raise ValueError(
            "Expected a MultiIndex with Indicator, "
            "Country and Period levels."
        )

    required_columns = {
        statistic,
        "Available Years",
        "Expected Years",
        "Data Coverage",
        "Period Complete"
    }

    if not required_columns.issubset(statistics.columns):
        raise ValueError(
            "Required period statistics columns are missing."
        )

    # ========================================================
    # STEP 2: SELECT THE ECONOMIC INDICATOR
    # ========================================================

    available_indicators = (
        statistics.index
        .get_level_values("Indicator")
        .unique()
        .tolist()
    )

    if indicator is None:

        if len(available_indicators) != 1:
            raise ValueError(
                "Select an indicator when multiple "
                "indicators are present."
            )

        indicator = available_indicators[0]

    if indicator not in available_indicators:
        raise ValueError(
            f"Indicator '{indicator}' not found."
        )

    # Convert the hierarchical index to columns.

    plot_data = statistics.reset_index()

    plot_data = plot_data[
        plot_data["Indicator"] == indicator
    ].copy()

    # ========================================================
    # STEP 3: PREPARE HISTORICAL PERIODS
    # ========================================================

    period_order = (
        plot_data["Period"]
        .drop_duplicates()
        .tolist()
    )

    countries = (
        plot_data["Country"]
        .drop_duplicates()
        .tolist()
    )

    # ========================================================
    # STEP 4: CREATE FIGURE
    # ========================================================

    fig = go.Figure()

    for country in countries:

        country_data = plot_data[
            plot_data["Country"] == country
        ].copy()

        # Preserve historical period ordering.

        country_data = (
            country_data
            .set_index("Period")
            .reindex(period_order)
            .reset_index()
        )

        # Create hover information.

        hover_text = []

        for _, row in country_data.iterrows():

            coverage = row["Data Coverage"]

            coverage_text = (
                f"{coverage:.1%}"
                if pd.notna(coverage)
                else "N/A"
            )

            period_status = (
                "Complete"
                if row["Period Complete"] == True
                else "Partial"
            )

            value = row[statistic]

            value_text = (
                f"{value:.2f}"
                if pd.notna(value)
                else "N/A"
            )

            hover_text.append(
                f"<b>{country}</b><br>"
                f"Period: {row['Period']}<br>"
                f"{statistic}: {value_text}<br>"
                f"Available Years: {row['Available Years']}<br>"
                f"Expected Years: {row['Expected Years']}<br>"
                f"Data Coverage: {coverage_text}<br>"
                f"Calendar Period: {period_status}"
            )

        # # ====================================================
# STEP 5: ADD BARS
# ====================================================
        if orientation == "vertical":

            fig.add_trace(
                go.Bar(
                x=country_data["Period"],
                y=country_data[statistic],
                name=country,
                hovertext=hover_text,
                hovertemplate="%{hovertext}<extra></extra>"
            )
            )

        else:

            fig.add_trace(
                go.Bar(
                y=country_data["Period"],
                x=country_data[statistic],
                name=country,
                orientation="h",
                hovertext=hover_text,
                hovertemplate="%{hovertext}<extra></extra>"
        )
    )
    # ========================================================
    # STEP 6: FORMAT FIGURE
    # ========================================================

    if title is None:

        title = (
            f"<b>{statistic} {indicator} "
            f"by Historical Period </b>"
        )

    fig.update_layout(
        title=title,
        barmode="group",
        template="plotly_white",
        hovermode="closest",
        legend_title_text="Country",
        height=550,
        margin=dict(
            l=80,
            r=40,
            t=80,
            b=80
        )
    )

    if orientation == "vertical":

        fig.update_xaxes(
            title_text="Historical Period",
            categoryorder="array",
            categoryarray=period_order
        )

        fig.update_yaxes(
            title_text=statistic,
            zeroline=True
        )

    else:

        fig.update_yaxes(
            title_text="Historical Period",
            categoryorder="array",
            categoryarray=list(reversed(period_order))
        )

        fig.update_xaxes(
            title_text=statistic,
            zeroline=True
        )

    return fig
def plot_interest_growth_differential(
    data,
    country,
    start,
    end,
    show_scenarios=True,
    show_negative_region=True,
    show_year_labels=False
):
    """
    Plot real long term interest rates against real GDP growth.

    The figure compares annual real GDP growth (g) with the
    real long term interest rate (r).

    The diagonal reference line represents r = g.

    Observations below the diagonal satisfy r < g.
    Observations above the diagonal satisfy r > g.

    Parameters
    ----------
    data : pd.DataFrame
        Economic dataset containing country, year, rltir and rgc.

    country : str
        Country to analyse.

    start : int
        First year of the historical period.

    end : int
        Last year of the historical period.

    show_scenarios : bool, default True
        Colour observations according to the signs of r and g.

    show_negative_region : bool, default True
        Highlight the region where r < g.

    show_year_labels : bool, default False
        Display year labels beside observations.

    Returns
    -------
    plotly.graph_objects.Figure
        Interactive scatter plot.

    Notes
    -----
    The interest and growth differential is calculated as:

        r_minus_g = rltir - rgc

    Both indicators are expressed in percentage points.

    Missing paired observations are excluded.

    The real long term interest rate is not necessarily the
    effective interest rate on outstanding government debt.

    The function does not modify the original dataset.
    """

    # ========================================================
    # STEP 1: VALIDATE INPUTS
    # ========================================================

    required_columns = {
        "country",
        "year",
        "rltir",
        "rgc"
    }

    missing_columns = required_columns - set(data.columns)

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    if start > end:
        raise ValueError(
            "Start year cannot exceed end year."
        )

    # ========================================================
    # STEP 2: FILTER THE DATA
    # ========================================================

    country_data = data[
        (data["country"] == country)
        & data["year"].between(start, end)
    ][["year", "rltir", "rgc"]].copy()

    if country_data.duplicated(subset=["year"]).any():
        raise ValueError(
            "Duplicate country and year observations detected."
        )

    country_data = country_data.dropna(
        subset=["rltir", "rgc"]
    )

    if country_data.empty:
        raise ValueError(
            f"No paired observations available for {country} "
            f"between {start} and {end}."
        )

    # ========================================================
    # STEP 3: CALCULATE THE DIFFERENTIAL
    # ========================================================

    country_data["r_minus_g"] = (
        country_data["rltir"] - country_data["rgc"]
    )

    # Classify economic scenarios.

    conditions = [
        (country_data["rltir"] > 0) & (country_data["rgc"] > 0),
        (country_data["rltir"] > 0) & (country_data["rgc"] < 0),
        (country_data["rltir"] < 0) & (country_data["rgc"] > 0),
        (country_data["rltir"] < 0) & (country_data["rgc"] < 0)
    ]

    choices = [
        "Positive r, Positive g",
        "Positive r, Negative g",
        "Negative r, Positive g",
        "Negative r, Negative g"
    ]

    country_data["economic_scenario"] = np.select(
        conditions,
        choices,
        default="Zero boundary"
    )

    # ========================================================
    # STEP 4: CALCULATE COMMON AXIS LIMITS
    # ========================================================

    minimum = min(
        country_data["rgc"].min(),
        country_data["rltir"].min(),
        0
    )

    maximum = max(
        country_data["rgc"].max(),
        country_data["rltir"].max(),
        0
    )

    padding = max(
        (maximum - minimum) * 0.10,
        1
    )

    axis_min = minimum - padding
    axis_max = maximum + padding

    # ========================================================
    # STEP 5: CREATE THE SCATTER PLOT
    # ========================================================

    if show_scenarios:

        color_column = "economic_scenario"

    else:

        color_column = None

    fig = px.scatter(
        country_data,
        x="rgc",
        y="rltir",
        color=color_column,
        text="year" if show_year_labels else None,
        hover_data={
            "year": True,
            "rgc": ":.2f",
            "rltir": ":.2f",
            "r_minus_g": ":.2f",
            "economic_scenario": False
        },
        labels={
            "rgc": "Real GDP Growth (%)",
            "rltir": "Real Long Term Interest Rate (%)",
            "economic_scenario": "Economic Scenario",
            "r_minus_g": "r − g (percentage points)"
        },
        title=(
            f"{country}: Real Interest Rates "
            f"and Economic Growth, {start} to {end}"
        ),
        color_discrete_map={
            "Positive r, Positive g": "blue",
            "Positive r, Negative g": "red",
            "Negative r, Positive g": "green",
            "Negative r, Negative g": "orange",
            "Zero boundary": "grey"
        }
    )

    # ========================================================
    # STEP 6: ADD REFERENCE LINES
    # ========================================================

    # Diagonal reference line: r = g.

    fig.add_shape(
        type="line",
        x0=axis_min,
        y0=axis_min,
        x1=axis_max,
        y1=axis_max,
        line=dict(
            color="black",
            dash="dash",
            width=2
        )
    )

    # Zero reference lines.

    fig.add_hline(
        y=0,
        line_color="grey",
        line_width=1
    )

    fig.add_vline(
        x=0,
        line_color="grey",
        line_width=1
    )

    # ========================================================
    # STEP 7: HIGHLIGHT THE NEGATIVE DIFFERENTIAL REGION
    # ========================================================

    if show_negative_region:

        fig.add_shape(
            type="path",
            path=(
                f"M {axis_min},{axis_min} "
                f"L {axis_max},{axis_min} "
                f"L {axis_max},{axis_max} Z"
            ),
            fillcolor="lightgreen",
            opacity=0.20,
            line_width=0,
            layer="below"
        )

        fig.add_annotation(
            x=axis_max * 0.65,
            y=axis_min * 0.65,
            text="r − g < 0",
            showarrow=False,
            font=dict(
                size=16,
                color="darkgreen"
            )
        )

    # ========================================================
    # STEP 8: FORMAT THE FIGURE
    # ========================================================

    fig.update_xaxes(
        range=[axis_min, axis_max],
        ticksuffix="%"
    )

    fig.update_yaxes(
        range=[axis_min, axis_max],
        ticksuffix="%",
        scaleanchor="x",
        scaleratio=1
    )

    fig.update_traces(
        marker=dict(
            size=10,
            opacity=0.8
        )
    )

    if show_year_labels:

        fig.update_traces(
            textposition="top center"
        )

    fig.update_layout(
        template="plotly_white",
        height=750,
        width=1100,
        legend_title_text="Economic Scenario"
    )

    return fig