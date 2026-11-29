import pandas as pd

from src.government_coverage import COVERAGE_MAPPING
from src.data_availability import INDICATOR_NAMES



def style_diagnostic_table(data):
    """
    Apply consistent formatting to diagnostic tables.

    Numerical values are displayed with two decimal places,
    while integer values retain their original formatting.

    Parameters
    ----------
    data : pd.DataFrame
        Diagnostic results to format.

    Returns
    -------
    pd.io.formats.style.Styler
        Styled table for display in JupyterLab.

    Notes
    -----
    Formatting affects only the displayed values.
    The original DataFrame is not modified.
    """

    # Identify numerical columns
    numeric_columns = data.select_dtypes(
        include="number"
    ).columns

    # Format floating point columns to two decimal places
    float_columns = data.select_dtypes(
        include="float"
    ).columns

    formats = {
        column: "{:.2f}"
        for column in float_columns
    }

    styled = (
        data.style
        .set_table_styles([
            {
                "selector": "th, td",
                "props": [
                    ("border", "1px solid #cccccc"),
                    ("padding", "8px 12px"),
                    ("text-align", "center")
                ]
            },
            {
                "selector": "thead th",
                "props": [
                    ("font-weight", "bold")
                ]
            }
        ])
        .format(formats, na_rep="N/A")
        .hide(names=True)
    )

    return styled



def style_ranking_table(
    ranking,
    data=None,
    show_vertical_lines=True,
    show_bars=False
):
    """
    Style annual and period economic ranking tables.

    Supports optional vertical borders, horizontal data bars,
    and government coverage warnings.

    The table title is displayed in bold.
    Summary statistics and coverage notes use normal text.

    Parameters
    ----------
    ranking : pd.DataFrame
        Ranking produced by rank_countries_by_year() or
        rank_countries_by_period().

    data : pd.DataFrame, optional
        Original economic dataset used to check
        government coverage differences.

    show_vertical_lines : bool, default True
        Whether to display vertical borders.

    show_bars : bool, default False
        Whether to display horizontal data bars.

    Returns
    -------
    pd.io.formats.style.Styler
        Styled ranking table.

    Notes
    -----
    Government coverage warnings are displayed when:

    1. The selected indicator is fiscal.
    2. Government coverage filtering is disabled.
    3. Central and general government observations
       are both included in the eligible population.

    The original DataFrame is not modified.
    """

    # ========================================================
    # STEP 1: RETRIEVE RANKING METADATA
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
        "country_count",
        0
    )

    indicator = ranking.attrs.get(
        "indicator"
    )

    government_coverage = ranking.attrs.get(
        "government_coverage"
    )

    # ========================================================
    # STEP 2: CONSTRUCT THE CAPTION
    # ========================================================

    average_text = (
        f"{average:.2f}"
        if pd.notna(average)
        else "Not available"
    )

    caption = (
        f"<strong>{title}</strong>"
        "<br>"
        f"Eligible country average: {average_text}"
        " | "
        f"Countries included: {country_count}"
    )

    # ========================================================
    # STEP 3: CHECK GOVERNMENT COVERAGE
    # ========================================================

    coverage_warning = None

    if (
        data is not None
        and indicator in COVERAGE_MAPPING
        and government_coverage is None
    ):

        coverage_column = COVERAGE_MAPPING[indicator]

        # Determine the historical period used for ranking.

        if "year" in ranking.attrs:

            start = ranking.attrs["year"]
            end = start

        else:

            start = ranking.attrs.get("start")
            end = ranking.attrs.get("end")

        if (
            start is not None
            and end is not None
            and coverage_column in data.columns
            and indicator in data.columns
        ):

            # Select the complete population used for ranking.
            # This includes countries contributing to the
            # reference average, not just the displayed top N.

            coverage_data = data.loc[
                data["year"].between(start, end),
                [
                    "country",
                    "year",
                    indicator,
                    coverage_column
                ]
            ].copy()

            # Keep only available economic observations.

            coverage_data = coverage_data.dropna(
                subset=[indicator]
            )

            # Apply the minimum coverage requirement
            # for period rankings.

            if "min_coverage" in ranking.attrs:

                total_years = end - start + 1

                min_coverage = ranking.attrs[
                    "min_coverage"
                ]

                country_counts = (
                    coverage_data
                    .groupby("country")[indicator]
                    .count()
                )

                eligible_countries = country_counts[
                    country_counts / total_years
                    >= min_coverage
                ].index

                coverage_data = coverage_data.loc[
                    coverage_data["country"].isin(
                        eligible_countries
                    )
                ]

            # Identify the government coverage levels
            # represented in the eligible observations.

            coverage_levels = set(
                coverage_data[coverage_column]
                .dropna()
                .unique()
            )

            if coverage_levels == {0, 1}:

                coverage_warning = (
                    "Central and general government "
                    "observations are both included "
                    "in this analysis. "
                    "Institutional coverage may differ."
                )

                # Identify countries with multiple
                # government coverage classifications.

                country_coverage = (
                    coverage_data
                    .groupby("country")[coverage_column]
                    .nunique()
                )

                transitioning_countries = (
                    country_coverage[
                        country_coverage > 1
                    ].index.tolist()
                )

                if transitioning_countries:

                    country_names = ", ".join(
                        transitioning_countries
                    )

                    coverage_warning += (
                        " Coverage changes occur within "
                        "the selected period for: "
                        f"{country_names}."
                    )

    # ========================================================
    # STEP 4: ADD GOVERNMENT COVERAGE WARNING
    # ========================================================

    if coverage_warning:

        caption += (
            "<br>"
            '<span class="coverage-warning">'
            "<strong>Coverage warning:</strong> "
            f"{coverage_warning}"
            "</span>"
        )

    # ========================================================
    # STEP 5: IDENTIFY NUMERICAL INDICATOR COLUMN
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

    # ========================================================
    # STEP 6: DEFINE NUMBER FORMATTING
    # ========================================================

    formats = {
        "Difference from average (%)": "{:+.2f}%"
    }

    for column in indicator_columns:

        formats[column] = "{:.2f}"

    if "Available Years" in ranking.columns:

        formats["Available Years"] = "{:.0f}"

    if "Data Coverage" in ranking.columns:

        formats["Data Coverage"] = "{:.0%}"

    # ========================================================
    # STEP 7: DEFINE TABLE BORDERS
    # ========================================================

    vertical_border = (
        "1px solid #d6dce3"
        if show_vertical_lines
        else "none"
    )

    # ========================================================
    # STEP 8: APPLY TABLE STYLING
    # ========================================================

    styled = (
        ranking.style
        .set_caption(caption)
        .format(formats)
        .set_table_styles([
            {
                "selector": "caption",
                "props": [
                    ("caption-side", "top"),
                    ("font-size", "14px"),
                    ("font-weight", "normal"),
                    ("text-align", "left"),
                    ("padding", "12px"),
                    ("line-height", "1.8"),
                    ("color", "black")
                ]
            },
            {
                "selector": "caption strong",
                "props": [
                    ("font-weight", "bold")
                ]
            },
            {
                "selector": "caption .coverage-warning",
                "props": [
                    ("display", "block"),
                    ("font-size", "12px"),
                    ("font-weight", "normal"),
                    ("color", "#666666"),
                    ("padding-top", "10px")
                ]
            },
            {
                "selector": "th",
                "props": [
                    ("background-color", "#f1f3f5"),
                    ("padding", "10px"),
                    ("text-align", "center")
                ]
            },
            {
                "selector": "td",
                "props": [
                    ("padding", "10px"),
                    ("border-bottom", "1px solid #e9ecef")
                ]
            },
            {
                "selector": "th, td",
                "props": [
                    ("border-right", vertical_border)
                ]
            }
        ])
    )

    # ========================================================
    # STEP 9: OPTIONAL HORIZONTAL DATA BARS
    # ========================================================

    if show_bars and indicator_columns:

        styled = styled.bar(
            subset=[indicator_columns[0]],
            color=["#d98f8f", "#8fb3d9"],
            align="zero"
        )

    # ========================================================
    # STEP 10: HIGHLIGHT INCOMPLETE DATA COVERAGE
    # ========================================================

    if "Data Coverage" in ranking.columns:

        styled = styled.map(
            lambda value: (
                "background-color: #fff3cd"
                if pd.notna(value) and value < 0.9
                else ""
            ),
            subset=["Data Coverage"]
        )

    return styled
def plot_country_ranking(
    ranking,
    orientation="horizontal",
    show_average=True
):
    """
    Plot annual or period country rankings as horizontal or vertical bars.

    The reference line represents the unweighted average across
    all eligible countries.
    """

    # Validate orientation
    if orientation not in ("horizontal", "vertical"):
        raise ValueError(
            "orientation must be 'horizontal' or 'vertical'."
        )

    if ranking.empty:
        raise ValueError("Cannot plot an empty ranking.")

    # Retrieve metadata
    title = ranking.attrs.get("title", "Country Rankings")
    average = ranking.attrs.get("average", float("nan"))

    # Identify the economic indicator column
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

    # Extract country names and values
    countries = ranking["Country"].tolist()
    values = ranking[indicator_name].tolist()

    # Create figure
    fig = go.Figure()

    if orientation == "horizontal":

        fig.add_trace(
            go.Bar(
                x=values,
                y=countries,
                orientation="h",
                name=indicator_name,
                text=[f"{value:.2f}" for value in values],
                textposition="auto",
                hovertemplate=(
                    "%{y}<br>"
                    f"{indicator_name}: "
                    "%{x:.2f}<extra></extra>"
                )
            )
        )

        # Display the highest ranked country at the top
        fig.update_yaxes(
            autorange="reversed",
            title=None
        )

        fig.update_xaxes(
            title=indicator_name,
            zeroline=True
        )

        # Add reference average
        if show_average and pd.notna(average):

            fig.add_vline(
                x=average,
                line_dash="dash",
                line_color="grey",
                annotation_text=f"Average: {average:.2f}",
                annotation_position="top right"
            )

    else:

        fig.add_trace(
            go.Bar(
                x=countries,
                y=values,
                orientation="v",
                name=indicator_name,
                text=[f"{value:.2f}" for value in values],
                textposition="auto",
                hovertemplate=(
                    "%{x}<br>"
                    f"{indicator_name}: "
                    "%{y:.2f}<extra></extra>"
                )
            )
        )

        fig.update_xaxes(
            title=None
        )

        fig.update_yaxes(
            title=indicator_name,
            zeroline=True
        )

        # Add reference average
        if show_average and pd.notna(average):

            fig.add_hline(
                y=average,
                line_dash="dash",
                line_color="grey",
                annotation_text=f"Average: {average:.2f}",
                annotation_position="top right"
            )

    # Apply common layout
    fig.update_layout(
        title=title,
        template="plotly_white",
        width=950,
        height=max(500, len(countries) * 45)
            if orientation == "horizontal"
            else 600,
        showlegend=False,
        margin=dict(
            l=100,
            r=50,
            t=100,
            b=80
        )
    )

    return fig
def style_descriptive_statistics(
    statistics,
    layout="auto",
    show_vertical_lines=True,
    coverage_warning=0.9
):
    """
    Style descriptive statistics for one or multiple countries.

    Parameters
    ----------
    statistics : pd.DataFrame
        Output of calculate_descriptive_statistics().

    layout : str, default "auto"
        "auto" selects the layout based on the number of countries.
        "comparison" displays indicators and countries as row labels.
        "single" displays indicators as columns.

    show_vertical_lines : bool, default True
        Whether to display vertical borders between columns.

    coverage_warning : float, default 0.9
        Highlight data coverage below this threshold.

    Returns
    -------
    pd.io.formats.style.Styler
        Styled descriptive statistics table.

    Notes
    -----
    Missing values are displayed as N/A.

    Data coverage percentages below the selected threshold
    are highlighted in yellow.

    The original DataFrame is not modified.
    """

    # ========================================================
    # STEP 1: VALIDATE INPUTS
    # ========================================================

    if layout not in ("auto", "comparison", "single"):
        raise ValueError(
            "layout must be 'auto', 'comparison' or 'single'."
        )

    if (
        isinstance(coverage_warning, bool)
        or not isinstance(coverage_warning, (int, float))
        or not 0 <= coverage_warning <= 1
    ):
        raise ValueError(
            "coverage_warning must be between 0 and 1."
        )

    if not isinstance(statistics.index, pd.MultiIndex):
        raise ValueError(
            "Statistics must have a MultiIndex."
        )

    if statistics.index.names != ["Indicator", "Country"]:
        raise ValueError(
            "Expected index levels: Indicator, Country."
        )

    # ========================================================
    # STEP 2: IDENTIFY COUNTRIES AND SELECT LAYOUT
    # ========================================================

    countries = (
        statistics.index
        .get_level_values("Country")
        .unique()
    )

    if layout == "auto":

        layout = (
            "single"
            if len(countries) == 1
            else "comparison"
        )

    if layout == "single" and len(countries) != 1:
        raise ValueError(
            "The single country layout requires exactly one country."
        )

    # ========================================================
    # STEP 3: RETRIEVE TABLE TITLE
    # ========================================================

    title = statistics.attrs.get(
        "title",
        "Descriptive Economic Statistics"
    )

    # ========================================================
    # STEP 4: PREPARE THE DISPLAY DATA
    # ========================================================

    if layout == "single":

        country = countries[0]

        display_data = (
            statistics
            .droplevel("Country")
            .T
            .copy()
        )

        title = f"{title} | {country}"

        formats = {
            indicator: "{:.2f}"
            for indicator in display_data.columns
        }

    else:

        display_data = statistics.copy()

        formats = {
            "Mean": "{:.2f}",
            "Median": "{:.2f}",
            "Minimum": "{:.2f}",
            "Maximum": "{:.2f}",
            "Std. Deviation": "{:.2f}",
            "Data Coverage": "{:.0%}"
        }

    # ========================================================
    # STEP 5: PREPARE THE CAPTION
    # ========================================================

    threshold_percentage = coverage_warning * 100

    caption = (
        f"<strong>{title}</strong>"
        "<br>"
        '<span class="coverage-note">'
        "<strong>Data coverage:</strong> "
        "Yellow highlighting indicates coverage below "
        f"{threshold_percentage:g}% of the selected period."
        "</span>"
    )

    # ========================================================
    # STEP 6: DEFINE TABLE BORDERS
    # ========================================================

    vertical_border = (
        "1px solid #d6dce3"
        if show_vertical_lines
        else "none"
    )

    # ========================================================
    # STEP 7: APPLY TABLE STYLING
    # ========================================================

    styled = (
        display_data.style
        .set_caption(caption)
        .format(
            formats,
            na_rep="N/A"
        )
        .set_table_styles([
            {
                "selector": "caption",
                "props": [
                    ("caption-side", "top"),
                    ("font-size", "14px"),
                    ("font-weight", "normal"),
                    ("text-align", "left"),
                    ("padding", "12px"),
                    ("line-height", "1.8"),
                    ("color", "black")
                ]
            },
            {
                "selector": "caption strong",
                "props": [
                    ("font-weight", "bold")
                ]
            },
            {
                "selector": "caption .coverage-note",
                "props": [
                    ("display", "block"),
                    ("font-size", "12px"),
                    ("font-weight", "normal"),
                    ("color", "#666666"),
                    ("padding-top", "8px")
                ]
            },
            {
                "selector": "th",
                "props": [
                    ("background-color", "#f1f3f5"),
                    ("padding", "10px"),
                    ("text-align", "center")
                ]
            },
            {
                "selector": "td",
                "props": [
                    ("padding", "10px"),
                    ("border-bottom", "1px solid #e9ecef")
                ]
            },
            {
                "selector": "th, td",
                "props": [
                    ("border-right", vertical_border)
                ]
            }
        ])
    )

    # ========================================================
    # STEP 8: FORMAT SINGLE COUNTRY LAYOUT
    # ========================================================

    if layout == "single":

        styled = styled.format(
            "{:.0%}",
            subset=pd.IndexSlice[["Data Coverage"], :],
            na_rep="N/A"
        )

       

    # ========================================================
    # STEP 9: HIGHLIGHT INCOMPLETE DATA COVERAGE
    # ========================================================

    def highlight_coverage(value):

        if (
            pd.notna(value)
            and value < coverage_warning
        ):
            return "background-color: #fff3cd"

        return ""

    if layout == "comparison":

        styled = styled.map(
            highlight_coverage,
            subset=["Data Coverage"]
        )

    else:

        styled = styled.map(
            highlight_coverage,
            subset=pd.IndexSlice[["Data Coverage"], :]
        )

    return styled

def style_historical_extremes(
    extremes,
    data=None,
    show_vertical_lines=True,
    show_bars=False
):
    """
    Style historical extreme observations.

    Supports highest and lowest observations generated
    by find_historical_extremes().

    Parameters
    ----------
    extremes : pd.DataFrame
        Output of find_historical_extremes().

    data : pd.DataFrame, optional
        Original economic dataset, used to identify
        government coverage differences.

    show_vertical_lines : bool, default True
        Whether to display vertical borders.

    show_bars : bool, default False
        Whether to display horizontal data bars.

    Returns
    -------
    pd.io.formats.style.Styler
        Styled historical extremes table.

    Notes
    -----
    Historical extremes represent individual country
    and year observations, not country averages.

    Tied observations retain their original ranking.

    The original DataFrame is not modified.
    """

    # ========================================================
    # STEP 1: RETRIEVE METADATA
    # ========================================================

    title = extremes.attrs.get(
        "title",
        "Historical Economic Extremes"
    )

    indicator = extremes.attrs.get("indicator")
    start = extremes.attrs.get("start")
    end = extremes.attrs.get("end")

    countries = extremes.attrs.get("countries")

    government_coverage = extremes.attrs.get(
        "government_coverage"
    )

    # ========================================================
    # STEP 2: IDENTIFY THE INDICATOR COLUMN
    # ========================================================

    excluded_columns = {
        "Country",
        "Year"
    }

    indicator_columns = [
        column
        for column in extremes.columns
        if column not in excluded_columns
    ]

    if len(indicator_columns) != 1:
        raise ValueError(
            "Historical extremes must contain exactly "
            "one economic indicator column."
        )

    indicator_column = indicator_columns[0]

    # ========================================================
    # STEP 3: PREPARE THE CAPTION
    # ========================================================

    # Identify whether the result contains the highest
    # or lowest historical observations.

    if "Lowest" in title:

        direction = "Lowest"
        direction_color = "#dc2626"

    else:

        direction = "Highest"
        direction_color = "#2563eb"

    # Retrieve the descriptive indicator name.

    indicator_name = INDICATOR_NAMES.get(
        indicator,
        indicator_column
    )

    # Identify the selected countries.

    if countries is None:

        country_description = "All Countries"

    elif isinstance(countries, str):

        country_description = countries

    else:

        country_description = ", ".join(countries)

    # Count the observations displayed.
    # This includes tied observations.

    observation_count = len(extremes)

    # Construct the caption.

    caption = (
        f"<strong>{observation_count} "
        f'<span class="extreme-direction" '
        f'style="color: {direction_color};">'
        f"{direction}</span> "
        f"Historical Observations for {indicator_name}"
        "</strong>"
        "<br>"
        f"{country_description} | {start} to {end}"
    )

    # ========================================================
    # STEP 4: CHECK GOVERNMENT COVERAGE
    # ========================================================

    coverage_warning = None

    if (
        data is not None
        and indicator in COVERAGE_MAPPING
        and government_coverage is None
        and start is not None
        and end is not None
    ):

        coverage_column = COVERAGE_MAPPING[indicator]

        required_columns = {
            "country",
            "year",
            indicator,
            coverage_column
        }

        if required_columns.issubset(data.columns):

            coverage_data = data.loc[
                data["year"].between(start, end)
            ].copy()

            # Restrict the analysis to selected countries.

            if countries is not None:

                selected_countries = (
                    [countries]
                    if isinstance(countries, str)
                    else list(countries)
                )

                coverage_data = coverage_data.loc[
                    coverage_data["country"].isin(
                        selected_countries
                    )
                ]

            # Only observations with available indicator
            # values contribute to historical extrema.

            coverage_data = coverage_data.dropna(
                subset=[indicator]
            )

            # Identify the government coverage levels.

            coverage_levels = set(
                coverage_data[coverage_column]
                .dropna()
                .unique()
            )

            if coverage_levels == {0, 1}:

                coverage_warning = (
                    "Central and general government "
                    "observations are both included "
                    "in the eligible historical data. "
                    "Institutional coverage may differ."
                )

    # ========================================================
    # STEP 5: ADD GOVERNMENT COVERAGE WARNING
    # ========================================================

    if coverage_warning:

        caption += (
            "<br>"
            '<span class="coverage-warning">'
            "<strong>Coverage warning:</strong> "
            f"{coverage_warning}"
            "</span>"
        )

    # ========================================================
    # STEP 6: DEFINE NUMBER FORMATTING
    # ========================================================

    formats = {
        "Year": "{:.0f}",
        indicator_column: "{:.2f}"
    }

    # ========================================================
    # STEP 7: DEFINE TABLE BORDERS
    # ========================================================

    vertical_border = (
        "1px solid #d6dce3"
        if show_vertical_lines
        else "none"
    )

# ========================================================
# PREPARE DATA FOR STYLING
# ========================================================

# Convert the Rank index into a regular column.
# This preserves tied ranks while ensuring the
# DataFrame has a unique index for Pandas Styler.

    display_data = extremes.reset_index()


    # ========================================================
    # STEP 8: APPLY TABLE STYLING
    # ========================================================

    styled = (
        display_data.style
        .set_caption(caption)
        .format(
            formats,
            na_rep="N/A"
        )
        .set_table_styles([
            {
                "selector": "caption",
                "props": [
                    ("caption-side", "top"),
                    ("font-size", "14px"),
                    ("font-weight", "normal"),
                    ("text-align", "left"),
                    ("padding", "12px"),
                    ("line-height", "1.8"),
                    ("color", "black")
                ]
            },
            {
                "selector": "caption strong",
                "props": [
                    ("font-weight", "bold")
                ]
            },
            {
                "selector": "caption .extreme-direction",
                "props": [
                    ("font-weight", "bold")
                ]
            },
            {
                "selector": "caption .coverage-warning",
                "props": [
                    ("display", "block"),
                    ("font-size", "12px"),
                    ("font-weight", "normal"),
                    ("color", "#666666"),
                    ("padding-top", "10px")
                ]
            },
            {
                "selector": "th",
                "props": [
                    ("background-color", "#f1f3f5"),
                    ("padding", "10px"),
                    ("text-align", "center")
                ]
            },
            {
                "selector": "td",
                "props": [
                    ("padding", "10px"),
                    ("border-bottom", "1px solid #e9ecef")
                ]
            },
            {
                "selector": "th, td",
                "props": [
                    ("border-right", vertical_border)
                ]
            }
        ])
    )
    styled = styled.hide(axis="index")
    # ========================================================
    # STEP 9: OPTIONAL HORIZONTAL DATA BARS
    # ========================================================

    if show_bars and not extremes.empty:

        styled = styled.bar(
            subset=[indicator_column],
            color=["#d98f8f", "#8fb3d9"],
            align="zero"
        )

    return styled