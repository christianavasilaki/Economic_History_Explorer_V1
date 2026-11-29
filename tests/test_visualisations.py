import pandas as pd
import pytest

from plotly.graph_objects import Figure

from src.visualisations import (
    plot_country_comparison,
    plot_country_indicators,
    plot_comparison_dashboard,
    plot_country_ranking,
    get_comparison_report
)

import plotly.graph_objects as go

from src.economic_analysis import calculate_period_statistics
from src.visualisations import plot_period_statistics
import numpy as np

from pandas.io.formats.style import Styler

from src.economic_analysis import (
    rank_countries_by_year,
    rank_countries_by_period,
)
from src.economic_analysis import calculate_descriptive_statistics
from src.data_availability import INDICATOR_NAMES

from src.visualisations import plot_interest_growth_differential


DEBT_NAME = INDICATOR_NAMES["d"]
GROWTH_NAME = INDICATOR_NAMES["rgc"]



@pytest.fixture
def visualisation_data():

    return pd.DataFrame({
        "country": [
            "Greece", "Greece", "Greece", "Greece",
            "France", "France", "France", "France"
        ],

        "year": [
            2000, 2001, 2002, 2003,
            2000, 2001, 2002, 2003
        ],

        "d": [
            100.0, 105.0, 110.0, 115.0,
            60.0, 65.0, 70.0, 75.0
        ],

        "rgc": [
            3.0, 4.0, None, -2.0,
            2.0, 2.5, 1.0, -1.0
        ],

        "pb": [
            -3.0, -2.0, None, 1.0,
            -1.0, 0.0, 1.0, 2.0
        ],

        "GG_debt": [
            0, 1, 1, 1,
            0, 0, 1, 1
        ],

        "GG_budg": [
            1, 1, 1, 1,
            1, 1, 1, 1
        ]
    })
@pytest.fixture
def ranking_sample_data():
    return pd.DataFrame({
        "country": [
            "France", "Greece", "Italy",
            "France", "Greece", "Italy"
        ],
        "year": [2020, 2020, 2020, 2021, 2021, 2021],
        "d": [100.0, 160.0, 120.0, 110.0, 170.0, None],
        "GG_debt": [1, 1, 1, 1, 1, 1]
    })

@pytest.fixture
def descriptive_sample_data():
    """Sample economic data for testing descriptive statistics styling."""

    return pd.DataFrame({
        "country": [
            "France", "France", "France",
            "Greece", "Greece", "Greece",
            "Italy", "Italy", "Italy"
        ],
        "year": [
            2020, 2021, 2022,
            2020, 2021, 2022,
            2020, 2021, 2022
        ],
        "d": [
            100.0, 110.0, 120.0,
            150.0, 160.0, 170.0,
            100.0, 110.0, None
        ],
        "rgc": [
            -5.0, 3.0, 2.0,
            -8.0, 5.0, 4.0,
            -6.0, 4.0, 3.0
        ],
        "GG_debt": [
            1, 1, 1,
            1, 1, 1,
            0, 0, 0
        ]
    })

def test_country_comparison_returns_figure(visualisation_data):

    fig = plot_country_comparison(
        visualisation_data,
        countries=["France", "Greece"],
        indicator="d",
        start=2000,
        end=2003
    )

    assert isinstance(fig, Figure)


def test_country_comparison_strict_coverage(visualisation_data):

    fig = plot_country_comparison(
        visualisation_data,
        countries=["France", "Greece"],
        indicator="d",
        start=2000,
        end=2003,
        comparability="strict"
    )

    country_traces = [
        trace for trace in fig.data
        if trace.name in ["France", "Greece"]
    ]

    assert len(country_traces) == 2

    for trace in country_traces:

        values = dict(zip(trace.x, trace.y))

        assert pd.isna(values[2001])
        assert pd.notna(values[2000])
        assert pd.notna(values[2002])
        assert pd.notna(values[2003])


def test_country_comparison_exploratory_coverage(visualisation_data):

    fig = plot_country_comparison(
        visualisation_data,
        countries=["France", "Greece"],
        indicator="d",
        start=2000,
        end=2003,
        comparability="exploratory"
    )

    france = next(
        trace for trace in fig.data
        if trace.name == "France"
    )

    values = dict(zip(france.x, france.y))

    assert values[2001] == 65.0


def test_country_comparison_dotted_connections(visualisation_data):

    fig = plot_country_comparison(
        visualisation_data,
        countries=["France", "Greece"],
        indicator="d",
        start=2000,
        end=2003,
        comparability="strict"
    )

    dotted_traces = [
        trace for trace in fig.data
        if trace.line.dash == "dot"
    ]

    assert len(dotted_traces) == 2

    for trace in dotted_traces:
        assert list(trace.x) == [2000, 2002]


def test_country_comparison_dotted_colours(visualisation_data):

    fig = plot_country_comparison(
        visualisation_data,
        countries=["France", "Greece"],
        indicator="d",
        start=2000,
        end=2003
    )

    solid_traces = [
        trace for trace in fig.data
        if trace.name in ["France", "Greece"]
    ]

    dotted_traces = [
        trace for trace in fig.data
        if trace.line.dash == "dot"
    ]

    solid_colours = {
        trace.line.color
        for trace in solid_traces
    }

    assert all(
        trace.line.color in solid_colours
        for trace in dotted_traces
    )


def test_country_comparison_year_ticks(visualisation_data):

    fig = plot_country_comparison(
        visualisation_data,
        countries=["France", "Greece"],
        indicator="d",
        start=2000,
        end=2003,
        year_tick_interval=1
    )

    assert fig.layout.xaxis.dtick == 1
    assert fig.layout.xaxis.linecolor == "black"


def test_country_comparison_debt_starts_zero(visualisation_data):

    fig = plot_country_comparison(
        visualisation_data,
        countries=["France", "Greece"],
        indicator="d",
        start=2000,
        end=2003
    )

    assert fig.layout.yaxis.range[0] == 0


def test_country_comparison_signed_zero_line(visualisation_data):

    fig = plot_country_comparison(
        visualisation_data,
        countries=["France", "Greece"],
        indicator="rgc",
        start=2000,
        end=2003
    )

    assert any(
        shape.y0 == 0 and shape.y1 == 0
        for shape in fig.layout.shapes
    )


def test_country_comparison_debt_100_reference(visualisation_data):

    fig = plot_country_comparison(
        visualisation_data,
        countries=["France", "Greece"],
        indicator="d",
        start=2000,
        end=2003
    )

    assert any(
        shape.y0 == 100
        and shape.y1 == 100
        and shape.line.dash == "dash"
        for shape in fig.layout.shapes
    )


def test_country_comparison_reports(visualisation_data):

    fig = plot_country_comparison(
        visualisation_data,
        countries=["France", "Greece"],
        indicator="d",
        start=2000,
        end=2003
    )

    annotation_text = " ".join(
        annotation.text
        for annotation in fig.layout.annotations
    )

    assert "Data availability" in annotation_text
    assert "Comparable years: 3/4" in annotation_text
    assert "Government coverage differences: 1" in annotation_text


def test_country_comparison_invalid_mode(visualisation_data):

    with pytest.raises(ValueError):
        plot_country_comparison(
            visualisation_data,
            countries=["France", "Greece"],
            indicator="d",
            comparability="unknown"
        )


def test_country_comparison_invalid_tick_interval(visualisation_data):

    with pytest.raises(ValueError):
        plot_country_comparison(
            visualisation_data,
            countries=["France", "Greece"],
            indicator="d",
            year_tick_interval=0
        )

def test_dashboard_returns_dictionary(visualisation_data):

    figures = plot_comparison_dashboard(
        visualisation_data,
        countries=["France", "Greece"],
        indicators=["d", "rgc"],
        start=2000,
        end=2003
    )

    assert set(figures) == {"d", "rgc"}

    assert all(
        isinstance(fig, Figure)
        for fig in figures.values()
    )


def test_dashboard_passes_tick_interval(visualisation_data):

    figures = plot_comparison_dashboard(
        visualisation_data,
        countries=["France", "Greece"],
        indicators=["d", "rgc"],
        start=2000,
        end=2003,
        year_tick_interval=2
    )

    assert all(
        fig.layout.xaxis.dtick == 2
        for fig in figures.values()
    )


def test_visualisations_preserve_original_data(visualisation_data):

    original = visualisation_data.copy(deep=True)

    plot_country_comparison(
        visualisation_data,
        countries=["France", "Greece"],
        indicator="d",
        start=2000,
        end=2003
    )

    plot_country_indicators(
        visualisation_data,
        country="Greece",
        indicators=["d", "rgc"],
        start=2000,
        end=2003
    )

    plot_comparison_dashboard(
        visualisation_data,
        countries=["France", "Greece"],
        indicators=["d", "rgc"],
        start=2000,
        end=2003
    )

    pd.testing.assert_frame_equal(
        visualisation_data,
        original
    )


def test_ranking_chart_horizontal(ranking_sample_data):

    ranking = rank_countries_by_year(
        ranking_sample_data,
        indicator="d",
        year=2020
    )

    fig = plot_country_ranking(
        ranking,
        orientation="horizontal"
    )

    assert fig.data[0].orientation == "h"
    assert len(fig.data[0].x) == len(ranking)


def test_ranking_chart_vertical(ranking_sample_data):

    ranking = rank_countries_by_year(
        ranking_sample_data,
        indicator="d",
        year=2020
    )

    fig = plot_country_ranking(
        ranking,
        orientation="vertical"
    )

    assert fig.data[0].orientation == "v"
    assert len(fig.data[0].y) == len(ranking)


def test_ranking_chart_title(ranking_sample_data):

    ranking = rank_countries_by_year(
        ranking_sample_data,
        indicator="d",
        year=2020
    )

    fig = plot_country_ranking(ranking)

    assert fig.layout.title.text == (
        f"<b>{ranking.attrs['title']}</b>"
    )
def test_ranking_chart_invalid_orientation(ranking_sample_data):

    ranking = rank_countries_by_year(
        ranking_sample_data,
        indicator="d",
        year=2020
    )

    with pytest.raises(ValueError):
        plot_country_ranking(
            ranking,
            orientation="diagonal"
        )


def test_ranking_chart_preserves_data(ranking_sample_data):

    ranking = rank_countries_by_year(
        ranking_sample_data,
        indicator="d",
        year=2020
    )

    original = ranking.copy(deep=True)

    plot_country_ranking(
        ranking,
        orientation="horizontal"
    )

    pd.testing.assert_frame_equal(ranking, original)

def test_comparison_report_boundary_years():

    data = pd.DataFrame({
        "country": ["France"] * 3,
        "year": [2001, 2002, 2003],
        "rgc": [2.0, 3.0, 1.5]
    })

    report = get_comparison_report(
        data=data,
        countries=["France"],
        indicator="rgc",
        start=2000,
        end=2004
    )

    assert "Missing periods: 2000, 2004" in report
    assert "Comparable years: 3/5" in report
    assert "Missing data years: 2" in report

    assert "Government coverage differences" not in report

@pytest.fixture
def period_statistics_sample():
    """Create period statistics for testing historical bar charts."""

    data = pd.DataFrame({
        "country": [
            "Greece", "Greece", "Greece", "Greece",
            "Greece", "Greece",
            "France", "France", "France", "France",
            "France", "France"
        ],
        "year": [
            1985, 1986, 1990, 1991, 2000, 2001,
            1985, 1986, 1990, 1991, 2000, 2001
        ],
        "d": [
            40.0, 50.0, 70.0, 80.0, 100.0, np.nan,
            30.0, 35.0, 40.0, 45.0, 60.0, 65.0
        ],
        "rgc": [
            2.0, 3.0, 1.0, 2.0, 4.0, 5.0,
            2.5, 3.0, 1.5, 2.0, 3.0, 3.5
        ],
        "GG_debt": [1] * 12
    })

    return calculate_period_statistics(
        data=data,
        countries=["Greece", "France"],
        indicators=["d", "rgc"],
        start=1985,
        end=2001,
        period_length=10,
        government_coverage="General"
    )

# ============================================================
# PLOT PERIOD STATISTICS TESTS
# ============================================================


def test_period_statistics_plot_returns_figure(
    period_statistics_sample
):
    """The function should return a Plotly figure."""

    fig = plot_period_statistics(
        statistics=period_statistics_sample,
        indicator=DEBT_NAME,
        statistic="Mean",
        orientation="vertical"
    )

    assert isinstance(fig, go.Figure)


def test_period_statistics_plot_vertical(
    period_statistics_sample
):
    """Vertical charts should place periods on the horizontal axis."""

    fig = plot_period_statistics(
        statistics=period_statistics_sample,
        indicator=DEBT_NAME,
        orientation="vertical"
    )

    assert len(fig.data) == 2

    for trace in fig.data:
        assert isinstance(trace, go.Bar)
        assert trace.orientation in (None, "v")

        assert list(trace.x) == [
            "1980 to 1989",
            "1990 to 1999",
            "2000 to 2009"
        ]


def test_period_statistics_plot_horizontal(
    period_statistics_sample
):
    """Horizontal charts should place periods on the vertical axis."""

    fig = plot_period_statistics(
        statistics=period_statistics_sample,
        indicator=DEBT_NAME,
        orientation="horizontal"
    )

    assert len(fig.data) == 2

    for trace in fig.data:
        assert trace.orientation == "h"

        assert list(trace.y) == [
            "1980 to 1989",
            "1990 to 1999",
            "2000 to 2009"
        ]


def test_period_statistics_plot_multiple_countries(
    period_statistics_sample
):
    """Each country should have its own bar trace."""

    fig = plot_period_statistics(
        statistics=period_statistics_sample,
        indicator=DEBT_NAME
    )

    countries = {trace.name for trace in fig.data}

    assert countries == {"Greece", "France"}

    assert fig.layout.barmode == "group"


def test_period_statistics_plot_correct_values(
    period_statistics_sample
):
    """Bar values should match the calculated period statistics."""

    fig = plot_period_statistics(
        statistics=period_statistics_sample,
        indicator=DEBT_NAME,
        statistic="Mean"
    )

    traces = {
        trace.name: trace
        for trace in fig.data
    }

    # Greece:
    # 1980s: mean(40, 50) = 45
    # 1990s: mean(70, 80) = 75
    # 2000s: 100, since 2001 is missing

    assert list(traces["Greece"].y) == pytest.approx(
        [45.0, 75.0, 100.0]
    )

    # France:
    # 1980s: mean(30, 35) = 32.5
    # 1990s: mean(40, 45) = 42.5
    # 2000s: mean(60, 65) = 62.5

    assert list(traces["France"].y) == pytest.approx(
        [32.5, 42.5, 62.5]
    )


def test_period_statistics_plot_statistic_selection(
    period_statistics_sample
):
    """Users should be able to select different statistics."""

    fig = plot_period_statistics(
        statistics=period_statistics_sample,
        indicator=DEBT_NAME,
        statistic="Maximum"
    )

    traces = {
        trace.name: trace
        for trace in fig.data
    }

    assert list(traces["Greece"].y) == pytest.approx(
        [50.0, 80.0, 100.0]
    )


def test_period_statistics_plot_indicator_selection(
    period_statistics_sample
):
    """The function should select the requested indicator."""

    fig = plot_period_statistics(
        statistics=period_statistics_sample,
        indicator=GROWTH_NAME,
        statistic="Mean"
    )

    traces = {
        trace.name: trace
        for trace in fig.data
    }

    assert list(traces["Greece"].y) == pytest.approx(
        [2.5, 1.5, 4.5]
    )


def test_period_statistics_plot_requires_indicator(
    period_statistics_sample
):
    """Multiple indicators should require an explicit selection."""

    with pytest.raises(
        ValueError,
        match="Select an indicator"
    ):
        plot_period_statistics(
            statistics=period_statistics_sample
        )


def test_period_statistics_plot_single_indicator_auto_selection(
    period_statistics_sample
):
    """A single indicator should be selected automatically."""

    single_indicator = period_statistics_sample.loc[
        [DEBT_NAME]
    ].copy()

    fig = plot_period_statistics(
        statistics=single_indicator
    )

    assert isinstance(fig, go.Figure)

    assert len(fig.data) == 2


def test_period_statistics_plot_hover_information(
    period_statistics_sample
):
    """Hover information should include data quality information."""

    fig = plot_period_statistics(
        statistics=period_statistics_sample,
        indicator=DEBT_NAME
    )

    for trace in fig.data:

        hover_information = " ".join(
            str(value)
            for value in trace.hovertext
        )

        assert "Available Years" in hover_information
        assert "Expected Years" in hover_information
        assert "Data Coverage" in hover_information
        assert "Calendar Period" in hover_information


def test_period_statistics_plot_no_bar_labels(
    period_statistics_sample
):
    """Bar labels should remain hidden while hover information is preserved."""

    fig = plot_period_statistics(
        statistics=period_statistics_sample,
        indicator=DEBT_NAME
    )

    for trace in fig.data:
        assert trace.text is None
        assert trace.hovertext is not None


def test_period_statistics_plot_custom_title(
    period_statistics_sample
):
    """Users should be able to specify a custom figure title."""

    fig = plot_period_statistics(
        statistics=period_statistics_sample,
        indicator=DEBT_NAME,
        title="Historical Public Debt Comparison"
    )

    assert fig.layout.title.text == (
        "Historical Public Debt Comparison"
    )


def test_period_statistics_plot_invalid_statistic(
    period_statistics_sample
):
    """Unsupported statistics should raise ValueError."""

    with pytest.raises(
        ValueError,
        match="Unsupported statistic"
    ):
        plot_period_statistics(
            statistics=period_statistics_sample,
            statistic="Variance"
        )


def test_period_statistics_plot_invalid_orientation(
    period_statistics_sample
):
    """Unsupported chart orientations should raise ValueError."""

    with pytest.raises(
        ValueError,
        match="orientation"
    ):
        plot_period_statistics(
            statistics=period_statistics_sample,
            orientation="diagonal"
        )


def test_period_statistics_plot_invalid_indicator(
    period_statistics_sample
):
    """An unavailable indicator should raise ValueError."""

    with pytest.raises(
        ValueError,
        match="not found"
    ):
        plot_period_statistics(
            statistics=period_statistics_sample,
            indicator="Inflation"
        )


def test_period_statistics_plot_missing_columns(
    period_statistics_sample
):
    """Missing required statistics columns should raise ValueError."""

    invalid_data = period_statistics_sample.drop(
        columns=["Data Coverage"]
    )

    with pytest.raises(
        ValueError,
        match="Required period statistics columns"
    ):
        plot_period_statistics(
            statistics=invalid_data
        )


def test_period_statistics_plot_invalid_index(
    period_statistics_sample
):
    """The function should require the expected hierarchical index."""

    invalid_data = period_statistics_sample.reset_index()

    with pytest.raises(
        ValueError,
        match="Expected a MultiIndex"
    ):
        plot_period_statistics(
            statistics=invalid_data
        )


def test_period_statistics_plot_preserves_input(
    period_statistics_sample
):
    """Creating the figure should not modify the source statistics."""

    original = period_statistics_sample.copy(deep=True)

    plot_period_statistics(
        statistics=period_statistics_sample,
        indicator=DEBT_NAME
    )

    pd.testing.assert_frame_equal(
        period_statistics_sample,
        original
    )


@pytest.fixture
def interest_growth_sample_data():
    """Sample data for testing the interest and growth differential plot."""

    return pd.DataFrame({
        "country": [
            "Greece", "Greece", "Greece",
            "Greece", "Greece", "Greece",
            "France", "France"
        ],
        "year": [
            2000, 2001, 2002,
            2003, 2004, 2005,
            2000, 2001
        ],
        "rltir": [
            4.0, 3.0, -2.0,
            -3.0, 0.0, np.nan,
            2.0, 1.0
        ],
        "rgc": [
            2.0, -1.0, 3.0,
            -2.0, 2.0, 4.0,
            3.0, 2.0
        ]
    })

# ============================================================
# INTEREST AND GROWTH DIFFERENTIAL PLOT TESTS
# ============================================================


def test_interest_growth_plot_returns_figure(interest_growth_sample_data):
    """The function should return a Plotly figure."""

    fig = plot_interest_growth_differential(
        data=interest_growth_sample_data,
        country="Greece",
        start=2000,
        end=2005
    )

    assert isinstance(fig, go.Figure)


def test_interest_growth_plot_scenario_classification(
    interest_growth_sample_data
):
    """Observations should be classified by the signs of r and g."""

    fig = plot_interest_growth_differential(
        data=interest_growth_sample_data,
        country="Greece",
        start=2000,
        end=2005
    )

    scenarios = {trace.name for trace in fig.data}

    assert scenarios == {
        "Positive r, Positive g",
        "Positive r, Negative g",
        "Negative r, Positive g",
        "Negative r, Negative g",
        "Zero boundary"
    }


def test_interest_growth_plot_correct_coordinates(
    interest_growth_sample_data
):
    """Scatter coordinates should match the original observations."""

    fig = plot_interest_growth_differential(
        data=interest_growth_sample_data,
        country="Greece",
        start=2000,
        end=2005
    )

    coordinates = {
        trace.name: (float(trace.x[0]), float(trace.y[0]))
        for trace in fig.data
    }

    assert coordinates["Positive r, Positive g"] == (2.0, 4.0)
    assert coordinates["Positive r, Negative g"] == (-1.0, 3.0)
    assert coordinates["Negative r, Positive g"] == (3.0, -2.0)
    assert coordinates["Negative r, Negative g"] == (-2.0, -3.0)
    assert coordinates["Zero boundary"] == (2.0, 0.0)


def test_interest_growth_plot_differential_values(
    interest_growth_sample_data
):
    """Hover data should contain the calculated interest and growth differential."""

    fig = plot_interest_growth_differential(
        data=interest_growth_sample_data,
        country="Greece",
        start=2000,
        end=2005
    )

    # Plotly Express stores numerical hover values in customdata.
    # We verify that all expected differentials are present.

    differentials = []

    for trace in fig.data:
        for row in trace.customdata:
            differentials.append(float(row[1]))

    assert sorted(differentials) == pytest.approx(
        sorted([2.0, 4.0, -5.0, -1.0, -2.0])
    )


def test_interest_growth_plot_missing_observations(
    interest_growth_sample_data
):
    """Years without paired observations should be excluded."""

    fig = plot_interest_growth_differential(
        data=interest_growth_sample_data,
        country="Greece",
        start=2000,
        end=2005
    )

    total_observations = sum(
        len(trace.x)
        for trace in fig.data
    )

    assert total_observations == 5


def test_interest_growth_plot_country_filter(
    interest_growth_sample_data
):
    """The function should include only the selected country."""

    fig = plot_interest_growth_differential(
        data=interest_growth_sample_data,
        country="France",
        start=2000,
        end=2001
    )

    total_observations = sum(
        len(trace.x)
        for trace in fig.data
    )

    assert total_observations == 2

    coordinates = {
        (float(x), float(y))
        for trace in fig.data
        for x, y in zip(trace.x, trace.y)
    }

    assert coordinates == {
        (3.0, 2.0),
        (2.0, 1.0)
    }


def test_interest_growth_plot_year_filter(
    interest_growth_sample_data
):
    """Only observations within the selected historical period should appear."""

    fig = plot_interest_growth_differential(
        data=interest_growth_sample_data,
        country="Greece",
        start=2001,
        end=2003
    )

    total_observations = sum(
        len(trace.x)
        for trace in fig.data
    )

    assert total_observations == 3


def test_interest_growth_plot_reference_line(
    interest_growth_sample_data
):
    """The figure should contain the diagonal reference line r = g."""

    fig = plot_interest_growth_differential(
        data=interest_growth_sample_data,
        country="Greece",
        start=2000,
        end=2005
    )

    diagonal_lines = [
        shape
        for shape in fig.layout.shapes
        if shape.type == "line"
        and shape.x0 == shape.y0
        and shape.x1 == shape.y1
    ]

    assert len(diagonal_lines) == 1


def test_interest_growth_plot_zero_reference_lines(
    interest_growth_sample_data
):
    """The figure should contain horizontal and vertical zero lines."""

    fig = plot_interest_growth_differential(
        data=interest_growth_sample_data,
        country="Greece",
        start=2000,
        end=2005
    )

    horizontal_zero = [
        shape
        for shape in fig.layout.shapes
        if shape.type == "line"
        and shape.y0 == 0
        and shape.y1 == 0
    ]

    vertical_zero = [
        shape
        for shape in fig.layout.shapes
        if shape.type == "line"
        and shape.x0 == 0
        and shape.x1 == 0
    ]

    assert len(horizontal_zero) == 1
    assert len(vertical_zero) == 1


def test_interest_growth_plot_negative_region(
    interest_growth_sample_data
):
    """The negative differential region should be highlighted."""

    fig = plot_interest_growth_differential(
        data=interest_growth_sample_data,
        country="Greece",
        start=2000,
        end=2005,
        show_negative_region=True
    )

    shaded_regions = [
        shape
        for shape in fig.layout.shapes
        if shape.type == "path"
    ]

    assert len(shaded_regions) == 1

    assert shaded_regions[0].fillcolor == "lightgreen"


def test_interest_growth_plot_hide_negative_region(
    interest_growth_sample_data
):
    """The negative differential shading should be optional."""

    fig = plot_interest_growth_differential(
        data=interest_growth_sample_data,
        country="Greece",
        start=2000,
        end=2005,
        show_negative_region=False
    )

    shaded_regions = [
        shape
        for shape in fig.layout.shapes
        if shape.type == "path"
    ]

    assert len(shaded_regions) == 0


def test_interest_growth_plot_hide_scenarios(
    interest_growth_sample_data
):
    """Disabling scenario colours should produce a single scatter trace."""

    fig = plot_interest_growth_differential(
        data=interest_growth_sample_data,
        country="Greece",
        start=2000,
        end=2005,
        show_scenarios=False
    )

    assert len(fig.data) == 1

    assert len(fig.data[0].x) == 5


def test_interest_growth_plot_year_labels(
    interest_growth_sample_data
):
    """Year labels should match the years of the observations."""

    fig = plot_interest_growth_differential(
        data=interest_growth_sample_data,
        country="Greece",
        start=2000,
        end=2005,
        show_year_labels=True
    )

    years = {
        int(float(year))
        for trace in fig.data
        for year in trace.text
    }

    assert years == {
        2000, 2001, 2002, 2003, 2004
    }


def test_interest_growth_plot_default_no_year_labels(
    interest_growth_sample_data
):
    """Year labels should be hidden by default."""

    fig = plot_interest_growth_differential(
        data=interest_growth_sample_data,
        country="Greece",
        start=2000,
        end=2005
    )

    for trace in fig.data:
        assert trace.text is None


def test_interest_growth_plot_invalid_year_range(
    interest_growth_sample_data
):
    """An invalid historical period should raise ValueError."""

    with pytest.raises(ValueError, match="Start year"):

        plot_interest_growth_differential(
            data=interest_growth_sample_data,
            country="Greece",
            start=2005,
            end=2000
        )


def test_interest_growth_plot_no_paired_observations(
    interest_growth_sample_data
):
    """A period without paired observations should raise ValueError."""

    with pytest.raises(ValueError, match="No paired observations"):

        plot_interest_growth_differential(
            data=interest_growth_sample_data,
            country="Greece",
            start=2010,
            end=2020
        )


def test_interest_growth_plot_missing_columns(
    interest_growth_sample_data
):
    """Missing required dataset columns should raise ValueError."""

    invalid_data = interest_growth_sample_data.drop(
        columns=["rltir"]
    )

    with pytest.raises(ValueError, match="Missing required columns"):

        plot_interest_growth_differential(
            data=invalid_data,
            country="Greece",
            start=2000,
            end=2005
        )


def test_interest_growth_plot_duplicate_years(
    interest_growth_sample_data
):
    """Duplicate observations for the selected country should be rejected."""

    duplicated_data = pd.concat(
        [
            interest_growth_sample_data,
            interest_growth_sample_data.iloc[[0]]
        ],
        ignore_index=True
    )

    with pytest.raises(ValueError, match="Duplicate"):

        plot_interest_growth_differential(
            data=duplicated_data,
            country="Greece",
            start=2000,
            end=2005
        )


def test_interest_growth_plot_preserves_input(
    interest_growth_sample_data
):
    """Generating the figure should not modify the input DataFrame."""

    original = interest_growth_sample_data.copy(deep=True)

    plot_interest_growth_differential(
        data=interest_growth_sample_data,
        country="Greece",
        start=2000,
        end=2005
    )

    pd.testing.assert_frame_equal(
        interest_growth_sample_data,
        original
    )
