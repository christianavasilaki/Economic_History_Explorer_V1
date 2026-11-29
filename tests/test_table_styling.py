"""Tests for the interactive Pandas table styling functions."""

import pandas as pd
import pytest
from pandas.io.formats.style import Styler

from src.data_availability import INDICATOR_NAMES
from src.economic_analysis import (
    rank_countries_by_year,
    rank_countries_by_period,
    calculate_descriptive_statistics,
    find_historical_extremes,
)
from src.table_styling import (
    style_ranking_table,
    style_descriptive_statistics,
    style_historical_extremes,
)


@pytest.fixture
def ranking_sample_data():
    return pd.DataFrame({
        "country": ["France", "Greece", "Italy",
                    "France", "Greece", "Italy"],
        "year": [2020, 2020, 2020, 2021, 2021, 2021],
        "d": [100.0, 160.0, 120.0, 110.0, 170.0, None],
        "GG_debt": [1, 1, 1, 1, 1, 1],
    })


@pytest.fixture
def descriptive_sample_data():
    return pd.DataFrame({
        "country": ["France"] * 3 + ["Greece"] * 3 + ["Italy"] * 3,
        "year": [2020, 2021, 2022] * 3,
        "d": [100.0, 110.0, 120.0,
              150.0, 160.0, 170.0,
              100.0, 110.0, None],
        "rgc": [-5.0, 3.0, 2.0,
                -8.0, 5.0, 4.0,
                -6.0, 4.0, 3.0],
        "GG_debt": [1, 1, 1, 1, 1, 1, 0, 0, 0],
    })


def test_style_ranking_returns_styler(ranking_sample_data):

    ranking = rank_countries_by_year(
        ranking_sample_data,
        indicator="d",
        year=2020
    )

    result = style_ranking_table(ranking)

    assert isinstance(result, Styler)
def test_style_ranking_caption(ranking_sample_data):

    ranking = rank_countries_by_year(
        ranking_sample_data,
        indicator="d",
        year=2020
    )

    styled = style_ranking_table(ranking)

    assert "2020" in styled.caption
    assert ranking.attrs["title"] in styled.caption
    assert "Countries included: 3" in styled.caption
def test_style_ranking_number_format(ranking_sample_data):

    ranking = rank_countries_by_year(
        ranking_sample_data,
        indicator="d",
        year=2020
    )

    styled = style_ranking_table(ranking)

    html = styled.to_html()

    assert "160.00" in html
    assert "+26.32%" in html

@pytest.mark.parametrize("show_lines", [True, False])
def test_style_ranking_vertical_lines(
    ranking_sample_data,
    show_lines
):

    ranking = rank_countries_by_year(
        ranking_sample_data,
        indicator="d",
        year=2020
    )

    styled = style_ranking_table(
        ranking,
        show_vertical_lines=show_lines
    )

    html = styled.to_html()

    if show_lines:
        assert "border-right: 1px solid #d6dce3" in html
    else:
        assert "border-right: none" in html
def test_style_ranking_horizontal_bars(ranking_sample_data):

    ranking = rank_countries_by_year(
        ranking_sample_data,
        indicator="d",
        year=2020
    )

    styled = style_ranking_table(
        ranking,
        show_bars=True
    )

    html = styled.to_html()

    assert "linear-gradient" in html

def test_style_period_ranking(ranking_sample_data):

    ranking = rank_countries_by_period(
        ranking_sample_data,
        indicator="d",
        start=2020,
        end=2021,
        min_coverage=0.5
    )

    styled = style_ranking_table(ranking)

    html = styled.to_html()

    assert "Available Years" in html
    assert "Data Coverage" in html
    assert "50%" in html
def test_style_ranking_preserves_data(ranking_sample_data):

    ranking = rank_countries_by_year(
        ranking_sample_data,
        indicator="d",
        year=2020
    )

    original = ranking.copy(deep=True)

    style_ranking_table(
        ranking,
        show_vertical_lines=True,
        show_bars=True
    ).to_html()

    pd.testing.assert_frame_equal(ranking, original)


def test_descriptive_style_returns_styler(descriptive_sample_data):
    """The styling function should return a Pandas Styler."""

    statistics = calculate_descriptive_statistics(
        data=descriptive_sample_data,
        countries=["France", "Greece"],
        indicators=["d", "rgc"],
        start=2020,
        end=2022
    )

    result = style_descriptive_statistics(statistics)

    assert isinstance(result, Styler)
def test_descriptive_style_auto_comparison(descriptive_sample_data):
    """Multiple countries should automatically use comparison layout."""

    statistics = calculate_descriptive_statistics(
        data=descriptive_sample_data,
        countries=["France", "Greece"],
        indicators=["d", "rgc"],
        start=2020,
        end=2022
    )

    styled = style_descriptive_statistics(
        statistics,
        layout="auto"
    )

    assert isinstance(styled.data.index, pd.MultiIndex)

    assert styled.data.index.names == ["Indicator", "Country"]

    assert len(styled.data) == 4
def test_descriptive_style_auto_single(descriptive_sample_data):
    """One country should automatically use the transposed layout."""

    statistics = calculate_descriptive_statistics(
        data=descriptive_sample_data,
        countries="Greece",
        indicators=["d", "rgc"],
        start=2020,
        end=2022
    )

    styled = style_descriptive_statistics(
        statistics,
        layout="auto"
    )

    assert not isinstance(styled.data.index, pd.MultiIndex)

    assert INDICATOR_NAMES["d"] in styled.data.columns

    assert INDICATOR_NAMES["rgc"] in styled.data.columns

    assert "Mean" in styled.data.index

    assert "Data Coverage" in styled.data.index
def test_descriptive_style_single_indicator(descriptive_sample_data):
    """The single country layout should work with one indicator."""

    statistics = calculate_descriptive_statistics(
        data=descriptive_sample_data,
        countries="France",
        indicators="d",
        start=2020,
        end=2022
    )

    styled = style_descriptive_statistics(statistics)

    assert styled.data.shape == (6, 1)

    assert INDICATOR_NAMES["d"] in styled.data.columns
def test_descriptive_style_forced_comparison(descriptive_sample_data):
    """A single country should support comparison layout."""

    statistics = calculate_descriptive_statistics(
        data=descriptive_sample_data,
        countries="France",
        indicators=["d", "rgc"],
        start=2020,
        end=2022
    )

    styled = style_descriptive_statistics(
        statistics,
        layout="comparison"
    )

    assert isinstance(styled.data.index, pd.MultiIndex)

    assert styled.data.index.names == ["Indicator", "Country"]
def test_descriptive_style_invalid_single_layout(descriptive_sample_data):
    """Single country layout must reject multiple countries."""

    statistics = calculate_descriptive_statistics(
        data=descriptive_sample_data,
        countries=["France", "Greece"],
        indicators="d",
        start=2020,
        end=2022
    )

    with pytest.raises(ValueError, match="exactly one country"):
        style_descriptive_statistics(
            statistics,
            layout="single"
        )
def test_descriptive_style_caption(descriptive_sample_data):
    """The table caption should contain the historical period."""

    statistics = calculate_descriptive_statistics(
        data=descriptive_sample_data,
        countries=["France", "Greece"],
        indicators="d",
        start=2020,
        end=2022
    )

    styled = style_descriptive_statistics(statistics)

    assert statistics.attrs["title"] in styled.caption
    assert "<strong>" in styled.caption
    assert "Data coverage:" in styled.caption

    assert "2020 to 2022" in styled.caption
def test_descriptive_style_single_caption(descriptive_sample_data):
    """The transposed table caption should identify the country."""

    statistics = calculate_descriptive_statistics(
        data=descriptive_sample_data,
        countries="Greece",
        indicators="d",
        start=2020,
        end=2022
    )

    styled = style_descriptive_statistics(statistics)

    assert "Greece" in styled.caption

    assert "2020 to 2022" in styled.caption
def test_descriptive_style_comparison_formatting(descriptive_sample_data):
    """Statistical values should display with two decimal places."""

    statistics = calculate_descriptive_statistics(
        data=descriptive_sample_data,
        countries=["France", "Greece"],
        indicators="d",
        start=2020,
        end=2022
    )

    styled = style_descriptive_statistics(statistics)

    html = styled.to_html()

    assert "110.00" in html

    assert "160.00" in html

    assert "100%" in html
def test_descriptive_style_single_formatting(descriptive_sample_data):
    """Transposed tables should correctly format statistics and coverage."""

    statistics = calculate_descriptive_statistics(
        data=descriptive_sample_data,
        countries="Greece",
        indicators=["d", "rgc"],
        start=2020,
        end=2022
    )

    styled = style_descriptive_statistics(statistics)

    html = styled.to_html()

    assert "160.00" in html

    assert "100%" in html

    assert "Data Coverage" in html
def test_descriptive_style_vertical_borders(descriptive_sample_data):
    """Vertical borders should be visible when enabled."""

    statistics = calculate_descriptive_statistics(
        data=descriptive_sample_data,
        countries=["France", "Greece"],
        indicators="d",
        start=2020,
        end=2022
    )

    styled = style_descriptive_statistics(
        statistics,
        show_vertical_lines=True
    )

    html = styled.to_html()

    assert "border-right: 1px solid #d6dce3" in html
def test_descriptive_style_no_vertical_borders(descriptive_sample_data):
    """Vertical borders should be removable."""

    statistics = calculate_descriptive_statistics(
        data=descriptive_sample_data,
        countries=["France", "Greece"],
        indicators="d",
        start=2020,
        end=2022
    )

    styled = style_descriptive_statistics(
        statistics,
        show_vertical_lines=False
    )

    html = styled.to_html()

    assert "border-right: none" in html
def test_descriptive_style_comparison_coverage_warning(
    descriptive_sample_data
):
    """Incomplete coverage should receive conditional formatting."""

    statistics = calculate_descriptive_statistics(
        data=descriptive_sample_data,
        countries=["France", "Italy"],
        indicators="d",
        start=2020,
        end=2022,
        government_coverage=None
    )

    styled = style_descriptive_statistics(
        statistics,
        layout="comparison",
        coverage_warning=0.9
    )

    html = styled.to_html()

    assert "background-color: #fff3cd" in html

    assert "67%" in html
@pytest.mark.parametrize(
    "threshold, expected_highlight",
    [
        (0.5, False),
        (0.8, True),
        (0.9, True),
        (1.0, True)
    ]
)
def test_descriptive_style_coverage_threshold(
    descriptive_sample_data,
    threshold,
    expected_highlight
):
    """Highlighting should depend on the selected coverage threshold."""

    statistics = calculate_descriptive_statistics(
        data=descriptive_sample_data,
        countries="Italy",
        indicators="d",
        start=2020,
        end=2022,
        government_coverage="Central"
    )

    styled = style_descriptive_statistics(
        statistics,
        coverage_warning=threshold
    )

    html = styled.to_html()

    has_highlight = "background-color: #fff3cd" in html

    assert has_highlight == expected_highlight
@pytest.mark.parametrize(
    "layout",
    ["vertical", "horizontal", "unknown", ""]
)
def test_descriptive_style_invalid_layout(
    descriptive_sample_data,
    layout
):
    """Unsupported layouts should raise ValueError."""

    statistics = calculate_descriptive_statistics(
        data=descriptive_sample_data,
        countries="France",
        indicators="d",
        start=2020,
        end=2022
    )

    with pytest.raises(ValueError, match="layout"):
        style_descriptive_statistics(
            statistics,
            layout=layout
        )
@pytest.mark.parametrize(
    "threshold",
    [-0.1, 1.1, 2.0]
)
def test_descriptive_style_invalid_coverage(
    descriptive_sample_data,
    threshold
):
    """Coverage thresholds must be between zero and one."""

    statistics = calculate_descriptive_statistics(
        data=descriptive_sample_data,
        countries="France",
        indicators="d",
        start=2020,
        end=2022
    )

    with pytest.raises(ValueError, match="coverage_warning"):
        style_descriptive_statistics(
            statistics,
            coverage_warning=threshold
        )
def test_descriptive_style_requires_multiindex():
    """The styling function should reject DataFrames without a MultiIndex."""

    data = pd.DataFrame({
        "Country": ["France", "Greece"],
        "Mean": [100.0, 150.0]
    })

    with pytest.raises(ValueError, match="MultiIndex"):
        style_descriptive_statistics(data)
def test_descriptive_style_invalid_index_names():
    """The MultiIndex levels must be Indicator and Country."""

    data = pd.DataFrame(
        {
            "Mean": [100.0, 150.0],
            "Data Coverage": [1.0, 0.8]
        },
        index=pd.MultiIndex.from_tuples(
            [
                ("Debt", "France"),
                ("Debt", "Greece")
            ],
            names=["Variable", "Country"]
        )
    )

    with pytest.raises(ValueError, match="Expected index levels"):
        style_descriptive_statistics(data)
@pytest.mark.parametrize(
    "layout",
    ["auto", "comparison", "single"]
)
def test_descriptive_style_preserves_data(
    descriptive_sample_data,
    layout
):
    """Styling should never modify the original statistical results."""

    statistics = calculate_descriptive_statistics(
        data=descriptive_sample_data,
        countries="Greece",
        indicators=["d", "rgc"],
        start=2020,
        end=2022
    )

    original = statistics.copy(deep=True)

    styled = style_descriptive_statistics(
        statistics,
        layout=layout
    )

    styled.to_html()

    pd.testing.assert_frame_equal(statistics, original)
def test_descriptive_style_preserves_values(descriptive_sample_data):
    """Styling should preserve numerical values and their interpretation."""

    statistics = calculate_descriptive_statistics(
        data=descriptive_sample_data,
        countries="Greece",
        indicators=["d", "rgc"],
        start=2020,
        end=2022
    )

    styled = style_descriptive_statistics(statistics)

    debt_name = INDICATOR_NAMES["d"]

    original_mean = statistics.loc[
        (debt_name, "Greece"),
        "Mean"
    ]

    displayed_mean = styled.data.loc[
        "Mean",
        debt_name
    ]

    assert displayed_mean == pytest.approx(original_mean)


# ============================================================
# HISTORICAL EXTREMES TABLE STYLING
# ============================================================

@pytest.mark.parametrize("ascending, direction, colour", [
    (False, "Highest", "#2563eb"),
    (True, "Lowest", "#dc2626"),
])
def test_extremes_caption_direction_and_colour(
    descriptive_sample_data, ascending, direction, colour
):
    extremes = find_historical_extremes(
        descriptive_sample_data,
        indicator="rgc",
        start=2020,
        end=2022,
        top_n=3,
        ascending=ascending,
    )

    styled = style_historical_extremes(extremes)

    assert isinstance(styled, Styler)
    assert direction in styled.caption
    assert colour in styled.caption
    assert INDICATOR_NAMES["rgc"] in styled.caption
    assert "All Countries | 2020 to 2022" in styled.caption
    assert f"{len(extremes)} " in styled.caption


def test_extremes_selected_country_caption(descriptive_sample_data):
    extremes = find_historical_extremes(
        descriptive_sample_data,
        indicator="rgc",
        start=2020,
        end=2022,
        countries="Greece",
        ascending=True,
    )
    styled = style_historical_extremes(extremes)
    assert "Greece | 2020 to 2022" in styled.caption


def test_extremes_value_format_and_rank(descriptive_sample_data):
    """Verify numerical formatting and preservation of ranks."""

    extremes = find_historical_extremes(
        descriptive_sample_data,
        indicator="d",
        start=2020,
        end=2022,
        top_n=2,
    )

    styled = style_historical_extremes(extremes)

    html = styled.to_html()

    # Verify numerical formatting.
    assert "170.00" in html
    assert "2022" in html

    # Rank is now displayed as a regular column.
    assert "Rank" in styled.data.columns

    # Verify that the original ranks are preserved.
    assert styled.data["Rank"].tolist() == extremes.index.tolist()

    # Verify that the styling DataFrame has a unique index.
    assert styled.data.index.is_unique

    # Verify that the original ranking remains unchanged.
    assert extremes.index.name == "Rank"

@pytest.mark.parametrize("show_lines", [True, False])
def test_extremes_vertical_borders(descriptive_sample_data, show_lines):
    extremes = find_historical_extremes(
        descriptive_sample_data, "rgc", 2020, 2022
    )
    html = style_historical_extremes(
        extremes, show_vertical_lines=show_lines
    ).to_html()
    expected = (
        "border-right: 1px solid #d6dce3"
        if show_lines else "border-right: none"
    )
    assert expected in html


def test_extremes_optional_bars(descriptive_sample_data):
    extremes = find_historical_extremes(
        descriptive_sample_data, "rgc", 2020, 2022
    )
    html = style_historical_extremes(
        extremes, show_bars=True
    ).to_html()
    assert "linear-gradient" in html


def test_extremes_coverage_warning(descriptive_sample_data):
    extremes = find_historical_extremes(
        descriptive_sample_data,
        indicator="d",
        start=2020,
        end=2022,
        top_n=4,
        government_coverage=None,
    )
    styled = style_historical_extremes(
        extremes,
        data=descriptive_sample_data,
    )
    assert "<strong>Coverage warning:</strong>" in styled.caption
    assert "Institutional coverage may differ" in styled.caption


def test_extremes_no_coverage_warning_for_filtered_data(
    descriptive_sample_data,
):
    extremes = find_historical_extremes(
        descriptive_sample_data,
        indicator="d",
        start=2020,
        end=2022,
        government_coverage="General",
    )
    styled = style_historical_extremes(
        extremes, data=descriptive_sample_data
    )
    assert "Coverage warning:" not in styled.caption


def test_extremes_preserves_input(descriptive_sample_data):
    extremes = find_historical_extremes(
        descriptive_sample_data,
        indicator="rgc",
        start=2020,
        end=2022,
    )
    original = extremes.copy(deep=True)
    style_historical_extremes(extremes, show_bars=True).to_html()
    pd.testing.assert_frame_equal(extremes, original)


def test_extremes_reject_multiple_indicators():
    invalid = pd.DataFrame({
        "Country": ["Greece"],
        "Year": [2020],
        "Debt": [100.0],
        "Growth": [2.0],
    })
    with pytest.raises(ValueError, match="exactly one"):
        style_historical_extremes(invalid)


def test_descriptive_style_missing_values_display_as_na():
    index = pd.MultiIndex.from_tuples(
        [("Debt", "Greece")], names=["Indicator", "Country"]
    )
    statistics = pd.DataFrame({
        "Mean": [float("nan")],
        "Median": [float("nan")],
        "Minimum": [float("nan")],
        "Maximum": [float("nan")],
        "Std. Deviation": [float("nan")],
        "Data Coverage": [0.0],
    }, index=index)
    assert "N/A" in style_descriptive_statistics(statistics).to_html()


def test_descriptive_coverage_caption_threshold(descriptive_sample_data):
    statistics = calculate_descriptive_statistics(
        descriptive_sample_data,
        countries="Italy",
        indicators="d",
        start=2020,
        end=2022,
        government_coverage="Central",
    )
    styled = style_descriptive_statistics(
        statistics, coverage_warning=0.8
    )
    assert "80%" in styled.caption
    assert "Data coverage:" in styled.caption
