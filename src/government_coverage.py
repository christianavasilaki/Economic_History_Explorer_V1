import pandas as pd


# ============================================================
# GOVERNMENT COVERAGE CONFIGURATION
# ============================================================

# Map each fiscal indicator to its corresponding
# government coverage variable.

COVERAGE_MAPPING = {
    "rev": "GG_budg",
    "exp": "GG_budg",
    "ie": "GG_budg",
    "prim_exp": "GG_budg",
    "pb": "GG_budg",
    "d": "GG_debt"
}


# Descriptive labels for government coverage classifications.
# These labels should be verified against IMF documentation
# before being used as authoritative classifications.

GOVERNMENT_LEVELS = {
    0: "Central",
    1: "General"
}


# Descriptive names for the fiscal indicators.

INDICATOR_NAMES = {
    "rev": "Government Revenue",
    "exp": "Government Expenditure",
    "ie": "Interest Expenditure",
    "prim_exp": "Primary Expenditure",
    "pb": "Primary Balance",
    "d": "Public Debt"
}


# ============================================================
# GOVERNMENT COVERAGE DIAGNOSTIC
# ============================================================

def check_government_coverage(data, coverage_type=None, by_country=False):
    """
    Analyse government coverage patterns across countries.

    Government coverage is classified into three observed patterns:

    1. Central Throughout
    2. General Throughout
    3. Central to General

    Parameters
    ----------
    data : pd.DataFrame
        Input dataset containing country, year and government
        coverage classifications.

    coverage_type : str or None, default None
        Select the government coverage variable.

        "budget" : GG_budg
        "debt"   : GG_debt
        None     : Both coverage variables

    by_country : bool, default False
        If False, return the number of countries following
        each coverage pattern.

        If True, return the coverage pattern, historical
        coverage periods and transition year for each country.

    Returns
    -------
    pd.DataFrame
        Government coverage summary.

    Notes
    -----
    Coverage periods refer to observed classifications,
    not necessarily continuous annual economic observations.

    The function assumes the three patterns established
    by the initial analysis of the IMF dataset.

    Unexpected transitions raise a ValueError.
    """

    # ========================================================
    # STEP 1: VALIDATE INPUT
    # ========================================================

    if data.empty:
        raise ValueError("The input DataFrame is empty")

    coverage_mapping = {
        "budget": "GG_budg",
        "debt": "GG_debt"
    }

    if coverage_type is None:
        selected_types = list(coverage_mapping.keys())

    elif coverage_type in coverage_mapping:
        selected_types = [coverage_type]

    else:
        raise ValueError(
            "coverage_type must be 'budget', 'debt', or None"
        )

    required_columns = ["country", "year"] + [
        coverage_mapping[coverage]
        for coverage in selected_types
    ]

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
    # STEP 2: ANALYSE COVERAGE PATTERNS
    # ========================================================

    coverage_results = []

    for coverage in selected_types:

        coverage_column = coverage_mapping[coverage]

        coverage_data = (
            data[["country", "year", coverage_column]]
            .sort_values(["country", "year"])
            .copy()
        )

        # Validate coverage classifications

        if (
            coverage_data[coverage_column].isna().any()
            or not coverage_data[coverage_column].isin([0, 1]).all()
        ):
            raise ValueError(
                f"Invalid or missing classifications in {coverage_column}"
            )

        # Identify the preceding classification within each country

        coverage_data["previous_coverage"] = (
            coverage_data
            .groupby("country")[coverage_column]
            .shift()
        )

        # Identify changes in coverage

        coverage_data["coverage_change"] = (
            coverage_data["previous_coverage"].notna()
            & coverage_data[coverage_column].ne(
                coverage_data["previous_coverage"]
            )
        )

        # ====================================================
        # STEP 3: CLASSIFY EACH COUNTRY
        # ====================================================

        for country, country_data in coverage_data.groupby("country"):

            first_coverage = country_data[coverage_column].iloc[0]

            transitions = country_data.loc[
                country_data["coverage_change"]
            ]

            number_transitions = len(transitions)

            if number_transitions == 0:

                if first_coverage == 0:
                    pattern = "Central Throughout"

                else:
                    pattern = "General Throughout"

                transition_year = pd.NA

            elif (
                number_transitions == 1
                and first_coverage == 0
                and transitions[coverage_column].iloc[0] == 1
            ):

                pattern = "Central to General"

                transition_year = int(
                    transitions["year"].iloc[0]
                )

            else:

                raise ValueError(
                    f"Unexpected coverage transition for {country} "
                    f"in {coverage_column}"
                )

            # ====================================================
            # STEP 4: IDENTIFY HISTORICAL COVERAGE PERIODS
            # ====================================================

            central_years = country_data.loc[
                country_data[coverage_column] == 0,
                "year"
            ]

            general_years = country_data.loc[
                country_data[coverage_column] == 1,
                "year"
            ]

            central_period = (
                f"{central_years.min()} to {central_years.max()}"
                if not central_years.empty
                else pd.NA
            )

            general_period = (
                f"{general_years.min()} to {general_years.max()}"
                if not general_years.empty
                else pd.NA
            )

            coverage_results.append({
                "Country": country,
                "Coverage Type": coverage.capitalize(),
                "Coverage Pattern": pattern,
                "Central Period": central_period,
                "General Period": general_period,
                "Transition Year": transition_year
            })

    # ========================================================
    # STEP 5: COMBINE RESULTS
    # ========================================================

    combined_summary = pd.DataFrame(coverage_results)

    # ========================================================
    # STEP 6A: RETURN COUNTRY REPORT
    # ========================================================

    if by_country:

        combined_summary["Transition Year"] = (
            combined_summary["Transition Year"].astype("Int64")
        )

        return (
            combined_summary
            .set_index(["Country", "Coverage Type"])
            .sort_index()
        )

    # ========================================================
    # STEP 6B: RETURN AGGREGATE REPORT
    # ========================================================

    pattern_order = [
        "Central Throughout",
        "General Throughout",
        "Central to General"
    ]

    summary = (
        combined_summary
        .groupby(["Coverage Pattern", "Coverage Type"])
        .size()
        .unstack(fill_value=0)
        .reindex(pattern_order, fill_value=0)
    )

    summary.loc["Total Countries"] = summary.sum()

    summary.index.name = "Coverage Pattern"

    return summary