import pandas as pd
from src.data_availability import ECONOMIC_INDICATORS

def standardize_country_names(df):
    """
    Standardize country names using ISO country codes.

    Correct known naming inconsistencies while preserving
    the original DataFrame and all other country names.

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame containing 'country' and 'isocode' columns.

    Returns
    -------
    pd.DataFrame
        A copy of the DataFrame with standardized country names.
    """
    df_clean = df.copy()

    # Map ISO codes to consistent country names
    country_names = {
        "BHS": "The Bahamas",
        "COG": "Republic of Congo"
    }

    df_clean["country"] = (
        df_clean["isocode"]
        .map(country_names)
        .fillna(df_clean["country"])
    )

    return df_clean


def remove_leading_missing_years(data):
    """
    Remove observations preceding each country's first available
    economic indicator.

    Parameters
    ----------
    data : pd.DataFrame
        Input dataset containing country, year, and economic
        indicator columns.

    Returns
    -------
    pd.DataFrame
        A copy of the dataset with leading empty observations
        removed separately for each country.

        Observations from the first available economic indicator
        onwards are preserved, including missing observations.

    Notes
    -----
    A country's first available year is defined as the earliest
    year containing at least one nonmissing economic indicator.

    Government coverage columns are not considered economic
    observations.

    Countries without any available economic observations
    are excluded from the resulting dataset.

    The original DataFrame is not modified.
    """

    # Step 1: Identify available economic indicators
    indicators = [
        indicator
        for indicator in ECONOMIC_INDICATORS
        if indicator in data.columns
    ]

    # Step 2: Identify observations with economic data
    has_data = data[indicators].notna().any(axis=1)

    # Step 3: Find each country's first available year
    first_available_year = (
        data.loc[has_data]
        .groupby("country")["year"]
        .min()
    )

    # Step 4: Associate each observation with its country's start
    country_start = data["country"].map(first_available_year)

    # Step 5: Remove observations before the first available year
    cleaned_data = data.loc[
        data["year"] >= country_start
    ].copy()

    # Step 6: Return the cleaned dataset
    return cleaned_data.reset_index(drop=True)