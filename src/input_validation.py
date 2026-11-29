
def validate_top_n(top_n):
    """
    Validate the number of ranking positions requested.

    Parameters
    ----------
    top_n : int
        Number of ranking positions to return.

    Raises
    ------
    ValueError
        If top_n is not a positive integer.
    """

    if (
        not isinstance(top_n, int)
        or isinstance(top_n, bool)
        or top_n < 1
    ):
        raise ValueError(
            "top_n must be a positive integer."
        )


from src.data_availability import ECONOMIC_INDICATORS


def validate_indicators(
    indicators,
    data=None,
    default_indicators=None
):
    """
    Validate and normalise a selection of economic indicators.

    Parameters
    ----------
    indicators : str, list, tuple, or None
        Economic indicators requested by the user.

        None selects the default indicators.

    data : pd.DataFrame or None, default None
        Optional dataset used to check whether the selected
        indicator columns exist.

    default_indicators : list or None, default None
        Indicators selected when indicators is None.

        If not provided, all recognised economic indicators
        present in the dataset are selected when data is given.

        Otherwise, all recognised economic indicators are selected.

    Returns
    -------
    list of str
        Validated economic indicator codes.

    Raises
    ------
    TypeError
        If indicators has an unsupported type.

    ValueError
        If the selection is empty, contains duplicates,
        includes unsupported indicators, or references
        columns absent from the dataset.
    """

    # Step 1: Normalise the input

    if indicators is None:

        if default_indicators is not None:
            indicators = list(default_indicators)

        elif data is not None:
            indicators = [
                indicator
                for indicator in ECONOMIC_INDICATORS
                if indicator in data.columns
            ]

        else:
            indicators = list(ECONOMIC_INDICATORS)

    elif isinstance(indicators, str):
        indicators = [indicators]

    elif isinstance(indicators, (list, tuple)):
        indicators = list(indicators)

    else:
        raise TypeError(
            "Indicators must be a string, list, tuple, or None."
        )

    # Step 2: Reject empty selections

    if not indicators:
        raise ValueError(
            "At least one indicator is required."
        )

    # Step 3: Reject duplicate indicators

    if len(indicators) != len(set(indicators)):
        raise ValueError(
            "Indicators must not contain duplicates."
        )

    # Step 4: Validate recognised indicators

    invalid_indicators = [
        indicator
        for indicator in indicators
        if indicator not in ECONOMIC_INDICATORS
    ]

    if invalid_indicators:
        raise ValueError(
            f"Invalid economic indicators: {invalid_indicators}"
        )

    # Step 5: Check indicator columns when data is supplied

    if data is not None:

        missing_indicators = [
            indicator
            for indicator in indicators
            if indicator not in data.columns
        ]

        if missing_indicators:
            raise ValueError(
                f"Columns not found in the dataset: {missing_indicators}"
            )

    return indicators