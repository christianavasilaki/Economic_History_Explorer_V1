import pytest

from src.input_validation import validate_top_n


@pytest.mark.parametrize("top_n", [1, 5, 10, 100])
def test_validate_top_n_valid(top_n):
    """Verify that positive integers are accepted."""

    validate_top_n(top_n)


@pytest.mark.parametrize("top_n", [0, -1, 2.5, True, None, "5"])
def test_validate_top_n_invalid(top_n):
    """Verify that invalid ranking sizes are rejected."""

    with pytest.raises(
        ValueError,
        match="top_n must be a positive integer"
    ):
        validate_top_n(top_n)