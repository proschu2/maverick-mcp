"""Unit tests for the get_sma_analysis tool.

Tests the SMA analysis tool from maverick_mcp.api.routers.technical
including valid data, invalid tickers, insufficient data, validation
errors, custom periods, and response shape verification.
"""

from __future__ import annotations

import math
from unittest.mock import AsyncMock, MagicMock, patch

import numpy as np
import pandas as pd
import pytest

from maverick_mcp.api.routers.technical import get_sma_analysis


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_price_df(n: int = 300, close_base: float = 150.0) -> pd.DataFrame:
    """Build a realistic OHLCV DataFrame with enough rows for SMA calculations."""
    rng = np.random.default_rng(42)
    closes = close_base + np.cumsum(rng.normal(0, 0.5, n))
    idx = pd.date_range("2024-01-01", periods=n, freq="D")
    return pd.DataFrame(
        {
            "open": closes + rng.normal(0, 0.3, n),
            "high": closes + abs(rng.normal(0.3, 0.2, n)),
            "low": closes - abs(rng.normal(0.3, 0.2, n)),
            "close": closes,
            "volume": rng.integers(1_000_000, 10_000_000, n),
        },
        index=idx,
    )


def _make_short_df(n: int = 10, close_base: float = 100.0) -> pd.DataFrame:
    """Build a DataFrame with very few rows (insufficient for long SMA)."""
    rng = np.random.default_rng(7)
    closes = close_base + rng.normal(0, 0.1, n)
    idx = pd.date_range("2024-06-01", periods=n, freq="D")
    return pd.DataFrame(
        {"close": closes, "volume": rng.integers(1_000_000, 5_000_000, n)},
        index=idx,
    )


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def valid_df():
    """300-row DataFrame — enough for SMA 200."""
    return _make_price_df(300)


@pytest.fixture
def short_df():
    """10-row DataFrame — insufficient for SMA 200."""
    return _make_short_df(10)


# ---------------------------------------------------------------------------
# Tests: Valid ticker with sufficient data
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_valid_ticker_returns_sma_value(valid_df):
    """Verify that a valid ticker with enough data returns a float SMA value and status='success'."""
    with (
        patch(
            "maverick_mcp.api.routers.technical.get_stock_dataframe_async",
            new_callable=AsyncMock,
            return_value=valid_df,
        ),
        patch(
            "maverick_mcp.api.routers.technical.PerformanceMonitor",
        ),
    ):
        result = await get_sma_analysis("AAPL", period=50)

    assert isinstance(result, dict)
    assert result["status"] == "success"
    assert result["ticker"] == "AAPL"
    assert result["period"] == 50
    assert isinstance(result["sma_value"], float)
    assert not math.isnan(result["sma_value"])
    assert isinstance(result["current_price"], float)
    assert isinstance(result["last_data_date"], str)


# ---------------------------------------------------------------------------
# Tests: Invalid ticker
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_invalid_ticker_returns_error():
    """Verify that an invalid/unfetchable ticker returns status='error'."""
    with (
        patch(
            "maverick_mcp.api.routers.technical.get_stock_dataframe_async",
            new_callable=AsyncMock,
            return_value=None,
        ),
        patch(
            "maverick_mcp.api.routers.technical.PerformanceMonitor",
        ),
    ):
        result = await get_sma_analysis("INVALIDTICKER", period=50)

    assert isinstance(result, dict)
    assert result["status"] == "error"
    assert "error" in result


@pytest.mark.asyncio
async def test_empty_dataframe_returns_error():
    """Verify that an empty DataFrame returns status='error'."""
    empty_df = pd.DataFrame()

    with (
        patch(
            "maverick_mcp.api.routers.technical.get_stock_dataframe_async",
            new_callable=AsyncMock,
            return_value=empty_df,
        ),
        patch(
            "maverick_mcp.api.routers.technical.PerformanceMonitor",
        ),
    ):
        result = await get_sma_analysis("BADTICKER", period=50)

    assert result["status"] == "error"
    assert "error" in result


# ---------------------------------------------------------------------------
# Tests: Insufficient data
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_insufficient_data_returns_none_sma(short_df):
    """Verify that insufficient data for the requested period returns sma_value=None and status='insufficient_data'."""
    with (
        patch(
            "maverick_mcp.api.routers.technical.get_stock_dataframe_async",
            new_callable=AsyncMock,
            return_value=short_df,
        ),
        patch(
            "maverick_mcp.api.routers.technical.PerformanceMonitor",
        ),
    ):
        result = await get_sma_analysis("AAPL", period=200)

    assert isinstance(result, dict)
    assert result["status"] == "insufficient_data"
    assert result["sma_value"] is None
    assert result["ticker"] == "AAPL"
    assert result["period"] == 200
    assert isinstance(result["current_price"], float)
    assert "last_data_date" in result


# ---------------------------------------------------------------------------
# Tests: Validation error for invalid period
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_period_exceeds_max_returns_error():
    """Verify that period > 500 triggers a validation error from SMAAnalysisRequest."""
    with (
        patch(
            "maverick_mcp.api.routers.technical.get_stock_dataframe_async",
            new_callable=AsyncMock,
        ),
        patch(
            "maverick_mcp.api.routers.technical.PerformanceMonitor",
        ),
    ):
        result = await get_sma_analysis("AAPL", period=501)

    assert isinstance(result, dict)
    assert result["status"] == "error"
    assert "error" in result


@pytest.mark.asyncio
async def test_period_zero_returns_error():
    """Verify that period=0 triggers a validation error."""
    with (
        patch(
            "maverick_mcp.api.routers.technical.get_stock_dataframe_async",
            new_callable=AsyncMock,
        ),
        patch(
            "maverick_mcp.api.routers.technical.PerformanceMonitor",
        ),
    ):
        result = await get_sma_analysis("AAPL", period=0)

    assert result["status"] == "error"


# ---------------------------------------------------------------------------
# Tests: Custom period calls calculate_sma
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_custom_period_calls_calculate_sma(valid_df):
    """Verify that a non-standard period (e.g. 30) calls calculate_sma when the column doesn't preexist."""
    with (
        patch(
            "maverick_mcp.api.routers.technical.get_stock_dataframe_async",
            new_callable=AsyncMock,
            return_value=valid_df,
        ),
        patch(
            "maverick_mcp.core.technical_analysis.calculate_sma",
            return_value=valid_df["close"].rolling(30).mean(),
        ) as mock_calc,
        patch(
            "maverick_mcp.api.routers.technical.PerformanceMonitor",
        ),
    ):
        result = await get_sma_analysis("MSFT", period=30)

    # calculate_sma should have been called since "sma_30" is not in the default columns
    mock_calc.assert_called_once()
    assert mock_calc.call_args[0][1] == 30  # period
    assert result["status"] == "success"


# ---------------------------------------------------------------------------
# Tests: Response shape and types
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_success_response_shape(valid_df):
    """Verify the success response dict contains all expected keys with correct types."""
    with (
        patch(
            "maverick_mcp.api.routers.technical.get_stock_dataframe_async",
            new_callable=AsyncMock,
            return_value=valid_df,
        ),
        patch(
            "maverick_mcp.api.routers.technical.PerformanceMonitor",
        ),
    ):
        result = await get_sma_analysis("GOOGL", period=50)

    expected_keys = {
        "ticker",
        "period",
        "sma_value",
        "current_price",
        "status",
        "last_data_date",
    }
    assert set(result.keys()) == expected_keys

    assert isinstance(result["ticker"], str)
    assert isinstance(result["period"], int)
    assert isinstance(result["sma_value"], float)
    assert isinstance(result["current_price"], float)
    assert isinstance(result["status"], str)
    assert isinstance(result["last_data_date"], str)


@pytest.mark.asyncio
async def test_insufficient_response_shape(short_df):
    """Verify the insufficient_data response dict contains all expected keys."""
    with (
        patch(
            "maverick_mcp.api.routers.technical.get_stock_dataframe_async",
            new_callable=AsyncMock,
            return_value=short_df,
        ),
        patch(
            "maverick_mcp.api.routers.technical.PerformanceMonitor",
        ),
    ):
        result = await get_sma_analysis("TSLA", period=200)

    expected_keys = {
        "ticker",
        "period",
        "sma_value",
        "current_price",
        "status",
        "last_data_date",
    }
    assert set(result.keys()) == expected_keys
    assert result["sma_value"] is None


@pytest.mark.asyncio
async def test_error_response_shape():
    """Verify the error response dict has status='error' and an 'error' key."""
    with (
        patch(
            "maverick_mcp.api.routers.technical.get_stock_dataframe_async",
            new_callable=AsyncMock,
            return_value=None,
        ),
        patch(
            "maverick_mcp.api.routers.technical.PerformanceMonitor",
        ),
    ):
        result = await get_sma_analysis("ZZZZZ")

    assert isinstance(result, dict)
    assert result["status"] == "error"
    assert "error" in result
    assert isinstance(result["error"], str)


# ---------------------------------------------------------------------------
# Tests: Default parameters
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_default_period_is_200(valid_df):
    """Verify that the default period is 200 when not specified."""
    with (
        patch(
            "maverick_mcp.api.routers.technical.get_stock_dataframe_async",
            new_callable=AsyncMock,
            return_value=valid_df,
        ),
        patch(
            "maverick_mcp.api.routers.technical.PerformanceMonitor",
        ),
    ):
        result = await get_sma_analysis("AAPL")

    assert result["period"] == 200
