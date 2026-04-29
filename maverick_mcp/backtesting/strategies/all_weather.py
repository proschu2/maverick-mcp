"""All-Weather Portfolio Strategy with 200-day SMA trend filter and SGOV substitution.

Implements a Dalio-inspired multi-asset portfolio strategy:
- Fixed allocation across 8 ETF categories
- 200-day SMA trend filter for each ETF
- ETFs below 200 SMA are replaced with SGOV (short-term treasury)
- Monthly rebalancing with integer shares only

This is a multi-asset portfolio rotation strategy, NOT a single-asset signal
generator. Use the dedicated ``run_all_weather_backtest`` MCP tool to execute.
"""

import logging
from datetime import datetime, timedelta
from typing import Any

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


class AllWeatherStrategy:
    """All-Weather portfolio strategy with SMA trend filter and cash substitution."""

    # Default ETF universe from Momentum Rider configuration
    DEFAULT_UNIVERSE = {
        "VTI": {
            "name": "Vanguard Total Stock Market",
            "target_weight": 10,
            "category": "equity",
        },
        "VEA": {
            "name": "Vanguard FTSE Developed Markets",
            "target_weight": 10,
            "category": "equity",
        },
        "VWO": {
            "name": "Vanguard FTSE Emerging Markets",
            "target_weight": 5,
            "category": "equity",
        },
        "IEF": {
            "name": "iShares 7-10 Year Treasury",
            "target_weight": 40,
            "category": "fixed_income",
        },
        "TIP": {
            "name": "iShares TIPS Bond",
            "target_weight": 7.5,
            "category": "inflation",
        },
        "IGLB": {
            "name": "iShares Global Inflation Linked Bond",
            "target_weight": 7.5,
            "category": "inflation",
        },
        "PDBC": {
            "name": "Invesco Diversified Commodity",
            "target_weight": 10,
            "category": "commodity",
        },
        "GLDM": {
            "name": "SPDR Gold MiniShares",
            "target_weight": 10,
            "category": "gold",
        },
    }

    # US-listed alternatives for ETFs that trade on non-US exchanges
    TICKER_FALLBACKS = {
        "IGIL.L": "IGLB",
    }

    CASH_ETF = "SGOV"
    SMA_PERIOD = 200

    def __init__(
        self,
        universe: dict[str, dict] | None = None,
        cash_etf: str | None = None,
        sma_period: int | None = None,
    ):
        """Initialize the All-Weather strategy.

        Args:
            universe: ETF universe dict with target weights. Defaults to Dalio-inspired allocation.
            cash_etf: Cash substitute ETF ticker. Defaults to SGOV.
            sma_period: SMA period for trend filter. Defaults to 200 days.
        """
        self.universe = universe or self.DEFAULT_UNIVERSE
        self.cash_etf = cash_etf or self.CASH_ETF
        self.sma_period = sma_period or self.SMA_PERIOD

    async def backtest(
        self,
        initial_capital: float = 100000,
        start_date: str | None = None,
        end_date: str | None = None,
        engine=None,
    ) -> dict[str, Any]:
        """Run the All-Weather backtest simulation.

        Monthly rebalancing logic:
        1. On each month-end, check if each ETF price is above its 200-day SMA.
        2. If above SMA: allocate target weight to the ETF.
        3. If below SMA: allocate target weight to SGOV instead.
        4. Rebalance to integer shares only (no fractional).

        Args:
            initial_capital: Starting portfolio value.
            start_date: Backtest start date (YYYY-MM-DD). Defaults to 3 years ago.
            end_date: Backtest end date (YYYY-MM-DD). Defaults to today.
            engine: VectorBTEngine instance for data fetching.

        Returns:
            Comprehensive backtest results with metrics, trades, and SMA status.
        """
        # --- Date defaults ---
        if not end_date:
            end_date = datetime.now().strftime("%Y-%m-%d")
        if not start_date:
            start_date = (datetime.now() - timedelta(days=365 * 3)).strftime("%Y-%m-%d")

        # Warmup: need sma_period trading days (~1.5x calendar days)
        warmup_start = (
            datetime.strptime(start_date, "%Y-%m-%d")
            - timedelta(days=int(self.sma_period * 1.5))
        ).strftime("%Y-%m-%d")

        # --- Engine ---
        if engine is None:
            from maverick_mcp.backtesting.vectorbt_engine import VectorBTEngine

            engine = VectorBTEngine()

        # === STEP 1: Fetch data for all ETFs + SGOV ===
        all_symbols = list(self.universe.keys()) + [self.cash_etf]
        symbol_map: dict[str, str] = {}  # canonical_name -> fetched_ticker
        data: dict[str, pd.DataFrame] = {}
        fetch_errors: dict[str, str] = {}

        for symbol in all_symbols:
            try:
                df = await engine.get_historical_data(symbol, warmup_start, end_date)
                if df is not None and not df.empty:
                    data[symbol] = df
                    symbol_map[symbol] = symbol
                elif symbol in self.TICKER_FALLBACKS:
                    fallback = self.TICKER_FALLBACKS[symbol]
                    logger.info(f"Falling back {symbol} -> {fallback}")
                    df = await engine.get_historical_data(
                        fallback, warmup_start, end_date
                    )
                    if df is not None and not df.empty:
                        data[symbol] = df
                        symbol_map[symbol] = fallback
                        fetch_errors[symbol] = f"Used fallback {fallback}"
                    else:
                        fetch_errors[symbol] = f"Fallback {fallback} also unavailable"
                else:
                    fetch_errors[symbol] = "Empty data returned"
            except Exception as e:
                fetch_errors[symbol] = str(e)
                logger.warning(f"Failed to fetch {symbol}: {e}")

        # Normalize timestamps to tz-naive dates for cross-exchange compatibility
        for symbol in data:
            data[symbol].index = data[symbol].index.tz_localize(None)

        if self.cash_etf not in data:
            return {
                "error": f"Cash ETF {self.cash_etf} data unavailable",
                "fetch_errors": fetch_errors,
            }

        available_etfs = [s for s in self.universe if s in data]
        if len(available_etfs) < 3:
            return {
                "error": "Too few ETFs with data available",
                "available": available_etfs,
                "fetch_errors": fetch_errors,
            }

        logger.info(
            f"All-Weather: {len(available_etfs)}/{len(self.universe)} ETFs fetched"
        )

        # === STEP 2: Compute rolling SMA ===
        sma_data: dict[str, pd.Series] = {}
        for symbol in available_etfs:
            sma_data[symbol] = (
                data[symbol]["close"].rolling(window=self.sma_period).mean()
            )

        # Build date-indexed price lookups for cross-exchange compatibility.
        # Timestamps from different exchanges may not match exactly,
        # so we map each symbol's data by date (not timestamp).
        price_by_date: dict[str, dict[pd.Timestamp, float]] = {}
        sma_by_date: dict[str, dict[pd.Timestamp, float]] = {}
        for symbol in available_etfs + [self.cash_etf]:
            if symbol not in data:
                continue
            date_index = data[symbol].index.normalize()
            price_by_date[symbol] = dict(zip(date_index, data[symbol]["close"].values))
            if symbol in sma_data:
                sma_by_date[symbol] = dict(zip(date_index, sma_data[symbol].values))

        # === STEP 3: Get backtest date range ===
        start_ts = pd.Timestamp(start_date)
        end_ts = pd.Timestamp(end_date)

        base_dates = data[self.cash_etf].index
        mask = (base_dates >= start_ts) & (base_dates <= end_ts)
        backtest_dates = base_dates[mask]

        if len(backtest_dates) < 30:
            return {"error": f"Insufficient backtest dates: {len(backtest_dates)}"}

        # === STEP 4: Identify month-end rebalancing dates ===
        month_groups: dict[tuple[int, int], pd.Timestamp] = {}
        for d in backtest_dates:
            key = (d.year, d.month)
            month_groups[key] = d  # last date per month wins
        month_end_dates = sorted(month_groups.values())
        month_end_set = set(month_end_dates)

        # === STEP 5: Simulate monthly rebalancing ===
        holdings: dict[str, int] = {}  # symbol -> integer shares
        cash = float(initial_capital)
        portfolio_values: list[dict[str, Any]] = []
        all_trades: list[dict[str, Any]] = []
        rebalancing_log: list[dict[str, Any]] = []

        for date in backtest_dates:
            date_key = date.normalize()

            # Get prices for all available symbols on this date
            prices: dict[str, float] = {}
            for symbol in available_etfs + [self.cash_etf]:
                if symbol in price_by_date and date_key in price_by_date[symbol]:
                    prices[symbol] = price_by_date[symbol][date_key]

            if self.cash_etf not in prices:
                continue  # skip days where cash ETF has no price

            # --- Rebalance on month-end ---
            if date in month_end_set:
                # Check SMA status for each ETF
                above_sma: dict[str, bool] = {}
                for symbol in available_etfs:
                    price = prices.get(symbol)
                    if (
                        symbol in sma_by_date
                        and date_key in sma_by_date[symbol]
                        and price
                    ):
                        sma_val = sma_by_date[symbol][date_key]
                        is_valid = sma_val is not None and not pd.isna(sma_val)
                        above_sma[symbol] = is_valid and price > float(sma_val)
                    else:
                        above_sma[symbol] = False  # no data -> defensive

                # Build target allocation
                target_alloc: dict[str, float] = {}
                for symbol in available_etfs:
                    weight = self.universe[symbol]["target_weight"]
                    if above_sma.get(symbol, False):
                        target_alloc[symbol] = target_alloc.get(symbol, 0) + weight
                    else:
                        target_alloc[self.cash_etf] = (
                            target_alloc.get(self.cash_etf, 0) + weight
                        )

                # Current portfolio value (before rebalancing)
                total_value = cash
                for sym, shares in holdings.items():
                    if sym in prices:
                        total_value += shares * prices[sym]

                # Calculate new integer-share holdings
                new_holdings: dict[str, int] = {}
                for sym, weight in target_alloc.items():
                    price = prices.get(sym)
                    if price and price > 0:
                        shares = int(total_value * (weight / 100) / price)  # floor
                        if shares > 0:
                            new_holdings[sym] = shares

                # Remaining cash
                used_cash = sum(
                    shares * prices[sym]
                    for sym, shares in new_holdings.items()
                    if sym in prices
                )
                cash = total_value - used_cash

                # Record trades (diff from previous holdings)
                all_syms = set(list(new_holdings.keys()) + list(holdings.keys()))
                for sym in all_syms:
                    old_shares = holdings.get(sym, 0)
                    new_shares = new_holdings.get(sym, 0)
                    if old_shares != new_shares and sym in prices:
                        diff = new_shares - old_shares
                        action = "buy" if diff > 0 else "sell"
                        reason = "rebalance"
                        if sym in above_sma:
                            reason = (
                                "above_sma" if above_sma[sym] else "below_sma_switch"
                            )
                        all_trades.append(
                            {
                                "date": str(date)[:10],
                                "symbol": sym,
                                "action": action,
                                "shares": abs(diff),
                                "price": round(prices[sym], 2),
                                "value": round(abs(diff) * prices[sym], 2),
                                "reason": reason,
                            }
                        )

                # Log rebalancing event
                rebalancing_log.append(
                    {
                        "date": str(date)[:10],
                        "above_sma": {
                            s: above_sma.get(s, False) for s in available_etfs
                        },
                        "target_allocation": {
                            k: round(v, 1) for k, v in target_alloc.items()
                        },
                        "total_value": round(total_value, 2),
                        "sgov_allocation_pct": round(
                            target_alloc.get(self.cash_etf, 0), 1
                        ),
                    }
                )

                holdings = new_holdings

            # Daily portfolio value
            day_value = cash
            for sym, shares in holdings.items():
                if sym in prices:
                    day_value += shares * prices[sym]

            portfolio_values.append(
                {"date": str(date)[:10], "value": round(day_value, 2)}
            )

        if len(portfolio_values) < 2:
            return {"error": "Insufficient portfolio data generated"}

        # === STEP 6: Calculate performance metrics ===
        values = pd.Series({pv["date"]: pv["value"] for pv in portfolio_values})
        returns = values.pct_change().dropna()

        total_return = (values.iloc[-1] / values.iloc[0]) - 1
        n_days = len(values)
        n_years = n_days / 252
        annual_return = (
            (1 + total_return) ** (1 / max(n_years, 0.01)) - 1 if n_years > 0 else 0
        )

        # Max drawdown
        running_max = values.cummax()
        drawdown = (values - running_max) / running_max
        max_drawdown = float(drawdown.min())

        # Sharpe ratio (annualized)
        sharpe = 0.0
        if len(returns) > 1 and returns.std() > 0:
            sharpe = float((returns.mean() / returns.std()) * (252**0.5))

        # Sortino ratio
        sortino = 0.0
        downside = returns[returns < 0]
        if len(downside) > 1 and downside.std() > 0:
            sortino = float((returns.mean() / downside.std()) * (252**0.5))

        # Monthly returns
        monthly_vals: dict[str, float] = {}
        for pv in portfolio_values:
            d = pv["date"][:7]  # YYYY-MM
            monthly_vals[d] = pv["value"]
        monthly_series = pd.Series(monthly_vals)
        monthly_returns = monthly_series.pct_change().dropna()

        # === STEP 7: Current SMA status (last date in backtest) ===
        last_date = backtest_dates[-1]
        last_date_key = last_date.normalize()
        current_sma_status: dict[str, dict[str, Any]] = {}
        for symbol in available_etfs:
            price = (
                price_by_date[symbol].get(last_date_key)
                if symbol in price_by_date
                else None
            )
            sma_val = (
                sma_by_date[symbol].get(last_date_key)
                if symbol in sma_by_date
                else None
            )

            if price and sma_val and not pd.isna(sma_val):
                is_above = price > float(sma_val)
                current_sma_status[symbol] = {
                    "price": round(price, 2),
                    "sma_200": round(sma_val, 2),
                    "above_sma": is_above,
                    "target_weight": self.universe[symbol]["target_weight"],
                    "recommendation": f"HOLD {symbol}"
                    if is_above
                    else f"SWITCH TO {self.cash_etf}",
                }
            else:
                current_sma_status[symbol] = {
                    "price": round(price, 2) if price else None,
                    "sma_200": None,
                    "above_sma": False,
                    "target_weight": self.universe[symbol]["target_weight"],
                    "recommendation": f"SWITCH TO {self.cash_etf} (no SMA data)",
                }

        return {
            "strategy": "all_weather",
            "description": "Dalio-inspired All-Weather with 200-day SMA trend filter and SGOV substitution",
            "backtest_period": f"{start_date} to {end_date}",
            "initial_capital": initial_capital,
            "final_value": round(float(values.iloc[-1]), 2),
            "total_return": round(float(total_return), 4),
            "annual_return": round(float(annual_return), 4),
            "max_drawdown": round(max_drawdown, 4),
            "sharpe_ratio": round(sharpe, 4),
            "sortino_ratio": round(sortino, 4),
            "total_trades": len(all_trades),
            "winning_months": int((monthly_returns > 0).sum()),
            "losing_months": int((monthly_returns < 0).sum()),
            "total_months": len(monthly_returns),
            "avg_monthly_return": round(float(monthly_returns.mean()), 4)
            if len(monthly_returns) > 0
            else 0,
            "current_sma_status": current_sma_status,
            "available_etfs": available_etfs,
            "skipped_etfs": {
                s: fetch_errors.get(s, "unknown")
                for s in self.universe
                if s not in available_etfs
            },
            "etf_universe": {
                sym: info["target_weight"] for sym, info in self.universe.items()
            },
            "cash_etf": self.cash_etf,
            "sma_period": self.sma_period,
            "rebalancing_history": rebalancing_log[-12:],  # last 12 months
            "recent_trades": all_trades[-30:],  # last 30 trades
            "portfolio_value_sample": {
                str(k): round(float(v), 2) for k, v in list(values.items())[-126:]
            },  # last ~6 months
        }
