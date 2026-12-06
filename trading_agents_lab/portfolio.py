"""Paper portfolio accounting. No real money, no broker, ever.

The portfolio holds cash and fractional shares (fractional, so the
accounting is exact and does not depend on lot sizes). Trades execute
at a price the caller supplies; the evaluation supplies the next
trading day's close for committee and rule trades, so a decision made
at close t is never filled at close t.
"""

from __future__ import annotations


class PaperPortfolio:
    def __init__(self, initial_capital: float):
        self.cash = float(initial_capital)
        self.initial_capital = float(initial_capital)
        self.positions: dict[str, float] = {}   # symbol -> shares
        self.entry_price: dict[str, float] = {}  # symbol -> weighted entry
        self.trades: list[dict] = []

    def equity(self, prices: dict[str, float]) -> float:
        total = self.cash
        for symbol, shares in self.positions.items():
            total += shares * prices[symbol]
        return total

    def position_value(self, symbol: str, price: float) -> float:
        return self.positions.get(symbol, 0.0) * price

    def buy_to_fraction(self, symbol: str, price: float,
                        target_fraction: float, equity: float,
                        date: str, reason: str) -> dict | None:
        """Buy (only ever up) until the position is target_fraction of equity."""
        target_value = target_fraction * equity
        current_value = self.position_value(symbol, price)
        spend = target_value - current_value
        if spend <= 0 or spend > self.cash + 1e-9 or price <= 0:
            return None
        spend = min(spend, self.cash)
        shares = spend / price
        prev_shares = self.positions.get(symbol, 0.0)
        prev_value = prev_shares * price
        self.positions[symbol] = prev_shares + shares
        self.entry_price[symbol] = (
            (prev_value + spend) / self.positions[symbol])
        self.cash -= spend
        trade = {"date": date, "symbol": symbol, "side": "BUY",
                 "shares": shares, "price": price, "value": spend,
                 "reason": reason}
        self.trades.append(trade)
        return trade

    def sell_all(self, symbol: str, price: float, date: str,
                 reason: str) -> dict | None:
        shares = self.positions.get(symbol, 0.0)
        if shares <= 0:
            return None
        value = shares * price
        self.cash += value
        del self.positions[symbol]
        self.entry_price.pop(symbol, None)
        trade = {"date": date, "symbol": symbol, "side": "SELL",
                 "shares": shares, "price": price, "value": value,
                 "reason": reason}
        self.trades.append(trade)
        return trade


def max_drawdown_of_equity(equity_curve: list[float]) -> float:
    """Worst peak-to-trough decline of an equity curve (<= 0)."""
    peak = None
    worst = 0.0
    for value in equity_curve:
        if peak is None or value > peak:
            peak = value
        if peak:
            dd = value / peak - 1.0
            if dd < worst:
                worst = dd
    return worst
