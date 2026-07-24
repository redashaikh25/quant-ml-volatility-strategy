import yfinance as yf

def loadData(start_date):
    """
    Download SPY and VIX data from Yahoo Finance and
    return a single DataFrame with VIX aligned to SPY dates.
    """

    # Download SPY
    spy = yf.download(
        "SPY",
        start=start_date,
        auto_adjust=True
    )

    # Download VIX
    vix = yf.download(
        "^VIX",
        start=start_date,
        auto_adjust=True
    )

    # Flatten columns if needed
    if spy.columns.nlevels > 1:
        spy.columns = spy.columns.get_level_values(0)

    if vix.columns.nlevels > 1:
        vix.columns = vix.columns.get_level_values(0)

    # Add VIX to SPY dataframe
    spy["VIX"] = vix["Close"]

    # Keep only dates where both exist
    spy = spy.dropna()

    return spy