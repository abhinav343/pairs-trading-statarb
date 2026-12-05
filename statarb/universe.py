"""Trading universe: large-cap US stocks grouped by GICS-style sector.

Pairs are only formed within a sector, which keeps the candidate set economically motivated and limits
the multiple-testing burden. Note: these are today's constituents, so the sample has survivorship bias
(companies that failed or were acquired between 2010 and 2025 are missing); see the README.
"""
SECTORS = {
    "Banks": ["JPM", "BAC", "C", "WFC", "USB", "PNC", "GS", "MS", "TFC", "STT"],
    "Energy": ["XOM", "CVX", "COP", "EOG", "OXY", "SLB", "HAL", "VLO", "MPC", "PSX"],
    "Staples": ["KO", "PEP", "PG", "CL", "KMB", "GIS", "MDLZ", "HSY", "CPB", "SJM"],
    "Utilities": ["DUK", "SO", "D", "AEP", "EXC", "XEL", "ED", "PEG", "WEC", "ES"],
    "Semis": ["INTC", "AMD", "NVDA", "TXN", "QCOM", "ADI", "MU", "AMAT", "LRCX", "KLAC"],
}
BENCHMARK = "SPY"
START, END = "2010-01-01", "2025-12-31"


def all_tickers() -> list[str]:
    return sorted({t for v in SECTORS.values() for t in v} | {BENCHMARK})


def sector_of() -> dict[str, str]:
    return {t: s for s, ts in SECTORS.items() for t in ts}
