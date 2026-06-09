"""Data preparation pipeline (spec §5.2 src/data/ + §16.3 V3 universe)."""
from .fetch_prices import fetch_prices, fetch_market_index
from .fetch_news import (
    fetch_announcements_cninfo, fetch_news_cls, fetch_news_em, merge_sources,
)
from .load_public_news import load_astock, load_fnspid, load_generic
from .build_price_features import build_price_features
from .build_targets import build_targets
from .align_events_to_prices import align_events_to_prices
from .build_samples import build_samples
from .split_dataset import time_based_split
from .trading_calendar import (
    CalendarConfig,
    InstrumentCalendarIndex,
    TradingCalendar,
    build_calendar_from_frames,
    rolling_session_windows,
)
from .universe import (
    UniverseRow, get_cap, load_universe, name_map, sector_caps, sector_map,
)

__all__ = [
    "fetch_prices", "fetch_market_index",
    "fetch_announcements_cninfo", "fetch_news_em", "fetch_news_cls",
    "merge_sources",
    "load_fnspid", "load_astock", "load_generic",
    "build_price_features", "build_targets", "align_events_to_prices",
    "build_samples", "time_based_split",
    "CalendarConfig", "TradingCalendar", "InstrumentCalendarIndex",
    "build_calendar_from_frames", "rolling_session_windows",
    "UniverseRow", "load_universe", "sector_map", "name_map",
    "sector_caps", "get_cap",
]
