"""
Page shares and recent-window rates, added to the features of utils.make_rate_features.

Used by 04_trend (where each one is tested) and by 05_final (the final
features: ACTIVITY_COLS + the shrunk page shares SHARE_COLS). Like utils.py,
every function only uses the events before the cutoff it is given.
"""
import pandas as pd

from utils import PAGES


def page_name(page):
    """Column-friendly name of a page, e.g. "Thumbs Down" -> "thumbs_down"."""
    return page.lower().replace(" ", "_")


# ---------------------------------------------------------------------
# Column lists
# ---------------------------------------------------------------------
# visits per day to each page, from utils.make_rate_features
RATE_COLS = [page_name(page) + "_per_day" for page in PAGES]

# share of each page among the events of the user
SHARE_COLS = [page_name(page) + "_share" for page in PAGES]

# raw visit counts (page_counts): they grow with the history, so they are never model features
VISIT_COLS = [page_name(page) + "_visits" for page in PAGES]

# the 7 features of make_rate_features that are not page rates: the final
# features are ACTIVITY_COLS + SHARE_COLS (24)
ACTIVITY_COLS = ["history_days", "days_since_last_event", "is_paid", "events_per_day",
                 "sessions_per_day", "active_days_share", "events_per_session"]

# weight of the prior in the shrunk shares, in events (about one day of a median user)
SHRINK_EVENTS = 30

# the four pages that lead to "Cancel" (00_eda, section 5)
CANCEL_PAGES = ["Thumbs Down", "Downgrade", "Settings", "Roll Advert"]


# ---------------------------------------------------------------------
# Page shares
# ---------------------------------------------------------------------
def add_page_shares(X):
    """
    Add the raw share of each page among the events of the user.

    <page>_share = <page>_per_day / events_per_day: the history length
    cancels, so it is visits to the page / events.

    Parameters
    ----------
    X : pandas.DataFrame
        Output of utils.make_rate_features (or a stack of them). events_per_day is never 0.

    Returns
    -------
    X : pandas.DataFrame
        The same rows, with the 17 columns SHARE_COLS added at the end.
    """
    shares = X[RATE_COLS].div(X["events_per_day"], axis=0)
    shares.columns = SHARE_COLS
    return X.join(shares)


def page_counts(df, cutoff):
    """
    Number of events and of visits to each page per user, before the cutoff.

    Parameters
    ----------
    df : pandas.DataFrame
        Event log with the columns userId, time and page.
    cutoff : pandas.Timestamp
        Only events with time < cutoff are used.

    Returns
    -------
    counts : pandas.DataFrame of floats, indexed by userId and sorted by userId
        One row per user with an event before the cutoff: the columns VISIT_COLS
        and n_events (all the events of the user, any page).
    """
    df = df[df["time"] < cutoff]
    n_events = df.groupby("userId").size()

    visits = (
        df[df["page"].isin(PAGES)]
        .groupby(["userId", "page"]).size()
        .unstack(fill_value=0)
        .reindex(index=n_events.index, columns=PAGES, fill_value=0)
    )
    visits.columns = VISIT_COLS
    visits["n_events"] = n_events
    return visits.astype("float64").sort_index()


def share_prior(df, before):
    """
    Share of each page among all the events before a date, all users pooled.

    It uses no label, so it can be computed on any event log. It is fitted
    once, like a scaler: on the train events before the first validation
    cutoff for the cross-validation, before DATA_END for the final model.

    Parameters
    ----------
    df : pandas.DataFrame
        Event log with the columns time and page (the train set).
    before : pandas.Timestamp
        Only events with time < before are used.

    Returns
    -------
    prior : pandas.Series of floats, indexed by PAGES
    """
    pages = df.loc[df["time"] < before, "page"].astype(str)
    return pages.value_counts().reindex(PAGES, fill_value=0) / len(pages)


def shrunk_page_shares(df, cutoff, prior, b=SHRINK_EVENTS):
    """
    Share of each page among the events of the user, pulled toward the prior.

    <page>_share = (visits + b * prior) / (events + b). A user with few events
    gets a share close to the average one instead of an extreme value (one
    Settings visit in 20 events is 5%, ten times the usual share); for a
    user with many events it is almost the raw share.

    Parameters
    ----------
    df : pandas.DataFrame
        Event log with the columns userId, time and page.
    cutoff : pandas.Timestamp
        Only events with time < cutoff are used.
    prior : pandas.Series
        Output of share_prior.
    b : float, default SHRINK_EVENTS
        Weight of the prior, in events.

    Returns
    -------
    shares : pandas.DataFrame of floats, indexed by userId and sorted by userId
        One row per user with an event before the cutoff, the columns SHARE_COLS.
    """
    counts = page_counts(df, cutoff)
    shares = (counts[VISIT_COLS] + b * prior[PAGES].to_numpy()).div(counts["n_events"] + b, axis=0)
    shares.columns = SHARE_COLS
    return shares


def add_shrunk_shares(X, df, prior, b=SHRINK_EVENTS):
    """
    Add the shrunk page shares to a stacked dataset, at every cutoff of its index.

    For the test, which has one cutoff and an index of userId only, use
    X_test.join(shrunk_page_shares(test, TEST_CUTOFF, prior)).

    Parameters
    ----------
    X : pandas.DataFrame
        Indexed by (cutoff, userId), e.g. from utils.build_cv_dataset.
    df : pandas.DataFrame
        The event log X was built from, with the columns userId, time and page.
    prior : pandas.Series
        Output of share_prior.
    b : float, default SHRINK_EVENTS
        Weight of the prior, in events.

    Returns
    -------
    X : pandas.DataFrame
        The same rows, with the 17 columns SHARE_COLS added at the end.
    """
    cutoffs = X.index.get_level_values("cutoff").unique()
    shares = pd.concat([shrunk_page_shares(df, cutoff, prior, b) for cutoff in cutoffs],
                       keys=cutoffs, names=["cutoff", "userId"])
    return X.join(shares)


# ---------------------------------------------------------------------
# Recent-window rates
# ---------------------------------------------------------------------
def make_recent_rates(df, cutoff, days=7):
    """
    Rates per day in the last days before the cutoff: events, sessions and the CANCEL_PAGES.

    The window is cut to the history of the user (at least 1 day), as in
    utils.make_rate_features, so a user who arrived 2 days before the cutoff
    is divided by 2, not by 7.

    Parameters
    ----------
    df : pandas.DataFrame
        Event log with the columns userId, time, page and sessionId.
    cutoff : pandas.Timestamp
        Only events with time < cutoff are used.
    days : int, default 7
        Length of the window.

    Returns
    -------
    X : pandas.DataFrame of floats, indexed by userId and sorted by userId
        One row per user with an event before the cutoff:
        events_per_day_<days>d, sessions_per_day_<days>d and <page>_per_day_<days>d.
        Users with no event in the window get 0.
    """
    df = df[df["time"] < cutoff]
    first_event = df.groupby("userId")["time"].min().sort_index()
    history = ((cutoff - first_event).dt.total_seconds() / 86400).clip(lower=1)
    window_days = history.clip(upper=days)

    # events, sessions and visits to the CANCEL_PAGES in the window
    recent = df[df["time"] >= cutoff - pd.Timedelta(days=days)]
    by_user = recent.groupby("userId")
    counts = pd.DataFrame({"events": by_user.size(), "sessions": by_user["sessionId"].nunique()})
    pages = (
        recent[recent["page"].isin(CANCEL_PAGES)]
        .groupby(["userId", "page"]).size()
        .unstack(fill_value=0)
        .reindex(columns=CANCEL_PAGES, fill_value=0)
    )
    pages.columns = [page_name(page) for page in CANCEL_PAGES]
    counts = counts.join(pages).reindex(first_event.index).fillna(0)

    rates = counts.div(window_days, axis=0)
    rates.columns = [f"{name}_per_day_{days}d" for name in rates.columns]
    return rates.astype("float64")


def add_recent_rates(X, df, days=7):
    """
    Add the recent-window rates of make_recent_rates to a stacked dataset, at every cutoff of its index.

    Parameters
    ----------
    X : pandas.DataFrame
        Indexed by (cutoff, userId), e.g. from utils.build_cv_dataset.
    df : pandas.DataFrame
        The event log X was built from, with the columns userId, time, page and sessionId.
    days : int, default 7
        Length of the window.

    Returns
    -------
    X : pandas.DataFrame
        The same rows, with the 6 columns of make_recent_rates added at the end.
    """
    cutoffs = X.index.get_level_values("cutoff").unique()
    rates = pd.concat([make_recent_rates(df, cutoff, days) for cutoff in cutoffs],
                      keys=cutoffs, names=["cutoff", "userId"])
    return X.join(rates)
