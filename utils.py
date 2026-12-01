"""
Shared code for data, target and base features.

Every notebook imports from here, so that all the experiments use the
same cutoffs, the same target and the same features. Never redefine
these constants or copy these functions inside a notebook: change them
here and tell the other person.
"""
import pandas as pd

# ---------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------
DATA_START = pd.Timestamp("2018-10-01")  # first day of train and test
DATA_END = pd.Timestamp("2018-11-20")    # last event of train and test (at 00:00:00)

# Length of the period after a cutoff in which we look for a cancellation.
# Provisional: the length of the test period is not stated, to confirm with the prof.
HORIZON = pd.Timedelta(days=10)

# Validation: features before VAL_CUTOFF, label in the last HORIZON of the data.
# Train: the same, one HORIZON earlier, so the two label periods do not overlap.
VAL_CUTOFF = DATA_END - HORIZON      # 2018-11-10
TRAIN_CUTOFF = VAL_CUTOFF - HORIZON  # 2018-10-31

# Test: features from all the data (+1 second keeps the events at exactly DATA_END).
TEST_CUTOFF = DATA_END + pd.Timedelta(seconds=1)

# Activity features only use the last FEATURE_WINDOW before the cutoff, so that
# they cover the same amount of time in train, validation and test.
FEATURE_WINDOW = pd.Timedelta(days=30)
assert TRAIN_CUTOFF - FEATURE_WINDOW >= DATA_START, "FEATURE_WINDOW starts before the data"

RANDOM_STATE = 42

# a user churns when they reach this page (always their last event)
CHURN_PAGE = "Cancellation Confirmation"

# Pages counted as features. "Cancel" and CHURN_PAGE are left out: they only
# appear when a user leaves, and never in test.
PAGES = [
    "NextSong", "Thumbs Up", "Thumbs Down", "Add to Playlist", "Add Friend",
    "Roll Advert", "Home", "Logout", "Settings", "Save Settings", "Help",
    "About", "Error", "Upgrade", "Submit Upgrade", "Downgrade", "Submit Downgrade",
]

# columns used by make_labels and make_features (loading all of them needs ~7 GB of RAM)
COLUMNS = ["userId", "time", "page", "sessionId", "level", "registration"]


# ---------------------------------------------------------------------
# Functions
# ---------------------------------------------------------------------
def load_data(columns=COLUMNS):
    """
    Load the train and test event logs.

    Parameters
    ----------
    columns : list of str or None, default COLUMNS
        Columns to load. None loads all of them (~7 GB of RAM instead of ~1.5 GB).

    Returns
    -------
    train, test : pandas.DataFrame
        One row per event. Data are stored with pyarrow to save memory:
        compare dates with pd.Timestamp("2018-11-10"), not with strings.
    """
    train = pd.read_parquet("data/train.parquet", columns=columns, dtype_backend="pyarrow")
    test = pd.read_parquet("data/test.parquet", columns=columns, dtype_backend="pyarrow")
    return train, test


def make_labels(df, cutoff, horizon=HORIZON):
    """
    Churn label of every user that can still churn at the cutoff.

    A user is kept if they have at least one event before the cutoff and
    have not cancelled before it, like the test users. The label is 1 if
    the user reaches CHURN_PAGE in [cutoff, cutoff + horizon), 0 otherwise.

    Parameters
    ----------
    df : pandas.DataFrame
        Event log with the columns userId, time and page (the train set).
    cutoff : pandas.Timestamp
        End of the observed period.
    horizon : pandas.Timedelta, default HORIZON
        Length of the period after the cutoff.

    Returns
    -------
    y : pandas.Series of 0/1, indexed by userId and sorted by userId
    """
    # the label period must lie inside the data: otherwise the cancellations
    # after DATA_END are missing and those churners would get label 0
    if cutoff + horizon > DATA_END:
        raise ValueError(
            f"label period {cutoff.date()} + {horizon.days} days ends after the data ({DATA_END.date()})"
        )

    # users seen before the cutoff, minus those who have already cancelled
    before = df[df["time"] < cutoff]
    users = pd.Index(before["userId"].unique(), name="userId")
    cancelled_before = before.loc[before["page"] == CHURN_PAGE, "userId"].unique()
    users = users.difference(cancelled_before)  # also sorts the users

    # users who cancel in the period after the cutoff
    after = df[(df["time"] >= cutoff) & (df["time"] < cutoff + horizon)]
    churned = after.loc[after["page"] == CHURN_PAGE, "userId"].unique()

    return pd.Series(users.isin(churned).astype(int), index=users, name="churn")


def make_features(df, cutoff):
    """
    Base features, one row per user, computed only from events before the cutoff.

    Profile features use the whole history before the cutoff; activity
    features only use the last FEATURE_WINDOW before it.

    Parameters
    ----------
    df : pandas.DataFrame
        Event log with the columns in COLUMNS (train or test).
    cutoff : pandas.Timestamp
        Only events with time < cutoff are used.

    Returns
    -------
    X : pandas.DataFrame of floats, indexed by userId and sorted by userId
        One row per user with at least one event before the cutoff:
        - days_since_last_event, days_since_registration, is_paid (profile)
        - n_events, n_sessions, n_active_days (activity)
        - n_<page> for every page in PAGES, e.g. n_thumbs_down (activity)
    """
    # never use events after the cutoff
    df = df[df["time"] < cutoff]

    # the activity window must lie inside the data: otherwise the counts cover
    # fewer days than in test and the features are not comparable
    if cutoff - FEATURE_WINDOW < DATA_START:
        raise ValueError(
            f"cutoff {cutoff.date()} too early: the {FEATURE_WINDOW.days}-day feature window "
            f"would start before the data ({DATA_START.date()})"
        )

    # profile, from the last event of each user before the cutoff.
    # days_since_last_event is capped at FEATURE_WINDOW: at TRAIN_CUTOFF there are
    # only 30 days of history, so larger values would only exist in validation and test.
    last_event = df.loc[df.groupby("userId")["time"].idxmax()].set_index("userId")
    days_since_last_event = (cutoff - last_event["time"]).dt.total_seconds() / 86400
    X = pd.DataFrame({
        "days_since_last_event": days_since_last_event.clip(upper=FEATURE_WINDOW.days),
        "days_since_registration": (cutoff - last_event["registration"]).dt.total_seconds() / 86400,
        "is_paid": (last_event["level"] == "paid").astype(int),
    })

    # activity in the last FEATURE_WINDOW before the cutoff
    recent = df[df["time"] >= cutoff - FEATURE_WINDOW]
    by_user = recent.groupby("userId")
    X["n_events"] = by_user.size()
    X["n_sessions"] = by_user["sessionId"].nunique()
    X["n_active_days"] = recent["time"].dt.floor("D").groupby(recent["userId"]).nunique()

    # how many times each user visited each page in the window
    page_counts = (
        recent[recent["page"].isin(PAGES)]
        .groupby(["userId", "page"]).size()
        .unstack(fill_value=0)
        .reindex(columns=PAGES, fill_value=0)
    )
    page_counts.columns = ["n_" + page.lower().replace(" ", "_") for page in PAGES]
    X = X.join(page_counts)

    # users with no event in the window did nothing: 0, not NaN.
    # float64 numpy columns are what scikit-learn expects.
    return X.fillna(0).astype("float64").sort_index()


def build_dataset(df, cutoff, horizon=HORIZON):
    """
    Features and labels for the users that can still churn at the cutoff.

    Parameters
    ----------
    df : pandas.DataFrame
        Event log with the columns in COLUMNS (the train set).
    cutoff : pandas.Timestamp
        TRAIN_CUTOFF for the training set, VAL_CUTOFF for the validation set.
    horizon : pandas.Timedelta, default HORIZON
        Length of the period after the cutoff.

    Returns
    -------
    X : pandas.DataFrame
        Features (see make_features), one row per user.
    y : pandas.Series
        Labels (see make_labels), same users in the same order as X.
    """
    y = make_labels(df, cutoff, horizon)
    X = make_features(df, cutoff).loc[y.index]
    return X, y
