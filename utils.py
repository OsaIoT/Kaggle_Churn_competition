"""
Shared code for data, target and base features.

Every notebook imports from here, so that all the experiments use the
same cutoffs, the same target and the same features. Never redefine
these constants or copy these functions inside a notebook: change them
here and tell the other person.
"""
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

from evaluation import best_threshold

# ---------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------
DATA_START = pd.Timestamp("2018-10-01")  # first day of train and test
DATA_END = pd.Timestamp("2018-11-20")    # last event of train and test (at 00:00:00)

# Length of the period after a cutoff in which we look for a cancellation.
# The task: predict a visit to "Cancellation Confirmation" in the 10 days after 20 Nov.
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

# Rate features (make_rate_features) use the whole history before the cutoff,
# divided by its length in days, so they can be compared between cutoffs with
# different amounts of history. Every cutoff needs at least MIN_HISTORY of data.
MIN_HISTORY = pd.Timedelta(days=14)

# Training snapshots: the same users seen at N_SNAPSHOTS cutoffs, SNAPSHOT_STEP
# apart, stacked one below the other. More snapshots, more churners to learn from.
N_SNAPSHOTS = 5
SNAPSHOT_STEP = pd.Timedelta(days=4)


def snapshot_cutoffs(last_cutoff, n_snapshots=N_SNAPSHOTS):
    """
    Cutoffs of the training snapshots, from the oldest to last_cutoff.

    To validate at a cutoff c, train on snapshot_cutoffs(c - HORIZON): the
    label period of the last snapshot then ends exactly at c.

    Parameters
    ----------
    last_cutoff : pandas.Timestamp
        Cutoff of the most recent snapshot.
    n_snapshots : int, default N_SNAPSHOTS
        Number of snapshots, SNAPSHOT_STEP apart.

    Returns
    -------
    cutoffs : list of pandas.Timestamp, sorted from the oldest
    """
    cutoffs = [last_cutoff - k * SNAPSHOT_STEP for k in reversed(range(n_snapshots))]
    if cutoffs[0] - MIN_HISTORY < DATA_START:
        raise ValueError(
            f"first snapshot {cutoffs[0].date()} has less than {MIN_HISTORY.days} days of data before it"
        )
    return cutoffs


# train: the label period of the last snapshot ends at VAL_CUTOFF
TRAIN_CUTOFFS = snapshot_cutoffs(TRAIN_CUTOFF)  # 15, 19, 23, 27, 31 Oct
# final model for the test: FINAL_CUTOFFS, defined after cv_train_cutoffs below

# Cross-validation (cv_folds): one validation cutoff has about 670 churners, so
# its balanced accuracy moves by about 0.01 by chance. CV validates at three
# cutoffs and splits the users into N_USER_FOLDS groups, because the test users
# are never in train: a model is never scored on users it was trained on.
CV_CUTOFFS = [VAL_CUTOFF - 2 * SNAPSHOT_STEP, VAL_CUTOFF - SNAPSHOT_STEP, VAL_CUTOFF]  # 2, 6, 10 Nov
N_USER_FOLDS = 5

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


def make_labels(df, cutoff, horizon=HORIZON, only_active=True):
    """
    Churn label of the users that look like the test users at the cutoff.

    A user is kept if they have at least one event before the cutoff, have
    not cancelled before it and, with only_active, have at least one event
    in the label period [cutoff, cutoff + horizon). The test users seem to be
    chosen this way: on Kaggle the Thumbs Down rule of 01_baseline scores
    0.604, about its score on these users (0.62) and far from its score on
    all the users (0.65). The label is 1 if the user reaches CHURN_PAGE in
    the label period, 0 otherwise.

    Parameters
    ----------
    df : pandas.DataFrame
        Event log with the columns userId, time and page (the train set).
    cutoff : pandas.Timestamp
        End of the observed period.
    horizon : pandas.Timedelta, default HORIZON
        Length of the period after the cutoff.
    only_active : bool, default True
        Keep only the users with an event in the label period, like the test.
        False keeps every user that can still churn (the first validation,
        used only to compare the two in 01_baseline).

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

    # events in the label period, after the cutoff
    after = df[(df["time"] >= cutoff) & (df["time"] < cutoff + horizon)]

    # like the test users, keep only those who come back in the label period
    if only_active:
        users = users[users.isin(after["userId"].unique())]

    # users who cancel in the label period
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


def make_rate_features(df, cutoff):
    """
    Rate features, one row per user, computed only from events before the cutoff.

    Activity features are rates per day over the whole history of the user
    before the cutoff, from their first event in the data. Unlike counts,
    rates do not grow with the amount of history, so one model can learn from
    early cutoffs (2 weeks of data) and predict the test (50 days of data).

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
        - history_days, days_since_last_event, is_paid (profile)
        - events_per_day, sessions_per_day, active_days_share, events_per_session (activity)
        - <page>_per_day for every page in PAGES, e.g. thumbs_down_per_day (activity)
    """
    # never use events after the cutoff
    df = df[df["time"] < cutoff]

    # with less than MIN_HISTORY of data the rates would be too noisy, and the
    # capped features below would not have the same range as in test
    if cutoff - MIN_HISTORY < DATA_START:
        raise ValueError(
            f"cutoff {cutoff.date()} too early: less than {MIN_HISTORY.days} days of data "
            f"before it (data start on {DATA_START.date()})"
        )

    by_user = df.groupby("userId")

    # days between the first event of each user and the cutoff (at least 1, so
    # that users who arrive just before the cutoff do not get huge rates)
    history = ((cutoff - by_user["time"].min()).dt.total_seconds() / 86400).clip(lower=1)

    # profile, from the last event of each user before the cutoff.
    # history_days and days_since_last_event are capped at MIN_HISTORY: larger
    # values only exist at the later cutoffs, never at the first training snapshots.
    last_event = df.loc[by_user["time"].idxmax()].set_index("userId")
    days_since_last_event = (cutoff - last_event["time"]).dt.total_seconds() / 86400
    X = pd.DataFrame({
        "history_days": history.clip(upper=MIN_HISTORY.days),
        "days_since_last_event": days_since_last_event.clip(upper=MIN_HISTORY.days),
        "is_paid": (last_event["level"] == "paid").astype(int),
    })

    # activity over the whole history, per day
    n_events = by_user.size()
    n_sessions = by_user["sessionId"].nunique()
    n_active_days = df["time"].dt.floor("D").groupby(df["userId"]).nunique()
    X["events_per_day"] = n_events / history
    X["sessions_per_day"] = n_sessions / history
    X["active_days_share"] = (n_active_days / history).clip(upper=1)
    X["events_per_session"] = n_events / n_sessions

    # visits per day to each page
    page_counts = (
        df[df["page"].isin(PAGES)]
        .groupby(["userId", "page"]).size()
        .unstack(fill_value=0)
        .reindex(columns=PAGES, fill_value=0)
    )
    page_rates = page_counts.div(history, axis=0)
    page_rates.columns = [page.lower().replace(" ", "_") + "_per_day" for page in PAGES]
    X = X.join(page_rates)

    # users who never visited a page: 0, not NaN.
    # float64 numpy columns are what scikit-learn expects.
    return X.fillna(0).astype("float64").sort_index()


def build_dataset(df, cutoff, horizon=HORIZON, features=make_features):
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
    features : function, default make_features
        Function that computes the features, called as features(df, cutoff):
        make_features (counts in the last FEATURE_WINDOW) or make_rate_features.

    Returns
    -------
    X : pandas.DataFrame
        Features, one row per user.
    y : pandas.Series
        Labels (see make_labels), same users in the same order as X.
    """
    y = make_labels(df, cutoff, horizon)
    X = features(df, cutoff).loc[y.index]
    return X, y


def build_stacked_dataset(df, cutoffs, horizon=HORIZON, features=make_rate_features):
    """
    Features and labels at several cutoffs (snapshots), stacked one below the other.

    Each snapshot is build_dataset(df, cutoff, horizon, features), so a user
    appears once for every cutoff at which they can still churn.

    Parameters
    ----------
    df : pandas.DataFrame
        Event log with the columns in COLUMNS (the train set).
    cutoffs : list of pandas.Timestamp
        TRAIN_CUTOFFS for the training set, FINAL_CUTOFFS for the final model.
    horizon : pandas.Timedelta, default HORIZON
        Length of the period after each cutoff.
    features : function, default make_rate_features
        Function that computes the features, called as features(df, cutoff).

    Returns
    -------
    X : pandas.DataFrame
        Features, one row per (cutoff, user), indexed by (cutoff, userId).
    y : pandas.Series
        Labels, same rows in the same order as X.
    """
    snapshots = [build_dataset(df, cutoff, horizon, features) for cutoff in cutoffs]
    X = pd.concat([X for X, _ in snapshots], keys=cutoffs, names=["cutoff", "userId"])
    y = pd.concat([y for _, y in snapshots], keys=cutoffs, names=["cutoff", "userId"])
    return X, y


# ---------------------------------------------------------------------
# Time-based cross-validation
# ---------------------------------------------------------------------
def cv_train_cutoffs(val_cutoff):
    """
    Training snapshots of the cross-validation fold that validates at val_cutoff.

    All the cutoffs SNAPSHOT_STEP apart whose label period ends by val_cutoff
    and that have at least MIN_HISTORY of data before them: 3, 4 and 5
    snapshots for the three CV_CUTOFFS, TRAIN_CUTOFFS for VAL_CUTOFF.

    Parameters
    ----------
    val_cutoff : pandas.Timestamp
        Validation cutoff of the fold.

    Returns
    -------
    cutoffs : list of pandas.Timestamp, sorted from the oldest
    """
    last_cutoff = val_cutoff - HORIZON
    n_snapshots = (last_cutoff - MIN_HISTORY - DATA_START) // SNAPSHOT_STEP + 1
    return snapshot_cutoffs(last_cutoff, n_snapshots)


# Final model for the test: trained like a CV fold that validates at DATA_END,
# on every snapshot whose label period ends by DATA_END. Boosted trees lose
# accuracy with fewer snapshots, and older snapshots help as much as recent ones.
FINAL_CUTOFFS = cv_train_cutoffs(DATA_END)  # 17, 21, 25, 29 Oct, 2, 6, 10 Nov


def build_cv_dataset(df, features=make_rate_features, horizon=HORIZON):
    """
    Features and labels at every cutoff that the cross-validation needs, stacked.

    The training cutoffs of all the folds and the CV_CUTOFFS, each computed
    once: cv_folds then picks the rows of each fold.

    Parameters
    ----------
    df : pandas.DataFrame
        Event log with the columns in COLUMNS (the train set).
    features : function, default make_rate_features
        Function that computes the features, called as features(df, cutoff).
    horizon : pandas.Timedelta, default HORIZON
        Length of the period after each cutoff.

    Returns
    -------
    X, y : as in build_stacked_dataset, indexed by (cutoff, userId)
    """
    cutoffs = {cutoff for val_cutoff in CV_CUTOFFS for cutoff in cv_train_cutoffs(val_cutoff)}
    return build_stacked_dataset(df, sorted(cutoffs | set(CV_CUTOFFS)), horizon, features)


def cv_folds(index, n_user_folds=N_USER_FOLDS, val_cutoffs=CV_CUTOFFS,
             train_cutoffs=cv_train_cutoffs, seed=RANDOM_STATE):
    """
    Rows of every fold of the time-based cross-validation.

    The users are split at random into n_user_folds groups, the same at every
    cutoff. For each validation cutoff v and each group k, the fold trains on
    the snapshots at train_cutoffs(v) of the users outside group k, and
    validates on the users of group k at v. So every user is validated once at
    each cutoff, by a model that never saw them, like the test users.

    Parameters
    ----------
    index : pandas.MultiIndex
        Index (cutoff, userId) of the X of build_cv_dataset.
    n_user_folds : int, default N_USER_FOLDS
        Number of groups of users.
    val_cutoffs : list of pandas.Timestamp, default CV_CUTOFFS
        Validation cutoffs; the index must contain them and their training cutoffs.
    train_cutoffs : function, default cv_train_cutoffs
        Training cutoffs of the fold that validates at v, called as train_cutoffs(v).
        Their label periods must end by v.
    seed : int, default RANDOM_STATE
        Seed of the random split of the users.

    Yields
    ------
    val_cutoff : pandas.Timestamp
    k : int
        Group of users validated in this fold.
    train_rows, val_rows : numpy.ndarray of bool
        Rows of index to train on and to validate on.
    """
    cutoffs = index.get_level_values("cutoff")
    users = index.get_level_values("userId")

    # sorting first makes the split depend only on the seed, not on the row order
    shuffled = pd.Series(users.unique()).sort_values().sample(frac=1, random_state=seed)
    group = pd.Series(range(len(shuffled)), index=shuffled.to_numpy()) % n_user_folds
    user_group = group.reindex(users).to_numpy()

    for val_cutoff in val_cutoffs:
        train_time = cutoffs.isin(train_cutoffs(val_cutoff))
        val_time = cutoffs == val_cutoff
        for k in range(n_user_folds):
            yield val_cutoff, k, train_time & (user_group != k), val_time & (user_group == k)


# ---------------------------------------------------------------------
# Cross-validated scores
# ---------------------------------------------------------------------
def cv_scores(oof, y, threshold=0.5, t_tuned=None):
    """
    AUC and balanced accuracy of out-of-fold predictions, at each validation cutoff.

    Parameters
    ----------
    oof : pandas.Series
        Out-of-fold churn probabilities, indexed by (cutoff, userId), e.g. from
        cross_validate or the average of two models.
    y : pandas.Series
        Labels, indexed by (cutoff, userId); only the rows of oof are used.
    threshold : float, default 0.5
        Threshold of the column "ba". With class_weight="balanced" the best
        threshold is close to 0.5.
    t_tuned : float, optional
        Threshold of the column "ba_tuned". By default the one that maximizes
        the balanced accuracy of all the out-of-fold predictions together.

    Returns
    -------
    scores : pandas.DataFrame
        One row per validation cutoff, then "mean" and "std" over the cutoffs.
        Columns auc, ba (at threshold) and ba_tuned (at t_tuned).
    t_tuned : float
    """
    y_oof = y.loc[oof.index].to_numpy()
    p = oof.to_numpy()
    if t_tuned is None:
        t_tuned, _ = best_threshold(y_oof, p)
    cutoffs = oof.index.get_level_values("cutoff")
    rows = {}
    for val_cutoff in cutoffs.unique().sort_values():
        mask = np.asarray(cutoffs == val_cutoff)
        rows[val_cutoff.strftime("%d %b")] = {
            "auc": roc_auc_score(y_oof[mask], p[mask]),
            "ba": balanced_accuracy_score(y_oof[mask], p[mask] >= threshold),
            "ba_tuned": balanced_accuracy_score(y_oof[mask], p[mask] >= t_tuned),
        }
    scores = pd.DataFrame(rows).T
    return pd.concat([scores, scores.agg(["mean", "std"])]), float(t_tuned)


def cross_validate(model, X, y, threshold=0.5, **fold_args):
    """
    Cross-validate a model on the folds of cv_folds.

    For each validation cutoff and each group of users, a copy of the model is
    trained on the snapshots of the other users whose labels end by the cutoff,
    and predicts the users of the group at the cutoff.

    Parameters
    ----------
    model : sklearn estimator
        Unfitted classifier with a predict_proba method.
    X, y : pandas.DataFrame, pandas.Series
        From build_cv_dataset (plus any extra feature columns), indexed by (cutoff, userId).
    threshold : float, default 0.5
        Threshold of the column "ba" of the scores.
    **fold_args
        Passed to cv_folds (val_cutoffs, train_cutoffs, n_user_folds).

    Returns
    -------
    scores : pandas.DataFrame
        As in cv_scores.
    oof : pandas.Series
        Out-of-fold churn probability of every validation row, indexed by (cutoff, userId).
    t_tuned : float
        Threshold that maximizes the balanced accuracy of all the out-of-fold predictions.
    """
    parts = []
    for _, _, train_rows, val_rows in cv_folds(X.index, **fold_args):
        fitted = clone(model).fit(X[train_rows], y[train_rows])
        parts.append(pd.Series(fitted.predict_proba(X[val_rows])[:, 1], index=X.index[val_rows]))
    oof = pd.concat(parts).sort_index()
    scores, t_tuned = cv_scores(oof, y, threshold)
    return scores, oof, t_tuned


def compare_cv(oof_a, oof_b, y, t_a=0.5, t_b=0.5, n_boot=200, seed=RANDOM_STATE):
    """
    Is model b better than model a? Paired bootstrap over the users.

    The users are drawn with replacement, with all their rows, and the change
    in the mean over the cutoffs of AUC and balanced accuracy is recomputed
    each time. Both predictions must be on the same rows (same folds).

    Parameters
    ----------
    oof_a, oof_b : pandas.Series
        Out-of-fold probabilities of the two models, same index.
    y : pandas.Series
        Labels, indexed by (cutoff, userId).
    t_a, t_b : float, default 0.5
        Threshold of each model for the balanced accuracy.
    n_boot : int, default 200
        Number of bootstrap draws.
    seed : int, default RANDOM_STATE

    Returns
    -------
    result : dict
        d_auc and d_ba (b - a) with their 5% and 95% bootstrap quantiles, and a
        verdict: "better" if a 5% quantile is above 0 and no 95% quantile is
        below 0, "worse" if a 95% quantile is below 0, "inconclusive" otherwise.
    """
    if not oof_a.index.equals(oof_b.index):
        raise ValueError("oof_a and oof_b must have the same rows")
    codes, uniques = pd.factorize(oof_a.index.get_level_values("userId"))
    cutoffs = np.asarray(oof_a.index.get_level_values("cutoff"))
    p_a, p_b, t = oof_a.to_numpy(), oof_b.to_numpy(), y.loc[oof_a.index].to_numpy()

    def mean_scores(p, threshold, weight):
        auc, ba = [], []
        for val_cutoff in np.unique(cutoffs):
            m = cutoffs == val_cutoff
            w = None if weight is None else weight[m]
            auc.append(roc_auc_score(t[m], p[m], sample_weight=w))
            ba.append(balanced_accuracy_score(t[m], p[m] >= threshold, sample_weight=w))
        return np.mean(auc), np.mean(ba)

    def delta(weight=None):
        (auc_a, ba_a), (auc_b, ba_b) = mean_scores(p_a, t_a, weight), mean_scores(p_b, t_b, weight)
        return auc_b - auc_a, ba_b - ba_a

    rng = np.random.default_rng(seed)
    d_auc, d_ba = delta()
    boot = np.array([delta(np.bincount(rng.integers(0, len(uniques), len(uniques)), minlength=len(uniques))[codes])
                     for _ in range(n_boot)])
    lo, hi = np.quantile(boot, 0.05, axis=0), np.quantile(boot, 0.95, axis=0)
    verdict = "worse" if (hi < 0).any() else "better" if (lo > 0).any() else "inconclusive"
    values = {"d_auc": d_auc, "d_auc_5%": lo[0], "d_auc_95%": hi[0], "d_ba": d_ba, "d_ba_5%": lo[1], "d_ba_95%": hi[1]}
    return {**{key: round(float(value), 4) for key, value in values.items()}, "verdict": verdict}
