LABEL_COLS = ["hours_spent", "hours_bucket", "log_hours"]
BOOL_COLS = [
    "has_custom_art",
    "is_mobile_responsive",
    "is_multiplayer",
    "mentions_ai_api",
    "is_clone_or_tutorial",
]
CAT_COLS = [
    "commit_cadence",
    "primary_language",
    "framework",
    "hosting_type",
    "project_category",
    "author_prior_projects",
    "author_account_age_years",
]


def build_features(x):
    x = x.copy()
    for col in BOOL_COLS:
        x[col] = x[col].astype("boolean").astype("float")
    for col in CAT_COLS:
        x[col] = x[col].where(x[col].notna(), "unknown").astype("category")
    return x
    