import numpy as np
import pandas as pd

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

    # The data is sparse and the ratio-style signals help distinguish sustained
    # work from bulk uploads without relying on project identifiers.
    numeric = {
        col: pd.to_numeric(x[col], errors="coerce")
        for col in [
            "active_commit_days", "project_span_days", "num_commits",
            "lines_added_total", "lines_deleted_total", "lines_of_code",
            "num_source_files", "num_test_files", "num_image_files",
            "num_audio_files", "num_3d_model_files", "num_font_files",
            "readme_word_count", "num_issues", "num_pull_requests",
            "asset_size_mb",
        ]
    }

    def ratio(name, numerator, denominator):
        num = numeric[numerator]
        den = numeric[denominator].replace(0, np.nan)
        x[name] = (num / den).replace([np.inf, -np.inf], np.nan)

    ratio("active_day_fraction", "active_commit_days", "project_span_days")
    ratio("commits_per_active_day", "num_commits", "active_commit_days")
    x["total_lines_changed"] = numeric["lines_added_total"] + numeric["lines_deleted_total"]
    x["lines_changed_per_commit"] = x["total_lines_changed"] / numeric["num_commits"].replace(0, np.nan)
    x["source_files_per_1000_loc"] = 1000 * numeric["num_source_files"] / numeric["lines_of_code"].replace(0, np.nan)
    ratio("test_files_per_source_file", "num_test_files", "num_source_files")
    x["readme_words_per_1000_loc"] = 1000 * numeric["readme_word_count"] / numeric["lines_of_code"].replace(0, np.nan)
    ratio("issues_per_pull_request", "num_issues", "num_pull_requests")

    x["log_asset_size_mb"] = np.log1p(numeric["asset_size_mb"].clip(lower=0))
    x["total_assets"] = sum(
        numeric[col].fillna(0)
        for col in ["num_image_files", "num_audio_files", "num_3d_model_files", "num_font_files"]
    )
    x["log_total_assets"] = np.log1p(x["total_assets"].clip(lower=0))
    x["assets_per_1000_loc"] = 1000 * x["total_assets"] / numeric["lines_of_code"].replace(0, np.nan)

    # Keep the original categories for CatBoost, while exposing their ordering
    # to models that can use an ordinal numeric signal.
    x["author_prior_projects_ordinal"] = x["author_prior_projects"].map(
        {"0": 0.0, "1-2": 1.5, "3-5": 4.0, "6+": 7.0, 0: 0.0}
    ).astype(float)
    x["author_account_age_ordinal"] = x["author_account_age_years"].map(
        {"<1": 0.5, "1-2": 1.5, "3-5": 4.0, "6+": 7.0}
    ).astype(float)

    for col in BOOL_COLS:
        x[col] = x[col].astype("boolean").astype("float")
    for col in CAT_COLS:
        x[col] = x[col].where(x[col].notna(), "unknown").astype("category")
    return x
    
