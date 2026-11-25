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


SITE_COLS = [

    "url_is_live", "hosting_type", "page_weight_kb", "num_js_files_loaded", "num_internal_pages", "is_mobile_responsive", "has_custom_domain", "load_time_ms"
]


CODE_COLS = ["lines_of_code", "num_source_files", "num_directories", "max_dir_depth", "num_languages", "primary_language", "pct_primary_language", "num_dependencies", "framework", "uses_game_engine", "has_tests", "num_test_files", "has_c1_config", "has_dockerfile", "has_backend", "has_database", "avg_file_length", "comment_line_ratio"]

def build_features(x):
    x = x.copy()
    for col in BOOL_COLS:
        x[col] = x[col].astype("boolean").astype("float")
    for col in CAT_COLS:
        x[col] = x[col].where(x[col].notna(), "unknown").astype("category")

    present_site = [c for c in SITE_COLS if c in x.columns]
    present_code = [c for c in CODE_COLS if c in x.columns]
    x["no_site"] = x[present_site].isna().all(axis=1).astype("float")
    x["no_code"] = x[present_code].isna().all(axis=1).astype("float")


    x["span_x_active"] = x["project_span_days"] * x["active_commit_days"]
    x["edited_lines"] = x["lines_added_total"] + x["lines_deleted_total"]
    x["outside_first_commit"] = x["lines_of_code"] * (1 - x["pct_code_in_first_commit"])

    return x