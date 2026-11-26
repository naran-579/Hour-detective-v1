import numpy as np
import pandas as pd

LABEL_COLS = ["hours_spent", "hours_bucket", "log_hours"]

NUMERIC_COLS = [

    "active_commit_days",
    "project_span_days",
    "num_commits",
    "lines_added_total",
    "lines_deleted_total",
    "lines_of_code",
    "num_source_files",
    "num_test_files",
    "num_image_files",
    "num_audio_files",
    "num_3d_model_files",
    "num_font_files",
    "readme_word_count",
    "num_issues",
    "num_pull_requests",
    "asset_size_mb"

]

def build_features2(x: pd.DataFrame) -> pd.DataFrame:
    x = build_features2_base(x)

    x["site_measured"] = x["page_weight_kb"].notna().astype(float)
    x["ratio_block_measured"] = x["churn_ratio"].notna().astype(float)
    x["lang_share_measured"] = x["pct_primary_language"].notna().astype(float)

    def n(col):
        return pd.to_numeric(x[col], errors="coerce")


    for col in ["num_commits", "lines_of_code", "readme_word_count", "lines_added_total", "active_commit_days", "project_span_days", "num_source_files", "num_dependencies", "page_weight_kb", "load_time_ms", "avg_file_length"]:
        x[f"log_{col}"] = np.log1p(n(col).clip(lower=0))

    rigor = (n("has_tests").fillna(0) + n("has_ci_config").fillna(0) + n("has_dockerfile").fillna(0) + n("has_backend").fillna(0) + n("has_database").fillna(0) + n("has_docs_folder").fillna(0) + n("has_license").fillna(0))
    x["rigor_score"] = rigor


    x["doc_score"] = (np.log1p(n("readme_word_count")) + n("readme_num_headings").fillna(0) + n("readme_num_images").fillna(0) + n("readme_num_code_blocks").fillna(0) + n("readme_has_install_instructions").fillna(0).astype(float))

    x["site_score"] = (np.log1p(n("page_weight_kb").fillna(0)) +n("num_js_files_loaded").fillna(0) +n("num_internal_pages").fillna(0) +n("is_mobile_responsive").fillna(0).astype(float) +n("has_custom_domain").fillna(0).astype(float))

    x["popularity_score"] = (np.log1p(n("stars").fillna(0)) + np.log1p(n("forks").fillna(0))
                             + np.log1p(n("num_issues").fillna(0)) + np.log1p(n("num_pull_requests").fillna(0))
                             + np.log1p(n("num_releases").fillna(0)))

    x["bulk_upload"] = n("pct_code_in_first_commit").fillna(0) * (n("num_commits").fillna(0) <= 3).astype(float)
    x["loc_per_active_day"] = n("lines_of_code") / n("active_commit_days").replace(0, np.nan)
    x["commits_x_span"] = n("num_commits") * n("project_span_days")
    x["dirs_x_depth"] = n("num_directories") * n("max_dir_depth")
    x["loc_per_file"] = n("lines_of_code") / n("num_source_files").replace(0, np.nan)
    x["weekend_latenight"] = n("pct_commits_weekend") * n("pct_commits_late_night")
    x["churn_x_loc"] = n("churn_ratio").fillna(0) * np.log1p(n("lines_of_code").fillna(0))
    x["commit_cadence_ord"] = x["commit_cadence"].map({"sporadic": 0.0, "daily": 1.0, "frequent": 2.0}).astype(float)


    return x

def build_features2_base(x: pd.DataFrame) -> pd.DataFrame:

    from src.data import build_features
    return build_features(x)

