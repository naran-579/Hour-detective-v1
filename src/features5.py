import numpy as np
import pandas as pd

from src.features2 import build_features2

def build_features5(x: pd.DataFrame) -> pd.DataFrame:
    x2 = build_features2(x)

    def n(col):
        return pd.to_numeric(x2[col], errors="coerce") if col in x2.columns else pd.to_numeric(x[col], errors="coerce")

    x5 = x2.copy()
    x5["code_analysis_measured"] = n("pct_code_in_first_commit").notna().astype(float)
    x5["msg_substance"] = n("avg_commit_msg_length") * (1.0 - n("pct_generic_commit_msgs").fillna(0.5))
    x5["effort_days_x_msg"] = n("active_commit_days") *  (1.0 - n("pct_generic_commit_msgs").fillna(0.5))
    x5["generic_x_bulk"] = n("pct_generic_commit_msgs").fillna(0.5) * n("pct_code_in_first_commit").fillna(0)
    x5["readme_per_active_day"] = np.log1p(n("readme_word_count").fillna(0.5)) / (n("active_commit_days") + 1.0)
    x5["commits_per_active_day"] = n("num_commits") / (n("active_commit_days")+ 1.0)
    x5["merge_ratio"] = n("num_merge_commits") / (n("num_commits") + 1.0)
    x5["depth_x_msg"] = n("max_dir_depth") * np.log1p(n("avg_commit_msg_length").fillna(0))
    x5["files_x_days"] = n("num_source_files") * np.log1p(n("active_commit_days").fillna(0))
    x5["span_x_generic"] = n("project_span_days") * n("pct_generic_commit_msgs").fillna(0.5)
    return x5


