import glob
import os
import numpy as np
import pandas as pd

RAW_DIR = "data/raw"
OUT_PATH = "data/processed/kgs_usd.csv"

def load_nbkr_files(raw_dir: str) -> pd.DataFrame:
    files = sorted(glob.glob(os.path.join(raw_dir, "*.ods")) + glob.glob(os.path.join(raw_dir, "*.xls*")))
    dfs = []
    for path in files:
        if path.endswith(".ods"):
            df_part = pd.read_excel(path, engine="odf")
        else:
            try:
                df_part = pd.read_excel(path)
            except Exception:
                df_part = pd.read_html(path, decimal=",", thousands=" ")[0]
        df_part.columns = [str(c).strip().replace("*", "").upper() for c in df_part.columns]
        date_col = [c for c in df_part.columns if "ДАТА" in c or "DATE" in c][0]
        dfs.append(df_part[[date_col, "USD"]].rename(columns={date_col: "date", "USD": "rate"}))

    df = pd.concat(dfs, ignore_index=True)
    raw_dates = df["date"].astype(str).str.strip()
    if raw_dates.str.match(r"^\d{4}-\d{2}-\d{2}").mean() > 0.5:
        df["date"] = pd.to_datetime(raw_dates, format="ISO8601", errors="coerce")
    else:
        df["date"] = pd.to_datetime(raw_dates, dayfirst=True, errors="coerce")

    df["rate"] = pd.to_numeric(
        df["rate"].astype(str).str.replace(",", ".", regex=False).str.replace(r"\s+", "", regex=True),
        errors="coerce"
    )
    return df.dropna().sort_values("date").drop_duplicates("date").reset_index(drop=True)

if __name__ == "__main__":
    df = load_nbkr_files(RAW_DIR)
    df_biz = df[df["date"].dt.dayofweek < 5].copy().reset_index(drop=True)
    df_biz["log_return"] = np.log(df_biz["rate"] / df_biz["rate"].shift(1))
    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    df_biz.to_csv(OUT_PATH, index=False)
