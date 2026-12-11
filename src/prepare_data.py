import os
import numpy as np
import pandas as pd

RAW_PATH = "data/raw/dailyrus.xls"
OUT_PATH = "data/processed/kgs_usd.csv"

def load_nbkr_file(path: str) -> pd.DataFrame:
    try:
        df = pd.read_excel(path)
    except Exception:
        tables = pd.read_html(path, decimal=",", thousands=" ")
        df = tables[0]

    df.columns = [str(c).strip().replace("*", "").upper() for c in df.columns]
    date_col = [c for c in df.columns if "ДАТА" in c or "DATE" in c][0]

    df = df[[date_col, "USD"]].rename(columns={date_col: "date", "USD": "rate"})
    df["date"] = pd.to_datetime(df["date"].astype(str).str.strip(), dayfirst=True, errors="coerce")
    df = df.dropna(subset=["date"])

    df["rate"] = (
        df["rate"]
        .astype(str)
        .str.replace(",", ".", regex=False)
        .str.replace(r"\s+", "", regex=True)
    )
    df["rate"] = pd.to_numeric(df["rate"], errors="coerce")
    df = df.dropna(subset=["rate"])

    df = df.sort_values("date").drop_duplicates(subset=["date"]).reset_index(drop=True)
    return df

if __name__ == "__main__":
    df = load_nbkr_file(RAW_PATH)
    df_biz = df[df["date"].dt.dayofweek < 5].copy().reset_index(drop=True)
    df_biz["log_return"] = np.log(df_biz["rate"] / df_biz["rate"].shift(1))

    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    df_biz.to_csv(OUT_PATH, index=False)
    print(f"Total business days: {len(df_biz)}")
    print(f"Date range: {df_biz['date'].min().strftime('%Y-%m-%d')} -> {df_biz['date'].max().strftime('%Y-%m-%d')}")
    print(df_biz.head(3))
    print(df_biz.tail(3))
