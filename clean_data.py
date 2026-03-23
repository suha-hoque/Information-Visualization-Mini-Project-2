# the purpose of this file is to clean the original dataset

import pandas as pd
import numpy as np

INPUT_CSV = "Data.csv" # the original dataset
OUTPUT_CSV = "Cleaned_NYC_Data.csv" # cleaned dataset

# death rate and age-adjusted death rates for these values were left intentionally 
# blank in the original dataset due to missing information
MISSING_RACE = {"Not Stated/Unknown", "Other Race/ Ethnicity"}

def main():
    # treat missing and "." values as NaN
    df = pd.read_csv(INPUT_CSV, na_values=[".", "NA", "N/A", ""])

    # preserve original order of columns
    original_cols = df.columns.tolist()

    # make sure year values are numeric for interpolation
    df["Year"] = pd.to_numeric(df["Year"], errors="coerce")

    # clean text-based categorical columns to avoid duplicate categories
    for c in ["Leading Cause", "Sex", "Race Ethnicity"]:
        if c in df.columns:
            df[c] = (
                df[c].astype(str)
                     .str.strip()
                     .str.replace(r"\s+", " ", regex=True)
            )

    # standardize sex labels to have one naming convention
    if "Sex" in df.columns:
        df["Sex"] = df["Sex"].replace({
            "F": "Female",
            "M": "Male",
            "female": "Female",
            "male": "Male"
        })

    # standardize race/ethnicity labels to avoid duplicate categories 
    race_map = {
        "White Non-Hispanic": "Non-Hispanic White",
        "Black Non-Hispanic": "Non-Hispanic Black",
        "Other Race/ Ethnicity": "Other Race/Ethnicity"
    }

    df["Race Ethnicity"] = df["Race Ethnicity"].replace(race_map)    

    # ensure quantitative fields have numeric values. empty or invalid entries are NaN
    for c in ["Deaths", "Death Rate", "Age Adjusted Death Rate"]:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")

    # remove rows if death is missing since the entry is not useful 
    df = df.dropna(subset=["Deaths"]).copy()

    # keep original row order for later
    df["_row_order"] = np.arange(len(df))

    # groups for interpolation and rates should only be interpolated within the same variable
    group_cols = ["Leading Cause", "Sex", "Race Ethnicity"]

    def interpolation_group(g):
        # sort by year
        g_sorted = g.sort_values("Year")

        # skip interpolation if it is purposefully left empty
        race_val = g_sorted["Race Ethnicity"].iloc[0]
        if race_val in MISSING_RACE:
            return g_sorted

        # interpolate only when there are at least 2 known values
        for col in ["Death Rate", "Age Adjusted Death Rate"]:
            known = g_sorted[col].notna().sum()
            if known >= 2:
                g_sorted[col] = g_sorted[col].interpolate(
                    method="linear",
                    limit_direction="both"
                )
        return g_sorted

    df = df.groupby(group_cols, group_keys=False).apply(interpolation_group) # interpolate 
    df = df.sort_values("_row_order").drop(columns=["_row_order"]) # keep original row order
    df = df[original_cols] # keep original column order
    df.to_csv(OUTPUT_CSV, index=False) # save to new csv file

    print(f"Saved cleaned dataset to: {OUTPUT_CSV}")
    print(f"Rows: {len(df)} | Columns: {len(df.columns)} (unchanged)")

if __name__ == "__main__":
    main()