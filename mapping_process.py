import streamlit as st
import pandas as pd
import numpy as np
import os
import re

# ==============================
# CONFIG
# ==============================

RAW_PATH = r"D:\Transaction_log_files\Florida_Osceola_Transaction Log\Raw_Data\us_fl_12097_data_trxlog_main_bronze_20260317.csv"
MAPPING_PATH = r"D:\Transaction_log_files\Florida_Osceola_Transaction Log\Raw_Data\us_fl_12097_data_prop_sales-history_silver_20260317.csv"
OUTPUT_FOLDER = r"D:\Transaction_log_files\Florida_Osceola_Transaction Log\Cleaned_data_process_1"

os.makedirs(OUTPUT_FOLDER, exist_ok=True)

CLEAN_MAIN_SAVE_PATH = os.path.join(OUTPUT_FOLDER, "clean_main.csv")
TRANSACTION_PARTY_SAVE_PATH = os.path.join(OUTPUT_FOLDER, "transaction_party.csv")
MERGED_SAVE_PATH = os.path.join(OUTPUT_FOLDER, "final_matched_output.csv")

# ==============================
# HELPER FUNCTIONS
# ==============================

def find_best_column(df, keywords):
    for col in df.columns:
        for key in keywords:
            if key.lower() == col.lower():
                return col
    for col in df.columns:
        for key in keywords:
            if key.lower() in col.lower():
                return col
    return None


def normalize(series):
    series = series.astype(str).str.lower().str.strip()
    series = series.str.replace(r"\b(or|orb|officialrecords?)\b", "", regex=True)
    series = series.str.replace(r"[-_]", "/", regex=True)
    series = series.str.replace(r"\s+", "", regex=True)

    extracted = series.str.extract(r"(\d+)\s*/\s*(\d+)")
    book = pd.to_numeric(extracted[0], errors='coerce')
    page = pd.to_numeric(extracted[1], errors='coerce')

    return (
        book.astype("Int64").astype("string")
        + "/"
        + page.astype("Int64").astype("string")
    )


def normalize_instrument(series):
    cleaned = (
        series.astype(str)
        .str.strip()
        .str.replace(r"\.0$", "", regex=True)
    )
    cleaned = cleaned.replace(["nan", "None", "", "NaN"], pd.NA)
    return cleaned


def ensure_book_page(df):
    book_page_col = find_best_column(df, ["book_page", "book/page"])
    book_col = find_best_column(df, ["book"])
    page_col = find_best_column(df, ["page"])

    if book_page_col:
        df["book_page"] = df[book_page_col]

    elif book_col and page_col:
        df["book_page"] = (
            df[book_col].astype(str).str.strip()
            + "/"
            + df[page_col].astype(str).str.strip()
        )
    else:
        df["book_page"] = ""

    return df


# ==============================
# CLEANING FUNCTIONS
# ==============================

def raw_data_load():
    return pd.read_csv(RAW_PATH)


def clean_fake_nulls(df):
    fake_nulls = ['', 'null', 'none', 'nan', "None",
                  'na', 'n/a', 'NaN', 'NAN', 'NULL']

    for col in df.columns:
        mask = df[col].astype(str).str.lower().isin(fake_nulls)
        df.loc[mask, col] = np.nan
    return df


def clean_spaces(df):
    for col in df.select_dtypes(include=['object']).columns:
        df[col] = df[col].apply(
            lambda x: re.sub(r'\s+', ' ', x).strip()
            if isinstance(x, str) else x
        )
    return df


def clean_process(df):
    df = clean_fake_nulls(df)
    df = clean_spaces(df)
    df = ensure_book_page(df)
    return df


# ==============================
# TRANSACTION PARTY
# ==============================

def create_transaction_party(df):
    final_rows = []

    for _, row in df.iterrows():
        grantors = str(row.get('grantor', '')).split("||")
        grantees = str(row.get('grantee', '')).split("||")

        for g in grantors:
            if g.strip():
                final_rows.append({
                    'instrument_no': row.get('instrument_no'),
                    'role': 'grantor',
                    'name': g.strip()
                })

        for r in grantees:
            if r.strip():
                final_rows.append({
                    'instrument_no': row.get('instrument_no'),
                    'role': 'grantee',
                    'name': r.strip()
                })

    return pd.DataFrame(final_rows)


# ==============================
# ✅ ADVANCED MAPPING PROCESS
# ==============================

def mapping_process(main_df):

    sales_df = pd.read_csv(MAPPING_PATH)

    # Ensure book_page
    main_df = ensure_book_page(main_df)
    sales_df = ensure_book_page(sales_df)

    # Normalize book_page
    main_df["clean"] = normalize(main_df["book_page"])
    sales_df["clean"] = normalize(sales_df["book_page"])

    # Detect instrument columns
    main_instr_col = find_best_column(main_df, ["instrument", "instrument_number", "instr"])
    sales_instr_col = find_best_column(sales_df, ["instrument", "instrument_number", "instr"])

    if main_instr_col:
        main_df["instr_clean"] = normalize_instrument(main_df[main_instr_col])
    else:
        main_df["instr_clean"] = pd.NA

    if sales_instr_col:
        sales_df["instr_clean"] = normalize_instrument(sales_df[sales_instr_col])
    else:
        sales_df["instr_clean"] = pd.NA

    # Build lookups
    lookup_clean = main_df.set_index("clean")[main_instr_col].to_dict()

    main_instr_df = main_df.dropna(subset=["instr_clean"]).drop_duplicates(subset=["instr_clean"])
    instr_lookup = main_instr_df.set_index("instr_clean")[main_instr_col].to_dict()

    # Step 1: book_page match
    sales_df["instrument_match"] = sales_df["clean"].map(lookup_clean)

    before_fallback = sales_df["instrument_match"].notna().sum()

    # Step 2: fallback instrument match
    unmatched_mask = (
        sales_df["instrument_match"].isna() &
        sales_df["instr_clean"].notna()
   )

    sales_df.loc[unmatched_mask, "instrument_match"] = (
        sales_df.loc[unmatched_mask, "instr_clean"]
        .map(instr_lookup)
    )

    after_fallback = sales_df["instrument_match"].notna().sum()

    matched_df = sales_df[sales_df["instrument_match"].notna()].copy()

    # Summary log
    print("\n===== MATCH SUMMARY =====")
    print("Total Sales:", len(sales_df))
    print("Matched:", len(matched_df))
    print("Recovered via instrument:", after_fallback - before_fallback)

    return matched_df


# ==============================
# STREAMLIT UI
# ==============================

st.title("🔥 Transaction Log Pipeline Controller")

if "df_raw" not in st.session_state:
    st.session_state.df_raw = None

if "df_clean" not in st.session_state:
    st.session_state.df_clean = None


# 1️⃣ Raw Load
if st.button("1️⃣ Raw Data Load"):
    st.session_state.df_raw = raw_data_load()
    st.success("Raw Data Loaded")
    st.write(st.session_state.df_raw.head())


# 2️⃣ Clean Process
if st.button("2️⃣ Clean Process"):
    if st.session_state.df_raw is not None:
        st.session_state.df_clean = clean_process(st.session_state.df_raw)
        st.success("Cleaning Completed")
        st.write(st.session_state.df_clean.head())
    else:
        st.error("Load Raw Data First")


# 3️⃣ Save Clean
if st.button("3️⃣ Save Clean File"):
    if st.session_state.df_clean is not None:
        st.session_state.df_clean.to_csv(CLEAN_MAIN_SAVE_PATH, index=False)
        st.success("Clean File Saved")
    else:
        st.error("Run Clean Process First")


# 4️⃣ Transaction Party
if st.button("4️⃣ Create Transaction Party"):
    if st.session_state.df_clean is not None:
        df_party = create_transaction_party(st.session_state.df_clean)
        df_party.to_csv(TRANSACTION_PARTY_SAVE_PATH, index=False)
        st.success("Transaction Party Created & Saved")
        st.write(df_party.head())
    else:
        st.error("Run Clean Process First")


# 5️⃣ Advanced Mapping Process
if st.button("5️⃣ Mapping Process"):
    if st.session_state.df_clean is not None:
        matched_df = mapping_process(st.session_state.df_clean)
        matched_df.to_csv(MERGED_SAVE_PATH, index=False)
        st.success("Mapping Completed & Saved")
        st.write(matched_df.head())
    else:
        st.error("Run Clean Process First")