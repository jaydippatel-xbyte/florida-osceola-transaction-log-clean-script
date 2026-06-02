import streamlit as st
import pandas as pd
import numpy as np
import os
import re

# ==============================
# CONFIG
# ==============================

RAW_PATH = r"D:\Transaction_log_files\Florida_Osceola_Transaction Log\Raw_Data\us_fl_12097_data_trxlog_main_bronze_20260317.csv"
MAPPING_PATH = r"D:\Transaction_log_files\Florida_Osceola_Transaction Log\Mapping\mapping_file.csv"


OUTPUT_FOLDER = r"D:\Transaction_log_files\Florida_Osceola_Transaction Log\Cleaned_data_process_1"

os.makedirs(OUTPUT_FOLDER, exist_ok=True)

TRANSACTION_PARTY_SAVE_PATH = os.path.join(OUTPUT_FOLDER, "transaction_party.csv")
CLEAN_MAIN_SAVE_PATH = os.path.join(OUTPUT_FOLDER, "clean_main.csv")
MERGED_SAVE_PATH = os.path.join(OUTPUT_FOLDER, "merged_output.csv")


# ==============================
# FUNCTIONS
# ==============================

def raw_data_load():
    df = pd.read_csv(RAW_PATH)
    return df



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

    if 'book_page' in df.columns:
        df[['book','page']] = df['book_page'].str.split('_', expand=True)

    df = clean_spaces(df)
    return df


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


def mapping_process(clean_df):
    df_map = pd.read_csv(MAPPING_PATH)

    merged = df_map.merge(
        clean_df[['book_page','instrument_no']],
        on='book_page',
        how='left'
    )
    return merged


# ==============================
# STREAMLIT UI
# ==============================

st.title("🔥 Transaction Log Pipeline Controller")

if "df_raw" not in st.session_state:
    st.session_state.df_raw = None

if "df_clean" not in st.session_state:
    st.session_state.df_clean = None


# ------------------------------
# BUTTON 1: RAW LOAD
# ------------------------------

if st.button("1️⃣ Raw Data Load"):
    st.session_state.df_raw = raw_data_load()
    st.success("Raw Data Loaded")
    st.write(st.session_state.df_raw.head())




# ------------------------------
# BUTTON 2: CLEAN PROCESS
# ------------------------------

if st.button("2️⃣ Clean Process"):
    if st.session_state.df_raw is not None:
        st.session_state.df_clean = clean_process(st.session_state.df_raw)
        st.success("Cleaning Completed")
        st.write(st.session_state.df_clean.head())
    else:
        st.error("Load Raw Data First")


# ------------------------------
# BUTTON 3: SAVE CLEAN
# ------------------------------

if st.button("3️⃣ Save Clean File"):
    if st.session_state.df_clean is not None:
        st.session_state.df_clean.to_csv(CLEAN_MAIN_SAVE_PATH, index=False)
        st.success("Clean File Saved")
    else:
        st.error("Run Clean Process First")


# ------------------------------
# BUTTON 4: Transaction Party
# ------------------------------

if st.button("4️⃣ Create Transaction Party"):
    if st.session_state.df_clean is not None:
        df_party = create_transaction_party(st.session_state.df_clean)
        df_party.to_csv(TRANSACTION_PARTY_SAVE_PATH, index=False)
        st.success("Transaction Party Created & Saved")
        st.write(df_party.head())
    else:
        st.error("Run Clean Process First")


# ------------------------------
# BUTTON 5: Mapping Process
# ------------------------------

if st.button("5️⃣ Mapping Process"):
    if st.session_state.df_clean is not None:
        merged = mapping_process(st.session_state.df_clean)
        merged.to_csv(MERGED_SAVE_PATH, index=False)
        st.success("Mapping Completed & Saved")
        st.write(merged.head())
    else:
        st.error("Run Clean Process First")