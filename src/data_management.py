# Adapted from Code Institute Churnometer walkthrough
import streamlit as st
import pandas as pd
import joblib

@st.cache_data
def load_house_prices_data():
    df = pd.read_csv("outputs/datasets/collection/HousePricesRecords.csv")
    return df


@st.cache_data
def load_inherited_houses_data():
    df = pd.read_csv("outputs/datasets/collection/InheritedHouses.csv")
    return df


def load_pkl_file(file_path):
    return joblib.load(filename=file_path)


