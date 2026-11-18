"""Streamlit app: predict a home's ClosePrice with the tuned XGBoost model (xgb_fe) from notebook 05.

Run with: streamlit run app.py
"""

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.neighbors import BallTree

from model_store import DATA_DIR, load_model

MODEL_NAME = "xgb_fe"
TRAIN_PATH = DATA_DIR / "processed/sales_preprocessed_feature_engineered.csv"
RAW_DIR = DATA_DIR / "raw/csv"

# Must match scripts/build_feature_engineered_sales.py and 02_preprocessing.ipynb.
REFERENCE_YEAR = 2025
K_NEIGHBORS = 10
EARTH_RADIUS_KM = 6371
BED_BATH_RATIO_FALLBACK = 1.5
TEST_MONTH_INDEX = 12
CA_LAT = (32.0, 42.1)
CA_LON = (-124.5, -114.0)

LOCATION_ENCODED = ["City", "PostalCode", "HighSchoolDistrict", "SecondaryDistrict", "ElementaryDistrict"]
FLOORING_TYPES = ["Bamboo", "Brick", "Carpet", "Concrete", "Laminate", "Stone", "Tile", "Vinyl", "Wood"]
AMENITIES = {
    "PoolPrivateYN": "Private pool",
    "FireplaceYN": "Fireplace",
    "ViewYN": "View",
    "AttachedGarageYN": "Attached garage",
    "BasementYN": "Basement",
    "WaterfrontYN": "Waterfront",
    "NewConstructionYN": "New construction",
}


@st.cache_resource
def get_model():
    return load_model(MODEL_NAME)


@st.cache_resource
def get_training_data():
    """Training split features, defaults (medians), and a haversine BallTree over training homes."""
    train = pd.read_csv(TRAIN_PATH)
    train = train[train["split"] == "train"].drop(columns=["split"]).reset_index(drop=True)
    train.columns = train.columns.str.replace(r"[\[\]<>]", "_", regex=True)

    price = train.pop("ClosePrice")
    defaults = train.median()

    valid = train["Latitude"].between(*CA_LAT) & train["Longitude"].between(*CA_LON)
    homes = train[valid].reset_index(drop=True)
    homes_price = price[valid].reset_index(drop=True)
    homes_ppsf = (homes_price / homes["LivingArea"]).where(homes["LivingArea"] > 0)
    tree = BallTree(np.radians(homes[["Latitude", "Longitude"]].values), metric="haversine")

    location_cols = [
        c
        for c in train.columns
        if c.startswith("CountyOrParish_") or any(c.startswith(f"{name}_") for name in LOCATION_ENCODED)
    ]
    return {
        "defaults": defaults,
        "homes": homes,
        "log_price": np.log(homes_price.values),
        "ppsf": homes_ppsf.values,
        "tree": tree,
        "location_cols": location_cols,
    }


@st.cache_data
def get_zip_centroids():
    """Median coordinates and most common city of single-family sales in each ZIP code, from the raw CRMLS files."""
    frames = [
        pd.read_csv(path, usecols=["PostalCode", "City", "Latitude", "Longitude", "PropertySubType"], low_memory=False)
        for path in sorted(RAW_DIR.glob("*CRMLSSold*.csv"))
    ]
    raw = pd.concat(frames, ignore_index=True)
    raw = raw[
        (raw["PropertySubType"] == "SingleFamilyResidence")
        & raw["Latitude"].between(*CA_LAT)
        & raw["Longitude"].between(*CA_LON)
    ]
    raw["PostalCode"] = raw["PostalCode"].astype("string").str.extract(r"^(\d{5})")[0]
    return raw.dropna(subset=["PostalCode"]).groupby("PostalCode").agg(
        Latitude=("Latitude", "median"),
        Longitude=("Longitude", "median"),
        City=("City", lambda s: s.mode().iat[0] if s.notna().any() else ""),
        sales=("City", "size"),
    )


def location_features(data, lat, lon):
    """Neighbor features computed the same way as the training pipeline, plus the nearest home's location encodings."""
    dist, ind = data["tree"].query(np.radians([[lat, lon]]), k=K_NEIGHBORS)
    dist, ind = dist[0], ind[0]
    nearest = data["homes"].iloc[ind[0]]

    features = nearest[data["location_cols"]].copy()
    features["Latitude"] = lat
    features["Longitude"] = lon
    features["NbrLogPrice"] = np.median(data["log_price"][ind])
    features["NbrPricePerSqft"] = np.nanmedian(data["ppsf"][ind])
    features["NbrDistKm"] = dist[-1] * EARTH_RADIUS_KM
    county = next((c for c in data["location_cols"] if c.startswith("CountyOrParish_") and nearest[c] == 1), None)
    return features, dist[0] * EARTH_RADIUS_KM, county


def build_features(data, feature_names, location, home):
    row = data["defaults"].copy()
    row[location.index] = location

    row["LivingArea"] = home["living_area"]
    row["BedroomsTotal"] = home["beds"]
    row["BathroomsTotalInteger"] = home["baths"]
    row["LotSizeSquareFeet"] = home["lot_size"]
    row["LotSizeSquareFeet_missing"] = 0
    row["BedBathRatio"] = home["beds"] / home["baths"] if home["baths"] > 0 else BED_BATH_RATIO_FALLBACK

    row["YearBuilt"] = home["year_built"]
    row["YearBuilt_missing"] = 0
    row["PropertyAge"] = max(REFERENCE_YEAR - home["year_built"], 0)

    row["Stories"] = home["stories"]
    row["Stories_missing"] = 0
    row["Levels"] = home["levels"]
    row["Levels_missing"] = 0
    row["GarageSpaces"] = home["garage_spaces"]
    row["GarageSpaces_missing"] = 0
    row["ParkingTotal"] = home["parking_total"]
    row["ParkingTotal_missing"] = 0

    row["AssociationFeeMonthly"] = home["hoa_fee"]
    row["AssociationFeeMonthly_missing"] = int(home["hoa_fee"] == 0)

    for col in AMENITIES:
        row[col] = int(home[col])
        if f"{col}_missing" in row.index:
            row[f"{col}_missing"] = 0

    for floor in FLOORING_TYPES + ["SeeRemarks"]:
        row[f"Flooring_{floor}"] = int(floor in home["flooring"])
    row["Flooring_missing"] = int(not home["flooring"])

    row["month"] = TEST_MONTH_INDEX
    return pd.DataFrame([row[feature_names]]).astype(float)


st.set_page_config(page_title="IDX Home Price Predictor", page_icon="🏠", layout="wide")
st.title("Home price predictor")
st.write(
    "Estimates a single-family home's sale price with the tuned XGBoost model from notebook 05. "
    "Location features (city, ZIP and school-district encodings, county, nearby sales) are derived "
    "from the home's coordinates using the training data."
)

model = get_model()
data = get_training_data()
defaults = data["defaults"]
feature_names = model.get_booster().feature_names

st.subheader("Location")
location_mode = st.radio("Locate the home by", ["ZIP code", "Latitude / longitude"], horizontal=True)

with st.form("home"):
    if location_mode == "ZIP code":
        zip_code = st.text_input("ZIP code", value="91711", max_chars=5)
    else:
        loc1, loc2 = st.columns(2)
        lat = loc1.number_input("Latitude", min_value=CA_LAT[0], max_value=CA_LAT[1], value=34.0522, format="%.5f")
        lon = loc2.number_input("Longitude", min_value=CA_LON[0], max_value=CA_LON[1], value=-118.2437, format="%.5f")

    st.subheader("Size")
    size1, size2, size3, size4 = st.columns(4)
    living_area = size1.number_input("Living area (sq ft)", 100, 5639, int(defaults["LivingArea"]), step=50)
    lot_size = size2.number_input("Lot size (sq ft)", 0, 200_000, int(defaults["LotSizeSquareFeet"]), step=500)
    beds = size3.number_input("Bedrooms", 0, 6, int(defaults["BedroomsTotal"]))
    baths = size4.number_input("Bathrooms", 0, 6, int(defaults["BathroomsTotalInteger"]))

    st.subheader("Structure")
    s1, s2, s3, s4, s5 = st.columns(5)
    year_built = s1.number_input("Year built", 1900, REFERENCE_YEAR, int(defaults["YearBuilt"]))
    stories = s2.selectbox("Stories", [1, 2], index=0)
    levels = s3.selectbox("Levels", [1.0, 1.5, 2.0, 3.0], index=0)
    garage_spaces = s4.number_input("Garage spaces", 0.0, 4.0, float(defaults["GarageSpaces"]), step=0.5)
    parking_total = s5.number_input("Total parking spaces", 0.0, 11.0, float(defaults["ParkingTotal"]), step=0.5)
    hoa_fee = st.number_input("HOA fee per month ($, 0 if none)", 0, 1000, 0, step=10)

    st.subheader("Amenities")
    amenity_cols = st.columns(len(AMENITIES))
    amenities = {
        col: box.checkbox(label, value=bool(defaults[col] >= 0.5))
        for box, (col, label) in zip(amenity_cols, AMENITIES.items())
    }
    flooring = st.multiselect("Flooring (leave empty if unknown)", FLOORING_TYPES)

    submitted = st.form_submit_button("Predict price", type="primary")

if submitted:
    if location_mode == "ZIP code":
        zips = get_zip_centroids()
        if zip_code not in zips.index:
            st.error(f"No single-family sales found for ZIP code {zip_code}. Try a nearby ZIP or enter coordinates.")
            st.stop()
        lat, lon = zips.loc[zip_code, ["Latitude", "Longitude"]]
        st.caption(f"ZIP {zip_code} ({zips.loc[zip_code, 'City']}): centered at {lat:.4f}, {lon:.4f}")

    location, nearest_km, county = location_features(data, lat, lon)
    home = dict(
        living_area=living_area,
        lot_size=lot_size,
        beds=beds,
        baths=baths,
        year_built=year_built,
        stories=stories,
        levels=levels,
        garage_spaces=garage_spaces,
        parking_total=parking_total,
        hoa_fee=hoa_fee,
        flooring=flooring,
        **amenities,
    )
    X = build_features(data, feature_names, location, home)
    price = float(np.exp(model.predict(X)[0]))

    result, context = st.columns([1, 2])
    with result:
        st.metric("Predicted sale price", f"${price:,.0f}")
        st.caption("On the held-out test set, the typical prediction is within about 7.3% of the actual price (MdAPE).")
    with context:
        st.write(
            f"**County:** {county.removeprefix('CountyOrParish_') if county else 'unknown'}  \n"
            f"**Median price of the {K_NEIGHBORS} nearest sales:** ${np.exp(location['NbrLogPrice']):,.0f}  \n"
            f"**Median $/sq ft nearby:** ${location['NbrPricePerSqft']:,.0f}  \n"
            f"**Nearest training sale:** {nearest_km:.2f} km away"
        )
        if nearest_km > 5:
            st.warning("There are few sales near this location, so the location features are less reliable.")
    st.map(pd.DataFrame({"lat": [lat], "lon": [lon]}), zoom=11, height=300)
