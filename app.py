from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st


# =========================================================
# 1. PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="Insurance Customer Response Predictor",
    page_icon="📊",
    layout="wide"
)


# =========================================================
# 2. FILE PATHS
# =========================================================

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = (
    BASE_DIR /
    "xgboost_insurance_response_model_v2.joblib"
)

CONFIG_PATH = (
    BASE_DIR /
    "xgboost_model_config_v2.joblib"
)


# =========================================================
# 3. LOAD MODEL AND CONFIGURATION
# =========================================================

@st.cache_resource
def load_artifacts():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model file not found: {MODEL_PATH}"
        )

    if not CONFIG_PATH.exists():
        raise FileNotFoundError(
            f"Configuration file not found: {CONFIG_PATH}"
        )

    model = joblib.load(MODEL_PATH)
    config = joblib.load(CONFIG_PATH)

    return model, config


try:
    model, config = load_artifacts()

except Exception as error:

    st.error("The model files could not be loaded.")

    st.code(str(error))

    st.info(
        "Place the model and configuration files in the "
        "same folder as app.py."
    )

    st.stop()


# =========================================================
# 4. MODEL SETTINGS
# =========================================================

SELECTED_THRESHOLD = config.get(
    "selected_threshold",
    0.775
)

TARGET_CAPACITY = config.get(
    "target_capacity",
    10000
)

CONTACT_COST = config.get(
    "contact_cost",
    50
)

PROFIT_PER_RESPONSE = config.get(
    "profit_per_response",
    1600
)

FEATURE_COLUMNS = config["feature_columns"]


# =========================================================
# 5. DATA PREPARATION FUNCTION
# =========================================================

def prepare_features(data):

    prepared_data = data.copy()

    # Create the log-transformed premium expected by the model
    if "Annual_Premium_Log" not in prepared_data.columns:

        if "Annual_Premium" not in prepared_data.columns:

            raise ValueError(
                "The data must contain an "
                "'Annual_Premium' column."
            )

        if (
            prepared_data["Annual_Premium"] < 0
        ).any():

            raise ValueError(
                "Annual Premium cannot contain negative values."
            )

        prepared_data["Annual_Premium_Log"] = np.log1p(
            prepared_data["Annual_Premium"]
        )

    # Annual_Premium is not used directly by the model
    if "Annual_Premium" in prepared_data.columns:

        prepared_data = prepared_data.drop(
            columns=["Annual_Premium"]
        )

    missing_columns = [
        column
        for column in FEATURE_COLUMNS
        if column not in prepared_data.columns
    ]

    if missing_columns:

        raise ValueError(
            "Missing model columns: "
            + ", ".join(missing_columns)
        )

    # Use the exact feature names and order used during training
    prepared_data = prepared_data[
        FEATURE_COLUMNS
    ]

    return prepared_data


# =========================================================
# 6. HEADER
# =========================================================

st.title("Insurance Customer Response Predictor")

st.write(
    "This application uses the final XGBoost model to "
    "rank customers according to their likelihood of "
    "responding positively to an insurance offer."
)


# =========================================================
# 7. MODEL INFORMATION
# =========================================================

with st.sidebar:

    st.header("Model configuration")

    st.metric(
        "Selected model",
        config.get("model_name", "XGBoost")
    )

    st.metric(
        "Probability threshold",
        f"{SELECTED_THRESHOLD:.1%}"
    )

    st.metric(
        "Sales capacity",
        f"{TARGET_CAPACITY:,} clients"
    )

    st.metric(
        "Contact cost",
        f"R{CONTACT_COST:,.2f}"
    )

    st.metric(
        "Profit per response",
        f"R{PROFIT_PER_RESPONSE:,.2f}"
    )

    st.caption(
        "The threshold identifies high-potential clients. "
        "For batch campaigns, final selection is limited "
        "to the highest-ranked clients within capacity."
    )


# =========================================================
# 8. APPLICATION TABS
# =========================================================

single_tab, batch_tab = st.tabs([
    "Single-customer prediction",
    "Batch customer prioritisation"
])


# =========================================================
# 9. SINGLE CUSTOMER PREDICTION
# =========================================================

with single_tab:

    st.subheader("Enter customer information")

    with st.form("single_customer_form"):

        column_1, column_2, column_3 = st.columns(3)

        with column_1:

            customer_id = st.text_input(
                "Customer ID",
                value="New Customer"
            )

            gender = st.selectbox(
                "Gender",
                ["Male", "Female"]
            )

            age = st.number_input(
                "Age",
                min_value=18,
                max_value=100,
                value=40,
                step=1
            )

            driving_license = st.selectbox(
                "Driving licence",
                options=[1, 0],
                format_func=lambda value:
                    "Yes" if value == 1 else "No"
            )

        with column_2:

            region_code = st.number_input(
                "Region code",
                min_value=0,
                max_value=100,
                value=28,
                step=1
            )

            previously_insured = st.selectbox(
                "Previously insured",
                options=[0, 1],
                format_func=lambda value:
                    "Yes" if value == 1 else "No"
            )

            vehicle_age = st.selectbox(
                "Vehicle age",
                [
                    "< 1 Year",
                    "1-2 Year",
                    "> 2 Years"
                ]
            )

            vehicle_damage = st.selectbox(
                "Previous vehicle damage",
                ["Yes", "No"]
            )

        with column_3:

            annual_premium = st.number_input(
                "Annual premium (R)",
                min_value=0.0,
                value=30000.0,
                step=500.0
            )

            policy_sales_channel = st.number_input(
                "Policy sales channel",
                min_value=1,
                max_value=200,
                value=152,
                step=1
            )

            vintage = st.number_input(
                "Customer vintage in days",
                min_value=0,
                max_value=500,
                value=150,
                step=1
            )

        predict_button = st.form_submit_button(
            "Predict customer response",
            type="primary"
        )

    if predict_button:

        customer_data = pd.DataFrame({
            "Gender": [gender],
            "Age": [age],
            "Driving_License": [driving_license],
            "Region_Code": [region_code],
            "Previously_Insured": [previously_insured],
            "Vehicle_Age": [vehicle_age],
            "Vehicle_Damage": [vehicle_damage],
            "Annual_Premium": [annual_premium],
            "Policy_Sales_Channel": [
                policy_sales_channel
            ],
            "Vintage": [vintage]
        })

        try:

            model_input = prepare_features(
                customer_data
            )

            response_probability = (
                model.predict_proba(
                    model_input
                )[0, 1]
            )

            meets_threshold = (
                response_probability
                >= SELECTED_THRESHOLD
            )

            expected_value = (
                response_probability *
                PROFIT_PER_RESPONSE
                - CONTACT_COST
            )

            result_column_1, result_column_2, result_column_3 = (
                st.columns(3)
            )

            result_column_1.metric(
                "Response probability",
                f"{response_probability:.2%}"
            )

            result_column_2.metric(
                "Selected for contact",
                "Yes" if meets_threshold else "No"
            )

            result_column_3.metric(
                "Expected net value",
                f"R{expected_value:,.2f}"
            )

            if meets_threshold:

                st.success(
                    f"Customer {customer_id} meets the "
                    f"{SELECTED_THRESHOLD:.1%} operational "
                    "threshold and should be prioritised."
                )

            else:

                st.warning(
                    f"Customer {customer_id} does not meet "
                    f"the {SELECTED_THRESHOLD:.1%} threshold."
                )

        except Exception as error:

            st.error(
                f"Prediction could not be completed: {error}"
            )


# =========================================================
# 10. BATCH CUSTOMER PRIORITISATION
# =========================================================

with batch_tab:

    st.subheader("Upload customer data")

    st.write(
        "Upload a CSV file containing the original customer "
        "features. The application will calculate response "
        "probabilities, rank customers and select clients "
        "within the company’s sales capacity."
    )

    required_upload_columns = [
        "Gender",
        "Age",
        "Driving_License",
        "Region_Code",
        "Previously_Insured",
        "Vehicle_Age",
        "Vehicle_Damage",
        "Annual_Premium",
        "Policy_Sales_Channel",
        "Vintage"
    ]

    with st.expander("Required CSV columns"):

        st.write(required_upload_columns)

    uploaded_file = st.file_uploader(
        "Upload customer CSV",
        type=["csv"]
    )

    if uploaded_file is not None:

        try:

            uploaded_data = pd.read_csv(
                uploaded_file
            )

            st.write(
                f"Uploaded customers: "
                f"{len(uploaded_data):,}"
            )

            missing_upload_columns = [
                column
                for column in required_upload_columns
                if column not in uploaded_data.columns
            ]

            if missing_upload_columns:

                raise ValueError(
                    "Uploaded file is missing: "
                    + ", ".join(missing_upload_columns)
                )

            if "clients_ID" in uploaded_data.columns:

                customer_ids = (
                    uploaded_data["clients_ID"]
                    .copy()
                )

            elif "id" in uploaded_data.columns:

                customer_ids = (
                    uploaded_data["id"]
                    .copy()
                )

            else:

                customer_ids = pd.Series(
                    range(1, len(uploaded_data) + 1),
                    name="clients_ID"
                )

            batch_features = prepare_features(
                uploaded_data
            )

            probabilities = model.predict_proba(
                batch_features
            )[:, 1]

            results = pd.DataFrame({
                "clients_ID": customer_ids.to_numpy(),
                "Response_Probability": probabilities
            })

            # Keep original annual premium for reporting
            results["Annual_Premium"] = (
                uploaded_data[
                    "Annual_Premium"
                ].to_numpy()
            )

            # Rank customers by probability
            results = (
                results
                .sort_values(
                    "Response_Probability",
                    ascending=False
                )
                .reset_index(drop=True)
            )

            results["Customer_Rank"] = (
                results.index + 1
            )

            # Threshold-based decision
            results["Meets_Threshold"] = (
                results["Response_Probability"]
                >= SELECTED_THRESHOLD
            )

            # Capacity-based selection
            actual_capacity = min(
                TARGET_CAPACITY,
                len(results)
            )

            results["Selected_For_Contact"] = (
                results["Customer_Rank"]
                <= actual_capacity
            )

            # Priority levels
            high_capacity = min(
                5000,
                actual_capacity
            )

            results["Priority_Level"] = (
                "Not Selected"
            )

            results.loc[
                results["Customer_Rank"]
                <= actual_capacity,
                "Priority_Level"
            ] = "Medium"

            results.loc[
                results["Customer_Rank"]
                <= high_capacity,
                "Priority_Level"
            ] = "High"

            # Expected value per customer
            results["Expected_Net_Value"] = (
                results["Response_Probability"]
                * PROFIT_PER_RESPONSE
                - CONTACT_COST
            )

            selected_results = results[
                results["Selected_For_Contact"]
            ].copy()

            estimated_responses = (
                selected_results[
                    "Response_Probability"
                ].sum()
            )

            total_contact_cost = (
                len(selected_results)
                * CONTACT_COST
            )

            estimated_gross_profit = (
                estimated_responses
                * PROFIT_PER_RESPONSE
            )

            estimated_net_profit = (
                estimated_gross_profit
                - total_contact_cost
            )

            average_probability = (
                selected_results[
                    "Response_Probability"
                ].mean()
            )

            # Dashboard KPIs
            kpi_1, kpi_2, kpi_3, kpi_4 = (
                st.columns(4)
            )

            kpi_1.metric(
                "Clients selected",
                f"{len(selected_results):,}"
            )

            kpi_2.metric(
                "Average probability",
                f"{average_probability:.2%}"
            )

            kpi_3.metric(
                "Estimated responses",
                f"{estimated_responses:,.0f}"
            )

            kpi_4.metric(
                "Projected net profit",
                f"R{estimated_net_profit:,.2f}"
            )

            st.subheader("Financial projection")

            financial_summary = pd.DataFrame({
                "Measure": [
                    "Clients selected",
                    "Contact cost per client",
                    "Total contact cost",
                    "Profit per response",
                    "Estimated responses",
                    "Estimated gross profit",
                    "Estimated net profit"
                ],
                "Result": [
                    f"{len(selected_results):,}",
                    f"R{CONTACT_COST:,.2f}",
                    f"R{total_contact_cost:,.2f}",
                    f"R{PROFIT_PER_RESPONSE:,.2f}",
                    f"{estimated_responses:,.0f}",
                    f"R{estimated_gross_profit:,.2f}",
                    f"R{estimated_net_profit:,.2f}"
                ]
            })

            st.dataframe(
                financial_summary,
                use_container_width=True,
                hide_index=True
            )

            st.subheader("Prioritised customer list")

            display_results = results.copy()

            display_results[
                "Response_Probability"
            ] = display_results[
                "Response_Probability"
            ].map(lambda value: f"{value:.2%}")

            display_results[
                "Expected_Net_Value"
            ] = display_results[
                "Expected_Net_Value"
            ].map(
                lambda value: f"R{value:,.2f}"
            )

            st.dataframe(
                display_results.head(
                    actual_capacity
                ),
                use_container_width=True,
                hide_index=True
            )

            output_csv = results.to_csv(
                index=False
            ).encode("utf-8")

            st.download_button(
                label="Download prioritised customer list",
                data=output_csv,
                file_name=(
                    "xgboost_customer_priority_report.csv"
                ),
                mime="text/csv"
            )

        except Exception as error:

            st.error(
                f"The uploaded file could not be processed: "
                f"{error}"
            )


# =========================================================
# 11. FOOTER
# =========================================================

st.divider()

st.caption(
    "Model: XGBoost | Threshold: "
    f"{SELECTED_THRESHOLD:.1%} | "
    f"Sales capacity: {TARGET_CAPACITY:,} clients | "
    f"Contact cost: R{CONTACT_COST:,.2f} | "
    f"Profit per response: R{PROFIT_PER_RESPONSE:,.2f}"
)