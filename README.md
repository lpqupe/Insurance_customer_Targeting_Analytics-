# Insurance Customer Targeting Analytics

An end-to-end analytics solution that identifies insurance customers most likely to respond to a campaign, ranks leads within sales capacity, tests the commercial value of model-based targeting, deploys predictions through Streamlit, and communicates management actions through Power BI.

## Project overview

Broad insurance campaigns are expensive and typically produce low conversion rates. This project addresses the business question:

> Which customers should the insurance sales team prioritise to maximise policy conversions while reducing marketing costs?

The solution combines exploratory analysis, statistical testing, machine learning, profitability analysis, operational threshold selection, application deployment, and executive reporting.

## Dashboard preview

### Campaign overview

![Campaign overview](images/campaign_overview.png)

The first page summarises campaign reach and performance. Approximately 57,000 customers were scored, around 10,000 were selected for contact, the overall response rate was 12.3%, and the contacted group achieved a response rate of about 36.5%.

### Customer prioritisation

![Customer prioritisation](images/customer_prioritisation.png)

The second page shows how actual responders and response rates are concentrated in the highest-ranked tiers. The two highest-priority tiers contain about 11,000 customers, approximately 4,000 responders, and a combined response rate of 35.9%.

## Business findings

- The target is imbalanced: only about 12% of customers responded positively.
- Previously uninsured customers and customers with prior vehicle damage showed stronger response behaviour.
- XGBoost ranked responders more effectively than Logistic Regression, Decision Tree, and Random Forest.
- XGBoost achieved approximately 0.86 ROC-AUC and the strongest lift across the top 10%, 20%, and 30% contact groups.
- At the top 20%, XGBoost produced about a 36% response rate, captured approximately 58% of responders, and achieved 2.91x lift.
- A capacity-constrained strategy ranks all customers and selects the top 10,000 for contact.
- The operational probability boundary was estimated at approximately 77.5%.
- A one-sided two-proportion z-test found the selected group had a statistically significantly higher response rate than the non-selected group.

## Why the outliers were retained

Outliers were investigated rather than removed automatically. Age and Vintage contained no material outliers. Annual Premium contained legitimate but extreme high values that may represent commercially valuable customers.

Deleting those records could remove genuine high-value clients and make the model less representative of the real campaign population. The records were therefore retained and `log1p` was applied to Annual Premium to reduce right-skew and limit the influence of extreme values without discarding customer information.

The Streamlit application accepts the original `Annual_Premium` value and applies the same log transformation before prediction.

## Preprocessing and transformers

A Scikit-learn `ColumnTransformer` applies the appropriate preparation to each feature type:

- Numerical features are standardised.
- Categorical features are one-hot encoded.
- `handle_unknown="ignore"` prevents prediction failures when new categorical values appear.

The transformer and classifier are stored in one `Pipeline`. This ensures the same fitted preprocessing is used during training, testing, batch scoring, and deployment, reducing data leakage and training-serving inconsistencies.

## Model comparison and selection

| Model | Operational interpretation |
|---|---|
| Logistic Regression | Interpretable baseline with the highest recall, but more poor-quality leads. |
| Decision Tree | Easy to explain, but weaker ranking and lift. |
| Random Forest | Strong ensemble benchmark, slightly behind XGBoost. |
| XGBoost | Best overall ROC-AUC, F1, cross-validation performance, and lift. |

XGBoost was selected because the business requires a ranked lead list, not only class predictions. Its lift at fixed contact capacity showed that it consistently placed more actual responders near the top of the list.

## Understanding lift

Lift compares the response rate of a selected group with the baseline response rate:

```text
Lift = selected-group response rate / baseline response rate
```

A lift of 3.81x means model-selected customers were approximately 3.81 times as likely to respond as non-selected customers. Lift is not the same as accuracy and does not mean the response rate increased by 381 percentage points.

## Threshold, capacity, and profitability

A probability threshold determines minimum lead quality, while campaign capacity determines how many customers the sales team can contact. The project evaluated both:

- Higher thresholds improve lead quality and lift but capture fewer responders.
- Lower thresholds capture more responders but require more contacts and increase marketing cost.
- Ranking is used to enforce the exact 10,000-customer sales capacity when tied probabilities make a threshold imprecise.

Financial scenarios use an assumed contact cost of R50 and projected profit of R1,600 per successful conversion. These are decision-support assumptions, not guaranteed future returns.

## Streamlit application

The app supports:

- Single-customer response prediction.
- Batch CSV scoring.
- Probability-based customer ranking.
- Threshold and capacity decisions.
- Expected-value and campaign-profit projections.
- Downloadable prioritised customer lists.

Run it locally:

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
```

Use `sample_customers.csv` to test batch prediction.

## Repository structure

```text
.
├── app.py
├── requirements.txt
├── sample_customers.csv
├── xgboost_insurance_response_model_v2.joblib
├── xgboost_model_config_v2.joblib
├── notebooks/
│   └── insurance_customer_response_model.ipynb
├── dashboard/
│   └── Insurance_Customer_Targeting_Dashboard.pbix
├── docs/
│   └── methodology.md
└── images/
    ├── campaign_overview.png
    └── customer_prioritisation.png
```

## Technologies

- Python, Pandas, NumPy
- Scikit-learn pipelines and transformers
- XGBoost
- Statistical hypothesis testing
- Streamlit
- Power BI, Power Query, and DAX
- Git and GitHub

## Data and privacy

The full modelling dataset is not included. `sample_customers.csv` contains a small set of anonymised feature rows for application testing. Customer identifiers are used only to preserve ranked outputs and are excluded from model training.

## Limitations and next steps

- Financial projections depend on assumed costs and conversion value.
- Model performance should be monitored for drift after deployment.
- Predicted probabilities should be recalibrated when campaign behaviour changes.
- Future evaluation should include live campaign A/B testing and fairness monitoring.
- A public Streamlit URL can be added after deployment.

## Author

Lulu Qupe
Aspiring Data Analyst | Business Intelligence | Machine Learning
