# Retail Late-Delivery Risk Dashboard with Azure AI Foundry Agent

An ML-powered Retail Late-Delivery Risk Dashboard built using Python, Scikit-learn, Streamlit, and Azure AI Foundry.

The application evaluates order-level late-delivery risk using information available when an order is placed. It classifies orders into **High, Medium, and Low risk categories** and integrates an Azure AI Foundry Agent to generate contextual explanations, actionable recommendations, and business insights.

## Key Features

- **ML-Based Risk Assessment:** Predicts late-delivery risk using a trained Scikit-learn model.
- **Risk Classification:** Categorizes orders into High, Medium, and Low risk bands.
- **Interactive Dashboard:** Provides order-level risk analysis and business insights through four dashboard tabs.
- **Azure AI Foundry Agent:** Generates contextual explanations and recommendations based on the application's risk information.
- **Business Analytics:** Includes state-level statistics, monthly trends, feature importance, and model evaluation information.
- **Reusable Scoring Module:** Separates prediction logic from the user interface.

## Technology Stack

| Component | Technology |
|---|---|
| Programming Language | Python |
| Machine Learning | Scikit-learn |
| Data Processing | Pandas, NumPy |
| Frontend | Streamlit |
| AI Agent | Azure AI Foundry |
| LLM Deployment | GPT-5-mini |
| Authentication | Azure Identity |
| Model Storage | Joblib |
| Version Control | GitHub |

## Project Structure

```text
retail_late_delivery_app_agent_test/
│
├── app.py
├── scoring.py
├── llm_helper.py
├── requirements.txt
├── README.md
├── test_scoring.py
├── test_agent_connection.py
├── .gitignore
│
└── app_assets/
    ├── hgb_late_model_v2.joblib
    ├── app_config.json
    ├── model_card.json
    ├── feature_importance_v2.csv
    ├── eval_gain_test.csv
    ├── eval_gain_valid.csv
    ├── eval_policy.csv
    ├── monthly_stats.csv
    ├── state_stats.csv
    ├── risk_band_track_record.csv
    ├── zip_loc.csv
    └── README.txt
```

## Machine Learning Model

The application uses a trained late-delivery classification model developed using the Olist Brazilian E-Commerce dataset.

The model evaluates order-level information available at order placement to identify potential late-delivery risks.

**Risk Categories:**
- High Risk
- Medium Risk
- Low Risk

**Model Performance:**
- Approximate rolling AUC: 0.70
- The model score represents relative risk ranking, not a calibrated probability.

> **Disclaimer:** This application supports operational decision-making. It does not guarantee delivery outcomes or provide a precise forecast.

## Azure AI Foundry Agent

The application integrates an Azure AI Foundry Agent to provide natural-language explanations of delivery risks.

The agent helps interpret risk information and generate contextual recommendations for business users.

**Agent Configuration:**
- Platform: Azure AI Foundry
- Agent: `retail-delivery-risk-agent`
- Model deployment: GPT-5-mini
- Authentication: Azure Identity / DefaultAzureCredential

## Local Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/Anish7718/retail-late-delivery-risk-foundry-agent.git
cd retail-late-delivery-risk-foundry-agent
```

### 2. Install Dependencies

Python 3.10–3.13 is recommended.

```bash
python -m pip install -r requirements.txt
```

Keep Scikit-learn version `1.7.2` consistent with the model training environment.

### 3. Configure Azure Authentication

Install Azure CLI and sign in:

```bash
az login
```

Make sure the signed-in Azure identity has the required permissions to access the Azure AI Foundry project and agent.

### 4. Run the Scoring Test

```bash
python test_scoring.py
```

Expected output:

```text
ALL SMOKE TESTS PASSED
```

### 5. Test Azure AI Foundry Connection

```bash
python test_agent_connection.py
```

### 6. Launch the Dashboard

```bash
python -m streamlit run app.py
```

Open the local URL displayed in the terminal.

## Repository Assets

The `app_assets/` directory contains the trained model, model configuration, evaluation outputs, and supporting business analytics files required by the dashboard.

No raw Olist dataset is included in the repository.

## Security

- Never commit API keys, access tokens, passwords, or credentials.
- Keep `.streamlit/secrets.toml` out of version control.
- Do not upload `.env` files or local authentication credentials.
- Use secure environment variables or the hosting platform's secrets management for deployment.

## Future Improvements

- Deploy the dashboard to a cloud hosting platform.
- Add automated model monitoring.
- Improve model performance and calibration.
- Expand AI-generated business recommendations.
- Integrate additional operational analytics.

## Author

**Anish Kumar**

MCA — Artificial Intelligence & Machine Learning

Chandigarh University

GitHub: https://github.com/Anish7718

---

*This project demonstrates the integration of machine learning, business analytics, and Azure AI Foundry Agents for retail delivery-risk assessment.*
