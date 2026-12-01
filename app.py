"""
Retail Late-Delivery Risk Dashboard

Run:
    streamlit run app.py

Required files:
    app_assets/
    scoring.py
    requirements.txt
"""

# ============================================================
# 1. IMPORTS
# ============================================================

from pathlib import Path
import json
import os

import pandas as pd
import streamlit as st

from scoring import (
    DAY_NAMES,
    band_track_record,
    load_assets,
    score_order,
    validate_inputs,
    zip_distance_km
)


# ============================================================
# 2. AZURE AI FOUNDRY AGENT CONFIGURATION
# ============================================================

# Existing Azure AI Foundry project and saved Agent.
FOUNDRY_PROJECT_ENDPOINT = (
    "https://retail-foundry-2-resource.services.ai.azure.com/"
    "api/projects/retail-foundry-2"
)
FOUNDRY_AGENT_NAME = "retail-delivery-risk-agent"

# Optional local Azure CLI path. Used only when Service Principal
# credentials are not configured.
AZURE_CLI_BIN = Path(
    os.getenv(
        "AZURE_CLI_BIN",
        r"E:\\AzureCLI\\azure-cli-2.94.0-x64\\bin"
    )
)

if AZURE_CLI_BIN.is_dir():
    os.environ["PATH"] = (
        str(AZURE_CLI_BIN)
        + os.pathsep
        + os.environ.get("PATH", "")
    )


def _read_setting(name):
    """
    Read a setting from environment variables first, then Streamlit
    secrets. Values are never displayed in the application.
    """
    value = os.getenv(name)

    if value:
        return value.strip()

    try:
        value = st.secrets[name]
    except Exception:
        value = None

    if value is None:
        return None

    value = str(value).strip()
    return value or None


def _create_foundry_credential():
    """
    Cloud:
        Use Service Principal credentials stored in Streamlit Secrets.

    Local:
        Fall back to the Azure CLI identity after `az login`.

    Required Streamlit Secrets for cloud deployment:
        AZURE_TENANT_ID
        AZURE_CLIENT_ID
        AZURE_CLIENT_SECRET
    """
    from azure.identity import ClientSecretCredential, AzureCliCredential

    tenant_id = _read_setting("AZURE_TENANT_ID")
    client_id = _read_setting("AZURE_CLIENT_ID")
    client_secret = _read_setting("AZURE_CLIENT_SECRET")

    configured = [tenant_id, client_id, client_secret]

    # Avoid silently using a different identity if the Service
    # Principal configuration is only partially provided.
    if any(configured) and not all(configured):
        raise RuntimeError(
            "Incomplete Service Principal configuration. "
            "Set AZURE_TENANT_ID, AZURE_CLIENT_ID and "
            "AZURE_CLIENT_SECRET together."
        )

    if all(configured):
        credential = ClientSecretCredential(
            tenant_id=tenant_id,
            client_id=client_id,
            client_secret=client_secret
        )
        return credential, "Service Principal"

    # Local development fallback: use the identity authenticated
    # with Azure CLI (`az login`).
    return AzureCliCredential(), "Azure CLI"


# ============================================================
# 3. FOUNDRY AGENT FUNCTION
# ============================================================

def _json_safe(value):
    """Convert nested values to strict JSON-safe Python values."""
    import math

    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if hasattr(value, "item"):
        try:
            value = value.item()
        except (ValueError, TypeError):
            pass
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


def explain_order_with_foundry_agent(
    risk_score,
    risk_band,
    order_context
):
    """
    Send ML prediction and order details to the saved
    Azure AI Foundry Agent.

    Returns:
        (response_text, response_source)
    """

    try:

        from azure.ai.projects import AIProjectClient

        user_message = (
            "Analyze this late-delivery risk prediction from the "
            "ML model.\n\n"

            "Important instructions:\n"
            "- Treat the score as a model score, not a guaranteed "
            "probability.\n"
            "- Do not change the supplied risk band.\n"
            "- Use only the supplied order information.\n"
            "- Distinguish facts from reasonable inferences.\n"
            "- Do not invent missing information.\n"
            "- Provide practical business recommendations.\n\n"

            f"ML model score: {float(risk_score):.4f}\n"

            f"ML risk band: {risk_band}\n\n"

            "Order information:\n"

            + json.dumps(
                _json_safe(order_context),
                ensure_ascii=False,
                allow_nan=False,
                default=str
            )
        )

        # Use Service Principal credentials in Streamlit Cloud.
        # If they are not configured, use the local Azure CLI login.
        credential, auth_source = _create_foundry_credential()

        with (
            credential,
            AIProjectClient(
                endpoint=FOUNDRY_PROJECT_ENDPOINT,
                credential=credential,
                allow_preview=True
            ) as project_client
        ):

            # Connect to the saved Foundry Agent.

            openai_client = project_client.get_openai_client(
                agent_name=FOUNDRY_AGENT_NAME
            )

            # Create a conversation for this request.

            conversation = openai_client.conversations.create()

            # Send order details to the agent.

            response = openai_client.responses.create(

                conversation=conversation.id,

                input=[
                    {
                        "role": "user",
                        "content": user_message
                    }
                ]
            )

            answer = (
                getattr(response, "output_text", "") or ""
            ).strip()

            if not answer:

                return None, "error:empty-agent-response"

            return answer, "Azure AI Foundry Agent"

    except Exception as exc:

        # Do not expose credentials or tokens.

        return None, f"error:{type(exc).__name__}"


# ============================================================
# 4. LOCAL FALLBACK FUNCTION
# ============================================================

def build_rule_based_fallback(
    risk_score,
    risk_band,
    order_context
):
    """
    Local fallback if Azure AI Foundry Agent is unavailable.
    """

    lines = [

        (
            f"The ML model assigned this order a "
            f"{str(risk_band).lower()} late-delivery risk band "
            f"(model score {float(risk_score):.3f})."
        ),

        (
            "The score is a model output, "
            "not a guaranteed probability."
        )
    ]

    if order_context:

        lines.append(
            "Order information supplied to the model:"
        )

        for name, value in order_context.items():

            lines.append(
                f"- {name}: {value}"
            )

    lines.append(

        "The Azure AI Foundry Agent could not be reached. "
        "This is a basic local fallback rather than "
        "an AI-generated analysis."
    )

    return "\n".join(lines)


# ============================================================
# 5. APP CONFIGURATION
# ============================================================

ASSET_DIR = Path(__file__).parent / "app_assets"

MIN_STATE_ORDERS = 200

st.set_page_config(

    page_title="Late Delivery Risk",

    page_icon="📦",

    layout="wide"
)


# ============================================================
# 6. FOUNDRY AGENT CONNECTION DIAGNOSTICS
# ============================================================

with st.expander(

    "🔎 Azure AI Foundry Agent connection details",

    expanded=False

):

    st.write(
        "Project endpoint configured:",
        bool(FOUNDRY_PROJECT_ENDPOINT)
    )

    st.write(
        "Agent name:",
        FOUNDRY_AGENT_NAME
    )

    configured_sp = all(
        _read_setting(name)
        for name in (
            "AZURE_TENANT_ID",
            "AZURE_CLIENT_ID",
            "AZURE_CLIENT_SECRET"
        )
    )

    st.write(
        "Authentication mode:",
        "Service Principal (Streamlit Secrets / environment)"
        if configured_sp
        else "Azure CLI (local development)"
    )

    if not configured_sp:
        st.write(
            "Azure CLI path available:",
            AZURE_CLI_BIN.is_dir()
        )


# ============================================================
# 7. LOAD MODEL ASSETS
# ============================================================

@st.cache_resource
def get_assets():

    return load_assets(ASSET_DIR)


try:

    A = get_assets()

except Exception as e:

    st.error(
        f"Could not load app_assets: {e}"
    )

    st.info(

        "Please check that app_assets is located next to app.py "
        "and that the installed scikit-learn version matches "
        "the version used during model training."

    )

    st.stop()


cfg = A["cfg"]

choices = cfg["choices"]

defaults = cfg["defaults"]


# ============================================================
# 8. DASHBOARD HEADER
# ============================================================

st.title(
    "📦 Late Delivery Risk Dashboard"
)

st.caption(

    "A model trained on the Olist retail dataset. "

    "This tool supports decision-making and is not a precise forecast. "

    "The model estimates risk using only information available "
    "at the time an order is placed."

)


# ============================================================
# 9. DASHBOARD TABS
# ============================================================

tab_calc, tab_state, tab_month, tab_model = st.tabs(

    [

        "🎯 Risk calculator",

        "🗺️ State view",

        "📈 Monthly trend",

        "🧪 Model quality"

    ]

)


def pick(options, preferred):

    """Select preferred dropdown value, otherwise first available."""

    return (
        options.index(preferred)
        if preferred in options
        else 0
    )


# ============================================================
# TAB 1: RISK CALCULATOR
# ============================================================

with tab_calc:

    st.subheader(
        "Assess the risk of a single order"
    )


    # --------------------------------------------------------
    # Customer, seller and product information
    # --------------------------------------------------------

    c1, c2, c3 = st.columns(3)


    customer_state = c1.selectbox(

        "Customer state",

        choices["customer_state"],

        index=pick(
            choices["customer_state"],
            "SP"
        )

    )


    seller_state = c2.selectbox(

        "Seller state",

        choices["seller_state"],

        index=pick(
            choices["seller_state"],
            "SP"
        )

    )


    category = c3.selectbox(

        "Product category",

        choices["main_category_grp"],

        index=pick(

            choices["main_category_grp"],

            "bed_bath_table"

        )

    )


    # --------------------------------------------------------
    # Payment and delivery information
    # --------------------------------------------------------

    c1, c2, c3, c4 = st.columns(4)


    payment = c1.selectbox(

        "Payment type",

        choices["main_payment_type"],

        index=pick(

            choices["main_payment_type"],

            "credit_card"

        )

    )


    installments = c2.number_input(

        "Installments",

        0,

        24,

        int(defaults["installments"])

    )


    estimated_days = c3.number_input(

        "Estimated delivery (days)",

        1,

        150,

        int(defaults["estimated_days"])

    )


    n_items = c4.number_input(

        "Items",

        1,

        30,

        int(defaults["n_items"])

    )


    # --------------------------------------------------------
    # Price, freight, weight and seller count
    # --------------------------------------------------------

    c1, c2, c3, c4 = st.columns(4)


    price = c1.number_input(

        "Price (total)",

        1.0,

        10000.0,

        float(defaults["price"]),

        step=5.0

    )


    freight = c2.number_input(

        "Freight",

        0.0,

        1000.0,

        float(defaults["freight"]),

        step=1.0

    )


    weight_g = c3.number_input(

        "Weight (grams)",

        1.0,

        50000.0,

        float(defaults["weight_g"]),

        step=50.0

    )


    n_sellers = c4.number_input(

        "Sellers",

        1,

        10,

        int(defaults["n_sellers"])

    )


    # --------------------------------------------------------
    # Purchase date and time
    # --------------------------------------------------------

    c1, c2 = st.columns(2)


    day_name = c1.selectbox(

        "Purchase day",

        DAY_NAMES,

        index=1

    )


    hour = c2.slider(

        "Purchase hour",

        0,

        23,

        14

    )


    # --------------------------------------------------------
    # Customer-to-seller distance
    # --------------------------------------------------------

    st.markdown(
        "**Distance (customer to seller)**"
    )


    mode = st.radio(

        "How should the distance be determined?",

        [

            "Calculate from zip prefixes",

            "Enter kilometres manually"

        ],

        horizontal=True

    )


    if mode == "Calculate from zip prefixes":

        z1, z2 = st.columns(2)


        zc = z1.text_input(

            "Customer zip prefix (5 digits)",

            "01046"

        )


        zs = z2.text_input(

            "Seller zip prefix (5 digits)",

            "13023"

        )


        distance_km = zip_distance_km(

            zc,

            zs,

            A["zip_loc"]

        )


        if pd.notna(distance_km):

            st.caption(
                f"Distance: {distance_km:,.0f} km"
            )


    else:

        distance_km = st.number_input(

            "Distance (km)",

            0.0,

            5000.0,

            float(defaults["distance_km"]),

            step=10.0

        )


    # --------------------------------------------------------
    # Prepare model input
    # --------------------------------------------------------

    inp = {

        "customer_state": customer_state,

        "seller_state": seller_state,

        "main_category_grp": category,

        "main_payment_type": payment,

        "installments": installments,

        "estimated_days": estimated_days,

        "n_items": n_items,

        "price": price,

        "freight": freight,

        "weight_g": weight_g,

        "n_sellers": n_sellers,

        "dow": DAY_NAMES.index(day_name),

        "hour": hour,

        "distance_km": distance_km

    }


    # --------------------------------------------------------
    # Validate inputs
    # --------------------------------------------------------

    errs = validate_inputs(inp)


    if errs:

        for error in errs:

            st.warning(error)


    else:

        # ----------------------------------------------------
        # Generate ML prediction
        # ----------------------------------------------------

        res = score_order(
            inp,
            A
        )


        track = band_track_record(

            A,

            res["band"]

        )


        st.divider()


        left, right = st.columns([1, 2])


        # ----------------------------------------------------
        # Risk score and band
        # ----------------------------------------------------

        with left:


            st.metric(

                "Risk band",

                res["band"]

            )


            st.metric(

                "Model score",

                f"{res['score']:.3f}"

            )


            st.caption(

                f"Band cut-offs: High ≥ {res['cut_high']:.3f}, "

                f"Medium ≥ {res['cut_med']:.3f}"

            )


        # ----------------------------------------------------
        # Risk message and AI explanation
        # ----------------------------------------------------

        with right:


            msg = {

                "High": "This order has a high risk of late delivery.",

                "Medium": "This order has a moderate risk of late delivery.",

                "Low": "This order has a low risk of late delivery."

            }[res["band"]]


            {

                "High": st.error,

                "Medium": st.warning,

                "Low": st.success

            }[res["band"]](msg)


            # =================================================
            # AZURE AI FOUNDRY AGENT EXPLANATION
            # =================================================

            st.markdown(
                "### 🤖 AI Risk Explanation"
            )


            if st.button(

                "Explain Risk using AI Agent",

                key="ai_explanation_button"

            ):


                # Information available to the explanation agent.

                order_context = {

                    "customer_state": customer_state,

                    "seller_state": seller_state,

                    "product_category": category,

                    "payment_type": payment,

                    "estimated_delivery_days": estimated_days,

                    "price": price,

                    "freight": freight,

                    "weight_g": weight_g,

                    "items": n_items,

                    "sellers": n_sellers,

                    "customer_seller_distance_km": distance_km,

                    "purchase_day": day_name,

                    "purchase_hour": hour,

                    "installments": installments

                }


                with st.spinner(

                    "Azure AI Foundry Agent is analyzing this order..."

                ):


                    text, source = explain_order_with_foundry_agent(

                        res["score"],

                        res["band"],

                        order_context

                    )


                    # Fallback if Agent call fails.

                    if not text:

                        text = build_rule_based_fallback(

                            res["score"],

                            res["band"],

                            order_context

                        )


                st.markdown(text)


                st.caption(

                    f"Response source: {source}"

                )


            # ------------------------------------------------
            # Historical performance of risk band
            # ------------------------------------------------

            if track:


                st.markdown(

                    "**Track record of this band (observed outcomes):**"

                )


                rows = [

                    {

                        "Dataset": {

                            "valid": "Validation",

                            "test": "Test"

                        }.get(k, k),


                        "Observed late rate in this band":

                            f"{v['late_pct']:.1f}%",


                        "Share of orders in this band":

                            f"{v['share_pct']:.1f}%"

                    }

                    for k, v in track.items()

                ]


                st.dataframe(

                    pd.DataFrame(rows),

                    hide_index=True

                )


            st.caption(

                "The score is not a true probability. "

                "The band expresses relative risk ranking only. "

                "It is decision support, not a guaranteed forecast."

            )


        # ----------------------------------------------------
        # Global feature importance
        # ----------------------------------------------------

        if A["importance"] is not None:


            with st.expander(

                "Most influential features for the model overall"

            ):


                st.dataframe(

                    A["importance"].head(8),

                    hide_index=True

                )


# ============================================================
# TAB 2: STATE VIEW
# ============================================================

with tab_state:


    st.subheader(
        "Late delivery by state"
    )


    ss = A["state_stats"]


    if ss is None:

        st.info(
            "state_stats.csv was not found."
        )


    else:


        ss = ss[

            ss["delivered_orders"] >= MIN_STATE_ORDERS

        ].sort_values(

            "late_pct",

            ascending=False

        )


        if ss.empty:

            st.info(

                "No states meet the minimum delivered-order threshold."

            )


        else:


            c1, c2, c3 = st.columns(3)


            c1.metric(

                "States (200+ orders)",

                len(ss)

            )


            c2.metric(

                "Highest late rate",

                f"{ss.iloc[0]['customer_state']} "

                f"({ss.iloc[0]['late_pct']:.1f}%)"

            )


            c3.metric(

                "Lowest late rate",

                f"{ss.iloc[-1]['customer_state']} "

                f"({ss.iloc[-1]['late_pct']:.1f}%)"

            )


            st.bar_chart(

                ss.set_index("customer_state")["late_pct"],

                height=340

            )


            st.caption(

                "Late rate = share of delivered orders "

                "that arrived after the estimated delivery date."

            )


            st.dataframe(

                ss.rename(

                    columns={

                        "customer_state": "State",

                        "delivered_orders": "Delivered orders",

                        "late_pct": "Late rate (%)",

                        "avg_delivery_days": "Average delivery days"

                    }

                ),

                hide_index=True

            )


# ============================================================
# TAB 3: MONTHLY TREND
# ============================================================

with tab_month:


    st.subheader(
        "Monthly trend"
    )


    ms = A["monthly_stats"]


    if ms is None:

        st.info(
            "monthly_stats.csv was not found."
        )


    else:


        ms = ms.set_index(
            "purchase_month"
        )


        c1, c2 = st.columns(2)


        c1.markdown(
            "**Delivered orders**"
        )


        c1.line_chart(

            ms["delivered_orders"],

            height=260

        )


        c2.markdown(
            "**Late rate (%)**"
        )


        c2.line_chart(

            ms["late_pct"],

            height=260

        )


        st.info(

            "The late rate varies across months. "

            "This variation cannot be fully explained using "

            "information available when an order is placed, "

            "which limits the model's predictive accuracy."

        )


# ============================================================
# TAB 4: MODEL QUALITY
# ============================================================

with tab_model:


    st.subheader(
        "How good is the model?"
    )


    card = A["card"]


    if card:


        c1, c2, c3, c4 = st.columns(4)


        c1.metric(

            "Validation AUC",

            card.get("valid_auc")

        )


        c2.metric(

            "Test AUC",

            card.get("test_auc")

        )


        c3.metric(

            "Top-10% lift (validation)",

            card.get("top10_lift_valid")

        )


        c4.metric(

            "Top-10% lift (test)",

            card.get("top10_lift_test")

        )


        st.caption(

            "AUC: 0.5 = chance level, 1.0 = perfect ranking. "

            "Lift: late rate among the riskiest 10% of orders "

            "divided by the overall late rate."

        )


    # --------------------------------------------------------
    # Cumulative gain chart
    # --------------------------------------------------------

    gv = A["gain_valid"]

    gt = A["gain_test"]


    if gv is not None and gt is not None:


        g = pd.DataFrame(

            {

                "Validation": gv["cum_recall_pct"].values,

                "Test": gt["cum_recall_pct"].values

            },

            index=[

                int(x) * 10

                for x in gv["decile"]

            ]

        )


        g.index.name = "% of orders flagged (riskiest first)"


        st.markdown(

            "**Cumulative gain: share of late orders captured**"

        )


        st.line_chart(

            g,

            height=300

        )


    # --------------------------------------------------------
    # Flagging policy
    # --------------------------------------------------------

    if A["policy"] is not None:


        st.markdown(

            "**Flagging the top X% of orders**"

        )


        st.dataframe(

            A["policy"],

            hide_index=True

        )


    # --------------------------------------------------------
    # Model limitations
    # --------------------------------------------------------

    if card and card.get("limitations"):


        st.markdown(
            "**Limitations**"
        )


        for item in card["limitations"]:


            st.markdown(
                f"- {item}"
            )
