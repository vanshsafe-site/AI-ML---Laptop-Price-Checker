import gradio as gr
import pandas as pd
import pickle

# =========================
# LOAD MODEL & ENCODERS
# =========================

model = pickle.load(open("laptop_price_model.pkl", "rb"))
encoders = pickle.load(open("label_encoders.pkl", "rb"))

# =========================
# FIXED EXCHANGE RATES
# =========================

EUR_TO_USD = 1.15
EUR_TO_INR = 100

# =========================
# DROPDOWN OPTIONS
# =========================

status_choices = list(encoders["Status"].classes_)
brand_choices = list(encoders["Brand"].classes_)
model_choices = list(encoders["Model"].classes_)
cpu_choices = list(encoders["CPU"].classes_)
storage_type_choices = list(encoders["Storage type"].classes_)
gpu_choices = list(encoders["GPU"].classes_)
touch_choices = list(encoders["Touch"].classes_)

# =========================
# PREDICTION FUNCTION
# =========================

def predict_price(
    status,
    brand,
    model_name,
    cpu,
    ram,
    storage,
    storage_type,
    gpu,
    screen,
    touch
):
    try:

        data = pd.DataFrame([{
            "Status": status,
            "Brand": brand,
            "Model": model_name,
            "CPU": cpu,
            "RAM": int(ram),
            "Storage": int(storage),
            "Storage type": storage_type,
            "GPU": gpu,
            "Screen": float(screen),
            "Touch": touch
        }])

        for col, encoder in encoders.items():
            data[col] = encoder.transform(data[col])

        prediction = model.predict(data)[0]

        eur_price = prediction
        usd_price = prediction * EUR_TO_USD
        inr_price = prediction * EUR_TO_INR

        return f"""
💻 Predicted Laptop Price

🇪🇺 Euro (EUR)
€{eur_price:,.2f}

🇺🇸 US Dollar (USD)
${usd_price:,.2f}

🇮🇳 Indian Rupee (INR)
₹{inr_price:,.0f}
"""

    except Exception as e:
        return f"Error: {str(e)}"

# =========================
# INTERFACE
# =========================

demo = gr.Interface(
    fn=predict_price,

    inputs=[
        gr.Dropdown(
            status_choices,
            value=status_choices[0],
            label="Status"
        ),

        gr.Dropdown(
            brand_choices,
            label="Brand"
        ),

        gr.Dropdown(
            model_choices,
            label="Model"
        ),

        gr.Dropdown(
            cpu_choices,
            label="CPU"
        ),

        gr.Number(
            value=8,
            label="RAM (GB)"
        ),

        gr.Number(
            value=512,
            label="Storage (GB)"
        ),

        gr.Dropdown(
            storage_type_choices,
            label="Storage Type"
        ),

        gr.Dropdown(
            gpu_choices,
            label="GPU"
        ),

        gr.Number(
            value=15.6,
            label="Screen Size (Inches)"
        ),

        gr.Dropdown(
            touch_choices,
            value=touch_choices[0],
            label="Touch Screen"
        )
    ],

    outputs=gr.Textbox(
        label="Prediction"
    ),

    title="💻 Laptop Price Predictor",

    description="""
Predict laptop prices using a Random Forest Machine Learning model trained on 2,160 real laptop listings.

Outputs are displayed in:
• EUR (€)
• USD ($)
• INR (₹)
""",

    examples=[
        [
            status_choices[0],
            brand_choices[0],
            model_choices[0],
            cpu_choices[0],
            8,
            512,
            storage_type_choices[0],
            gpu_choices[0],
            15.6,
            touch_choices[0]
        ]
    ]
)

# =========================
# LAUNCH
# =========================

if __name__ == "__main__":
    demo.launch()