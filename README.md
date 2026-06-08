# 💻 Laptop Price Predictor

A machine learning web application that predicts laptop prices based on hardware specifications.

Built with:

* Python
* Pandas
* Scikit-learn
* Gradio
* Hugging Face Spaces

## Features

* Predict laptop prices from real hardware specifications
* Uses a Random Forest Regression model
* Trained on 2,160 real laptop listings
* Supports:

  * CPU
  * RAM
  * Storage
  * GPU
  * Screen Size
  * Touchscreen Support
  * Brand and Model
* Displays predicted prices in:

  * Euro (€)
  * US Dollar ($)
  * Indian Rupee (₹)

## Dataset

This project uses the Laptop Price Dataset from Kaggle, containing real laptop specifications and prices from various manufacturers.

Dataset size: 2,160 laptops

Features used:

* Status
* Brand
* Model
* CPU
* RAM
* Storage
* Storage Type
* GPU
* Screen Size
* Touch Support

Target:

* Final Price

## Model Performance

Random Forest Regressor

Evaluation Results:

* R² Score: 0.83
* Mean Absolute Error (MAE): 245.28

## How It Works

1. User selects laptop specifications.
2. Inputs are encoded using saved Label Encoders.
3. The trained Random Forest model predicts the laptop price.
4. Results are displayed in EUR, USD, and INR.

## Files

* app.py – Gradio web application
* laptop_price_model.pkl – Trained machine learning model
* label_encoders.pkl – Saved categorical encoders
* requirements.txt – Project dependencies

## Author

Vansh Garg

Created as a machine learning portfolio project demonstrating data preprocessing, feature engineering, model training, evaluation, and deployment using Hugging Face Spaces.
