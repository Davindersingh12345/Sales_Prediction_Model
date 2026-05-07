from flask import Flask, render_template, request
import numpy as np
import pandas as pd
import joblib

app = Flask(__name__)

# Load saved files
model = joblib.load("random_forest_model.pkl")        # Random Forest model
scaler = joblib.load("scaler.pkl")      # StandardScaler
columns = joblib.load("columns.pkl")    # Training columns

@app.route('/')
def home():
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():
    try:
        # 🔢 Numeric Inputs
        quantity = float(request.form['quantity'])
        unit_price = float(request.form['unit_price'])
        discount = float(request.form['discount'])
        delivery_days = float(request.form['delivery_days'])
        customer_rating = float(request.form['customer_rating'])
       

        # 🧠 Create full feature dictionary with all columns = 0
        input_dict = {col: 0 for col in columns}

        # Fill numeric values
        input_dict['quantity'] = quantity
        input_dict['unit_price'] = unit_price
        input_dict['discount'] = discount
        input_dict['delivery_days'] = delivery_days
        input_dict['customer_rating'] = customer_rating
       

        # 🔽 Handle categorical features dynamically
        product_category = request.form['product_category']
      
        payment_method = request.form['payment_method']

        # Set correct dummy column = 1
        if f"product_category_{product_category}" in input_dict:
            input_dict[f"product_category_{product_category}"] = 1

     

        if f"payment_method_{payment_method}" in input_dict:
            input_dict[f"payment_method_{payment_method}"] = 1

        # 📊 Convert to DataFrame (IMPORTANT: same column order)
        input_df = pd.DataFrame([input_dict])

        # 🔍 Debug (optional)
        # print("Expected features:", len(columns))
        # print("Input shape:", input_df.shape)

        # ⚙️ Scale input
        input_scaled = scaler.transform(input_df)

        # 🤖 Predict
        prediction = model.predict(input_scaled)[0]

        return render_template(
            'index.html',
            prediction=round(prediction, 2),
            chart_data=[round(prediction, 2)]
        )

    except Exception as e:
        return render_template(
            'index.html',
            prediction=f"Error: {str(e)}"
        )


if __name__ == "__main__":
    app.run(debug=True)