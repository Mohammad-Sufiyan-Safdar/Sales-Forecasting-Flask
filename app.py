from flask import Flask, render_template, request
import pandas as pd
from sklearn.linear_model import LinearRegression
import os

app = Flask(__name__)

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    data = pd.read_csv('data/stores_sales_forecasting.csv')
    data['Order Date'] = pd.to_datetime(data['Order Date'])
    data['Day'] = data['Order Date'].dt.day
    data['Month'] = data['Order Date'].dt.month
    data['Year'] = data['Order Date'].dt.year
    X = data[['Day', 'Month', 'Year']]
    y = data['Sales']  
    model = LinearRegression()
    model.fit(X, y)
    day = int(request.form['day'])
    month = int(request.form['month'])
    year = int(request.form['year'])

    prediction = model.predict([[day, month, year]])
    prediction = round(prediction[0], 2)
    return render_template('result.html', prediction=prediction)

if __name__ == '__main__': 
    app.run(debug=True)
