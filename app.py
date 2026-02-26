from flask import Flask, render_template, request, redirect, url_for, session
from flask import Flask, render_template, request, redirect, url_for, session, flash
import joblib
import numpy as np
import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


app = Flask(__name__)
app.secret_key = 'your_secret_key'

# Load ML model and scaler
model = joblib.load('random_forest_crop_model.pkl')
scaler = joblib.load('scaler.pkl')

# Dummy user store (in-memory)
users = {}

@app.route('/')
def root():
    return render_template('home.html')

@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        username = request.form['username']
        password = request.form['password']
        confirm_password = request.form['confirm_password']
        
        if username in users:
            flash("User already exists!")
            return redirect(url_for('register'))

        if password != confirm_password:
            flash("Passwords do not match!")
            return redirect(url_for('register'))

        users[username] = password
        flash("Registration successful! Please log in.")
        return redirect(url_for('login'))
    
    return render_template('register.html')



@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        username = request.form['username']
        password = request.form['password']
        
        if users.get(username) == password:
            session['user'] = username
            return redirect(url_for('predict'))
        
        flash("Invalid credentials!")
        return redirect(url_for('login'))
    
    return render_template('login.html')


@app.route('/home')
def home():
    if 'user' not in session:
        return redirect(url_for('login'))
    return render_template('home.html', user=session['user'])



@app.route('/predict', methods=['GET', 'POST'])
def predict():
    if 'user' not in session:
        return redirect(url_for('login'))

    if request.method == 'POST':
        try:
            features = [float(request.form[f]) for f in ['N', 'P', 'K', 'temperature', 'humidity', 'ph', 'rainfall']]
            input_data = scaler.transform([features])
            prediction = model.predict(input_data)

            crop_names = [
                "apple", "banana", "blackgram", "chickpea", "coconut", "coffee", "cotton",
                "grapes", "jute", "kidneybeans", "lentil", "maize", "mango", "mothbeans",
                "mungbean", "muskmelon", "orange", "papaya", "pigeonpeas", "pomegranate",
                "rice", "watermelon"
            ]

            predicted_crop = crop_names[prediction[0]] if isinstance(prediction[0], int) else prediction[0]
            session['prediction_text'] = f"Recommended Crop : {predicted_crop}"
            return redirect(url_for('predict'))  # Redirect to GET

        except Exception as e:
            session['prediction_text'] = f"Error: {e}"
            return redirect(url_for('predict'))

    # GET request
    prediction_text = session.pop('prediction_text', None)  # Remove from session after one-time use
    return render_template('predict.html', prediction_text=prediction_text)



@app.route('/chart')
def chart():
    if 'user' not in session:
        return redirect(url_for('login'))

    chart_images = {
        'box_before': [f'box_before_{col}.png' for col in ['N', 'P', 'K', 'temperature', 'humidity', 'ph', 'rainfall']],
        'box_after': [f'box_after_{col}.png' for col in ['N', 'P', 'K', 'temperature', 'humidity', 'ph', 'rainfall']],
        'correlation': 'correlation_heatmap.png',
        'distribution': 'crop_distribution.png',
        'pie': 'crop_pie.png'
    }

    return render_template('chart.html', charts=chart_images)


@app.route('/generate_charts')
def generate_charts():
    # Load dataset
    data = pd.read_csv('Crop_recommendation.csv')
    X = data.drop('label', axis=1)

    # Create 'static/charts' directory if not exists
    os.makedirs('static/charts', exist_ok=True)

    # 1. Boxplot Before Handling Outliers
    for column in X.columns:
        plt.figure(figsize=(6, 3))
        sns.boxplot(x=X[column])
        plt.title(f'{column} (Before Outlier Handling)')
        plt.tight_layout()
        plt.savefig(f'static/charts/box_before_{column}.png')
        plt.close()

    # 2. Handle Outliers and plot again
    for col in X.columns:
        Q1 = X[col].quantile(0.25)
        Q3 = X[col].quantile(0.75)
        IQR = Q3 - Q1
        lower = Q1 - 1.5 * IQR
        upper = Q3 + 1.5 * IQR
        X[col] = X[col].clip(lower, upper)

    for column in X.columns:
        plt.figure(figsize=(6, 3))
        sns.boxplot(x=X[column])
        plt.title(f'{column} (After Outlier Handling)')
        plt.tight_layout()
        plt.savefig(f'static/charts/box_after_{column}.png')
        plt.close()

    # 3. Correlation Heatmap
    plt.figure(figsize=(10, 6))
    corr = data.iloc[:, :-1].corr()
    sns.heatmap(corr, annot=True, cmap='coolwarm', fmt='.2f')
    plt.title("Feature Correlation Heatmap")
    plt.tight_layout()
    plt.savefig('static/charts/correlation_heatmap.png')
    plt.close()

    # 4. Crop Type Distribution
    plt.figure(figsize=(12, 8))
    sns.countplot(y='label', data=data, order=data['label'].value_counts().index)
    plt.title("Crop Type Distribution")
    plt.xlabel("Count")
    plt.ylabel("Crop")
    plt.tight_layout()
    plt.savefig('static/charts/crop_distribution.png')
    plt.close()

    # 5. Crop Pie Chart
    crop_counts = data['label'].value_counts()
    plt.figure(figsize=(6, 6))
    plt.pie(crop_counts, labels=crop_counts.index, autopct='%1.1f%%', startangle=140)
    plt.title("Crop Distribution (Pie Chart)")
    plt.axis('equal')
    plt.tight_layout()
    plt.savefig('static/charts/crop_pie.png')
    plt.close()

    return redirect(url_for('chart'))


@app.route('/logout')
def logout():
    session.pop('user', None)
    return redirect(url_for('login'))

if __name__ == '__main__':
    app.run(debug=True)
