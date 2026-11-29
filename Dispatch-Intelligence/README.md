# Dispatch Intelligence

## Overview

Dispatch Intelligence is a data analytics and predictive modeling application developed to analyze order and dispatch performance, identify delivery delays, and forecast future demand.

The application transforms historical dispatch data into actionable insights through interactive visualizations, delay prediction, and sales forecasting.

## Key Features

### 1. Dispatch Performance Analysis
- Analysis of order volumes, quantities, products, distributors, and warehouses.
- KPI monitoring and historical performance trends.
- Identification of dispatch patterns and operational bottlenecks.

### 2. Delivery Delay Analysis
- Classification of orders as on-time or delayed.
- Delay calculation based on an expected dispatch timeline of five days after order creation.
- Analysis of average, median, and percentile-based delivery delays.

### 3. Predictive Analytics
- Machine learning model for predicting potential dispatch delays.
- XGBoost-based predictive modeling.

### 4. Sales Forecasting
- Monthly sales forecasting using Prophet.
- Product- and distributor-level forecasting using LightGBM.
- Forecast evaluation using performance metrics such as MAE and MAPE.

### 5. Interactive Dashboard
- Flask-based application.
- Data visualizations and KPI summaries.
- Integrated AI assistant for analytical support.

## Technologies Used

- **Programming:** Python
- **Framework:** Flask
- **Data Analysis:** Pandas, NumPy
- **Machine Learning:** XGBoost, LightGBM
- **Forecasting:** Prophet
- **Visualization:** Chart.js
- **Frontend:** HTML, Tailwind CSS, JavaScript

## Dataset

The application uses historical dispatch and order data containing information about:
- Order creation and shipping dates
- Products and quantities
- Distributors
- Warehouses

## Learning Outcomes

- Applying machine learning to operational analytics.
- Developing predictive models for delivery delays.
- Building time-series forecasting solutions.
- Comparing forecasting approaches and evaluation metrics.
- Integrating analytical models into a Flask application.
- Communicating business insights through interactive dashboards.
