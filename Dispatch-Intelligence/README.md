# Dispatch Intelligence

## Overview

Dispatch Intelligence is a data analytics and predictive modeling application designed to analyze dispatch operations, identify delivery delays, and forecast future demand.

Built using Python and Flask, the application combines operational analytics, machine learning, and time-series forecasting in an interactive dashboard to help businesses understand dispatch performance and make data-informed decisions.

## Key Features

### 1. Dispatch Performance Analytics
- Analysis of order volumes, total quantities, products, distributors, and warehouses.
- Interactive KPI cards and visualizations.
- Identification of top-performing products and distributors.
- Exploration of historical dispatch trends.

### 2. Delivery Delay Analysis
- Classification of orders into on-time and delayed deliveries.
- Expected delivery date calculated using a five-day target after order creation.
- Analysis of delivery delay patterns and historical performance.
- Identification of extreme delay outliers.

### 3. Predictive Delay Modeling
- XGBoost-based classification to estimate the probability of late delivery.
- XGBoost regression to predict expected delay duration.
- Historical delivery statistics used as supporting references.
- Prediction interface allowing users to select a warehouse, product, and order quantity.

### 4. Demand Forecasting
- Six-month demand forecasting using Facebook Prophet.
- Product- and distributor-level forecasting using LightGBM.
- Historical trend analysis and forecast visualizations.
- Forecast evaluation using MAE and MAPE.

### 5. Interactive Dashboard and AI Assistant
- Flask-based web application.
- Interactive charts and KPI visualizations using Chart.js.
- Integrated AI assistant for analytical support.
- Dedicated dashboard sections for operational analytics, delay prediction, and demand forecasting.

## Technologies Used

| Category | Technologies |
|---|---|
| Programming | Python, JavaScript |
| Backend | Flask |
| Data Analysis | Pandas, NumPy |
| Machine Learning | XGBoost, LightGBM |
| Time-Series Forecasting | Prophet |
| Visualization | Chart.js |
| Frontend | HTML, Tailwind CSS |
| Data Storage | Excel, JSON, Pickle |

## Dataset

The project uses historical dispatch and order data containing information about:
- Order creation and shipping dates
- Products and order quantities
- Distributors
- Warehouses

The dataset supports operational analysis, delay prediction, and demand forecasting.

## Project Highlights

- Analyzed approximately **338,689 orders** across **4,207 products**, **205 distributors**, and **3 warehouses**.
- Identified a historical delay rate of approximately **21.09%**.
- Developed machine learning models for delivery delay classification and duration prediction.
- Implemented six-month demand forecasting and product/distributor-level forecasts.
- Integrated analytical models into an interactive Flask dashboard.

## Model Evaluation

The project uses evaluation metrics appropriate to its analytical tasks:

- **MAE:** Measures average prediction error.
- **MAPE:** Measures forecasting error as a percentage.
- **Classification metrics:** Used to assess late-delivery prediction performance.

## Learning Outcomes

- Applying machine learning to real-world operational analytics.
- Developing classification and regression models.
- Building time-series forecasting solutions.
- Performing feature engineering and model evaluation.
- Integrating predictive models into a Flask web application.
- Presenting analytical insights through interactive dashboards.
