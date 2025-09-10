# 🛒 Walmart Sales Forecasting Dashboard

A comprehensive Streamlit dashboard for Walmart sales forecasting using machine learning models.

## 📋 Project Overview

This project implements machine learning models to forecast Walmart store sales. The solution uses Random Forest and XGBoost algorithms to predict weekly sales based on historical data, store characteristics, and external factors like holidays, temperature, and economic indicators.

## 🚀 Features

- **Interactive Dashboard**: Beautiful Streamlit-based interface for data exploration
- **Data Analysis**: Comprehensive visualizations of sales trends, store performance, and holiday impacts
- **Model Comparison**: Side-by-side comparison of Random Forest vs XGBoost performance
- **Sales Prediction**: Interactive prediction interface with real-time forecasting
- **Store Analysis**: Detailed analysis of individual store performance and department trends

## 📊 Models

- **Random Forest Regressor**: Ensemble method with 20 estimators
- **XGBoost Regressor**: Gradient boosting with optimized hyperparameters
- **Feature Engineering**: Lag features, rolling averages, and temporal features

## 🛠️ Installation

1. **Clone or download the project files**

2. **Install required dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Ensure your data structure matches:**
   ```
   project/
   ├── data/
   │   ├── train.csv          # Large file - download separately
   │   ├── test.csv           # Large file - download separately
   │   ├── features.csv       # Large file - download separately
   │   └── stores.csv
   ├── Notebook/
   │   ├── xgb_model.pkl      # Large file - download separately
   │   ├── rf_model.pkl       # Large file - download separately
   │   ├── validation_data.csv # Large file - download separately
   │   ├── rf_predictions.npy # Large file - download separately
   │   └── xgb_predictions.npy # Large file - download separately
   ├── app.py
   ├── requirements.txt
   └── README.md
   ```

   **Note:** Large data files are not included in the repository due to size. Download them separately and place in the correct directories.

## 🚀 Running the Application

1. **Navigate to the project directory:**
   ```bash
   cd your-project-directory
   ```

2. **Run the Streamlit app:**
   ```bash
   streamlit run app.py
   ```

3. **Open your browser and go to:**
   ```
   http://localhost:8501
   ```

## 📱 Dashboard Pages

### 🏠 Overview
- Project description and key metrics
- Data summary and statistics
- Feature overview

### 📈 Data Analysis
- Sales trends over time
- Store type performance analysis
- Holiday impact on sales
- Interactive visualizations

### 🤖 Model Performance
- RMSE and MAE metrics comparison
- Model performance charts
- Predictions vs actual sales visualization

### 🔮 Sales Prediction
- Interactive prediction interface
- Real-time forecasting with user inputs
- Feature importance analysis
- Multiple model predictions

### 📊 Store Analysis
- Individual store performance
- Department-wise sales analysis
- Store-specific trends and insights

## 🔧 Technical Details

### Data Preprocessing
- Missing value imputation
- Date feature extraction (year, month, week)
- Lag feature creation
- Rolling average calculations
- Categorical variable encoding

### Feature Engineering
- **Temporal Features**: Year, Month, Week
- **Lag Features**: Previous 1 and 2 weeks sales
- **Rolling Features**: 4-week rolling average
- **External Features**: Temperature, Fuel Price, CPI, Unemployment
- **Store Features**: Type, Size, Holiday indicators

### Model Performance
- **Random Forest RMSE**: ~3,681
- **XGBoost RMSE**: ~3,452 (Better performance)
- **Feature Importance**: Lag features are most important

## 📈 Usage Examples

### Making a Prediction
1. Go to "🔮 Sales Prediction" page
2. Select store and department
3. Choose date and input external factors
4. Click "Predict Sales" to get forecasts

### Analyzing Store Performance
1. Go to "📊 Store Analysis" page
2. Select a specific store
3. View sales trends and department performance
4. Compare with overall metrics

## 🎯 Key Insights

- **Lag features** are the most important predictors
- **XGBoost** performs better than Random Forest
- **Holiday periods** show significant sales impact
- **Store type** affects average sales performance
- **Seasonal patterns** are evident in the data

## 📝 Notes

- Ensure all model files (.pkl) and data files (.csv) are in the correct directories
- The app uses cached data loading for better performance
- Predictions are made using the trained models from the notebook
- Feature engineering matches the training pipeline

## 🔮 Future Enhancements

- Real-time data integration
- More sophisticated time series models
- Store clustering and segmentation
- Advanced feature engineering
- Model retraining pipeline

---

**Built with ❤️ using Streamlit, Scikit-learn, and XGBoost**
