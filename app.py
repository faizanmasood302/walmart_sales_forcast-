import streamlit as st
import pandas as pd
import numpy as np
import pickle
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

# Page configuration
st.set_page_config(
    page_title="Walmart Sales Forecasting Dashboard",
    page_icon="🛒",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
        font-weight: bold;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 5px solid #1f77b4;
    }
    .model-performance {
        background-color: #e8f4fd;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 1rem 0;
    }
</style>
""", unsafe_allow_html=True)

@st.cache_data
def load_data():
    """Load and cache the datasets"""
    try:
        train = pd.read_csv('data/train.csv')
        features = pd.read_csv('data/features.csv')
        stores = pd.read_csv('data/stores.csv')
        test = pd.read_csv('data/test.csv')
        
        # Convert dates
        for df in [train, features, test]:
            df['Date'] = pd.to_datetime(df['Date'])
        
        return train, features, stores, test
    except Exception as e:
        st.error(f"Error loading data: {e}")
        return None, None, None, None

@st.cache_data
def load_models():
    """Load the trained models"""
    try:
        with open('Notebook/xgb_model.pkl', 'rb') as f:
            xgb_model = pickle.load(f)
        with open('Notebook/rf_model.pkl', 'rb') as f:
            rf_model = pickle.load(f)
        return xgb_model, rf_model
    except Exception as e:
        st.error(f"Error loading models: {e}")
        return None, None

@st.cache_data
def load_validation_data():
    """Load validation data and predictions"""
    try:
        val_data = pd.read_csv('Notebook/validation_data.csv')
        rf_preds = np.load('Notebook/rf_predictions.npy')
        xgb_preds = np.load('Notebook/xgb_predictions.npy')
        return val_data, rf_preds, xgb_preds
    except Exception as e:
        st.error(f"Error loading validation data: {e}")
        return None, None, None

def prepare_features_for_prediction(store, dept, date, temperature, fuel_price, 
                                  markdown1, markdown2, markdown3, markdown4, markdown5,
                                  cpi, unemployment, is_holiday, store_type, size):
    """Prepare features for model prediction"""
    # Convert date to datetime and extract features
    date_obj = pd.to_datetime(date)
    year = date_obj.year
    month = date_obj.month
    week = date_obj.isocalendar().week
    
    # Create feature vector (matching training data structure)
    features = {
        'Store': store,
        'Dept': dept,
        'IsHoliday_x': 1 if is_holiday else 0,
        'Temperature': temperature,
        'Fuel_Price': fuel_price,
        'MarkDown1': markdown1,
        'MarkDown2': markdown2,
        'MarkDown3': markdown3,
        'MarkDown4': markdown4,
        'MarkDown5': markdown5,
        'CPI': cpi,
        'Unemployment': unemployment,
        'IsHoliday_y': 1 if is_holiday else 0,
        'Size': size,
        'Year': year,
        'Month': month,
        'Week': week,
        'Lag_1': 0,  # Would need historical data for proper lag features
        'Lag_2': 0,
        'Rolling_Mean_4': 0,
        'Type_B': 1 if store_type == 'B' else 0,
        'Type_C': 1 if store_type == 'C' else 0
    }
    
    return pd.DataFrame([features])

def main():
    # Header
    st.markdown('<h1 class="main-header">🛒 Walmart Sales Forecasting Dashboard</h1>', unsafe_allow_html=True)
    
    # Load data
    with st.spinner("Loading data and models..."):
        train, features, stores, test = load_data()
        xgb_model, rf_model = load_models()
        val_data, rf_preds, xgb_preds = load_validation_data()
    
    if train is None or xgb_model is None:
        st.error("Failed to load data or models. Please check file paths.")
        return
    
    # Sidebar
    st.sidebar.title("📊 Navigation")
    page = st.sidebar.selectbox("Choose a page", 
                               ["🏠 Overview", "📈 Data Analysis", "🤖 Model Performance", 
                                "🔮 Sales Prediction", "📊 Store Analysis"])
    
    if page == "🏠 Overview":
        st.header("Project Overview")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.metric("Total Stores", len(stores))
            st.metric("Total Departments", train['Dept'].nunique())
        
        with col2:
            st.metric("Training Records", f"{len(train):,}")
            st.metric("Date Range", f"{train['Date'].min().strftime('%Y-%m-%d')} to {train['Date'].max().strftime('%Y-%m-%d')}")
        
        with col3:
            avg_sales = train['Weekly_Sales'].mean()
            st.metric("Average Weekly Sales", f"${avg_sales:,.2f}")
            st.metric("Max Weekly Sales", f"${train['Weekly_Sales'].max():,.2f}")
        
        st.markdown("### 🎯 Project Description")
        st.write("""
        This project implements machine learning models to forecast Walmart store sales. 
        The solution uses Random Forest and XGBoost algorithms to predict weekly sales 
        based on historical data, store characteristics, and external factors like 
        holidays, temperature, and economic indicators.
        """)
        
        st.markdown("### 🔧 Key Features")
        st.write("""
        - **Data Preprocessing**: Handles missing values, creates lag features, and encodes categorical variables
        - **Feature Engineering**: Extracts temporal features (year, month, week) and creates rolling averages
        - **Model Training**: Implements Random Forest and XGBoost regression models
        - **Performance Evaluation**: Compares model performance using RMSE and MAE metrics
        - **Interactive Dashboard**: Streamlit-based interface for data exploration and predictions
        """)
    
    elif page == "📈 Data Analysis":
        st.header("Data Analysis")
        
        # Sales trends over time
        st.subheader("📈 Sales Trends Over Time")
        
        # Aggregate sales by date
        daily_sales = train.groupby('Date')['Weekly_Sales'].sum().reset_index()
        
        fig = px.line(daily_sales, x='Date', y='Weekly_Sales', 
                     title='Total Weekly Sales Over Time',
                     labels={'Weekly_Sales': 'Total Weekly Sales ($)', 'Date': 'Date'})
        fig.update_layout(height=500)
        st.plotly_chart(fig, use_container_width=True)
        
        # Sales by store type
        st.subheader("🏪 Sales by Store Type")
        
        store_sales = train.merge(stores, on='Store').groupby('Type')['Weekly_Sales'].mean().reset_index()
        
        col1, col2 = st.columns(2)
        
        with col1:
            fig_pie = px.pie(store_sales, values='Weekly_Sales', names='Type', 
                           title='Average Sales by Store Type')
            st.plotly_chart(fig_pie, use_container_width=True)
        
        with col2:
            fig_bar = px.bar(store_sales, x='Type', y='Weekly_Sales',
                           title='Average Sales by Store Type',
                           labels={'Weekly_Sales': 'Average Weekly Sales ($)', 'Type': 'Store Type'})
            st.plotly_chart(fig_bar, use_container_width=True)
        
        # Holiday impact
        st.subheader("🎉 Holiday Impact on Sales")
        
        holiday_analysis = train.groupby('IsHoliday')['Weekly_Sales'].agg(['mean', 'count']).reset_index()
        holiday_analysis['IsHoliday'] = holiday_analysis['IsHoliday'].map({True: 'Holiday', False: 'Non-Holiday'})
        
        fig_holiday = px.bar(holiday_analysis, x='IsHoliday', y='mean',
                           title='Average Sales: Holiday vs Non-Holiday',
                           labels={'mean': 'Average Weekly Sales ($)', 'IsHoliday': 'Period'})
        st.plotly_chart(fig_holiday, use_container_width=True)
    
    elif page == "🤖 Model Performance":
        st.header("Model Performance Comparison")
        
        if val_data is not None and rf_preds is not None and xgb_preds is not None:
            # Calculate metrics
            actual = val_data['Weekly_Sales']
            rf_rmse = np.sqrt(np.mean((actual - rf_preds) ** 2))
            xgb_rmse = np.sqrt(np.mean((actual - xgb_preds) ** 2))
            rf_mae = np.mean(np.abs(actual - rf_preds))
            xgb_mae = np.mean(np.abs(actual - xgb_preds))
            
            # Display metrics
            col1, col2 = st.columns(2)
            
            with col1:
                st.markdown('<div class="model-performance">', unsafe_allow_html=True)
                st.subheader("🌲 Random Forest")
                st.metric("RMSE", f"${rf_rmse:,.2f}")
                st.metric("MAE", f"${rf_mae:,.2f}")
                st.markdown('</div>', unsafe_allow_html=True)
            
            with col2:
                st.markdown('<div class="model-performance">', unsafe_allow_html=True)
                st.subheader("🚀 XGBoost")
                st.metric("RMSE", f"${xgb_rmse:,.2f}")
                st.metric("MAE", f"${xgb_mae:,.2f}")
                st.markdown('</div>', unsafe_allow_html=True)
            
            # Performance comparison chart
            st.subheader("📊 Model Performance Comparison")
            
            metrics_df = pd.DataFrame({
                'Model': ['Random Forest', 'XGBoost'],
                'RMSE': [rf_rmse, xgb_rmse],
                'MAE': [rf_mae, xgb_mae]
            })
            
            fig_metrics = px.bar(metrics_df, x='Model', y=['RMSE', 'MAE'],
                               title='Model Performance Metrics',
                               barmode='group')
            st.plotly_chart(fig_metrics, use_container_width=True)
            
            # Predictions vs Actual
            st.subheader("📈 Predictions vs Actual Sales")
            
            # Sample data for visualization
            sample_size = min(1000, len(val_data))
            sample_indices = np.random.choice(len(val_data), sample_size, replace=False)
            
            sample_data = val_data.iloc[sample_indices].copy()
            sample_data['RF_Predicted'] = rf_preds[sample_indices]
            sample_data['XGB_Predicted'] = xgb_preds[sample_indices]
            sample_data = sample_data.sort_values('Date')
            
            fig_pred = go.Figure()
            
            fig_pred.add_trace(go.Scatter(
                x=sample_data['Date'],
                y=sample_data['Weekly_Sales'],
                mode='lines',
                name='Actual',
                line=dict(color='blue', width=2)
            ))
            
            fig_pred.add_trace(go.Scatter(
                x=sample_data['Date'],
                y=sample_data['RF_Predicted'],
                mode='lines',
                name='Random Forest',
                line=dict(color='orange', width=2, dash='dash')
            ))
            
            fig_pred.add_trace(go.Scatter(
                x=sample_data['Date'],
                y=sample_data['XGB_Predicted'],
                mode='lines',
                name='XGBoost',
                line=dict(color='green', width=2, dash='dash')
            ))
            
            fig_pred.update_layout(
                title='Sales Predictions vs Actual (Sample)',
                xaxis_title='Date',
                yaxis_title='Weekly Sales ($)',
                height=500
            )
            
            st.plotly_chart(fig_pred, use_container_width=True)
        
        else:
            st.error("Validation data not available. Please check if the model files exist.")
    
    elif page == "🔮 Sales Prediction":
        st.header("Sales Prediction")
        
        st.write("Enter the parameters below to predict weekly sales:")
        
        col1, col2 = st.columns(2)
        
        with col1:
            store = st.selectbox("Store", sorted(train['Store'].unique()))
            dept = st.selectbox("Department", sorted(train['Dept'].unique()))
            date = st.date_input("Date", value=datetime.now().date())
            temperature = st.number_input("Temperature (°F)", value=50.0, min_value=-50.0, max_value=120.0)
            fuel_price = st.number_input("Fuel Price", value=2.5, min_value=0.0, max_value=10.0)
            markdown1 = st.number_input("MarkDown 1", value=0.0, min_value=0.0)
            markdown2 = st.number_input("MarkDown 2", value=0.0, min_value=0.0)
            markdown3 = st.number_input("MarkDown 3", value=0.0, min_value=0.0)
        
        with col2:
            markdown4 = st.number_input("MarkDown 4", value=0.0, min_value=0.0)
            markdown5 = st.number_input("MarkDown 5", value=0.0, min_value=0.0)
            cpi = st.number_input("CPI", value=200.0, min_value=100.0, max_value=300.0)
            unemployment = st.number_input("Unemployment Rate", value=8.0, min_value=0.0, max_value=20.0)
            is_holiday = st.checkbox("Is Holiday")
            
            # Get store info
            store_info = stores[stores['Store'] == store].iloc[0]
            store_type = store_info['Type']
            size = store_info['Size']
            
            st.info(f"Store Type: {store_type}, Size: {size:,} sq ft")
        
        if st.button("🔮 Predict Sales", type="primary"):
            try:
                # Prepare features
                features_df = prepare_features_for_prediction(
                    store, dept, date, temperature, fuel_price,
                    markdown1, markdown2, markdown3, markdown4, markdown5,
                    cpi, unemployment, is_holiday, store_type, size
                )
                
                # Make predictions
                rf_pred = rf_model.predict(features_df)[0]
                xgb_pred = xgb_model.predict(features_df)[0]
                
                # Display results
                st.success("✅ Predictions generated successfully!")
                
                col1, col2, col3 = st.columns(3)
                
                with col1:
                    st.metric("Random Forest Prediction", f"${rf_pred:,.2f}")
                
                with col2:
                    st.metric("XGBoost Prediction", f"${xgb_pred:,.2f}")
                
                with col3:
                    avg_pred = (rf_pred + xgb_pred) / 2
                    st.metric("Average Prediction", f"${avg_pred:,.2f}")
                
                # Show feature importance (if available)
                if hasattr(xgb_model, 'feature_importances_'):
                    st.subheader("🔍 Feature Importance (XGBoost)")
                    
                    feature_importance = pd.DataFrame({
                        'Feature': features_df.columns,
                        'Importance': xgb_model.feature_importances_
                    }).sort_values('Importance', ascending=False)
                    
                    fig_importance = px.bar(feature_importance.head(10), 
                                          x='Importance', y='Feature',
                                          orientation='h',
                                          title='Top 10 Feature Importances')
                    st.plotly_chart(fig_importance, use_container_width=True)
            
            except Exception as e:
                st.error(f"Error making prediction: {e}")
    
    elif page == "📊 Store Analysis":
        st.header("Store Analysis")
        
        # Store selection
        selected_store = st.selectbox("Select Store", sorted(train['Store'].unique()))
        
        # Store information
        store_info = stores[stores['Store'] == selected_store].iloc[0]
        
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Store Type", store_info['Type'])
        with col2:
            st.metric("Store Size", f"{store_info['Size']:,} sq ft")
        with col3:
            store_sales = train[train['Store'] == selected_store]['Weekly_Sales']
            st.metric("Average Weekly Sales", f"${store_sales.mean():,.2f}")
        
        # Store sales over time
        st.subheader(f"📈 Store {selected_store} Sales Over Time")
        
        store_data = train[train['Store'] == selected_store].groupby('Date')['Weekly_Sales'].sum().reset_index()
        
        fig_store = px.line(store_data, x='Date', y='Weekly_Sales',
                          title=f'Store {selected_store} Weekly Sales Over Time')
        st.plotly_chart(fig_store, use_container_width=True)
        
        # Department performance
        st.subheader(f"🏪 Department Performance - Store {selected_store}")
        
        dept_performance = train[train['Store'] == selected_store].groupby('Dept')['Weekly_Sales'].agg(['mean', 'count']).reset_index()
        dept_performance = dept_performance[dept_performance['count'] > 10]  # Filter departments with sufficient data
        
        fig_dept = px.bar(dept_performance, x='Dept', y='mean',
                         title=f'Average Sales by Department - Store {selected_store}',
                         labels={'mean': 'Average Weekly Sales ($)', 'Dept': 'Department'})
        st.plotly_chart(fig_dept, use_container_width=True)

if __name__ == "__main__":
    main()
