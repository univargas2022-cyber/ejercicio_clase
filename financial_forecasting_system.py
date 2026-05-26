import pandas as pd
import numpy as np
import datetime
from sklearn.model_selection import TimeSeriesSplit, train_test_split
from sklearn.linear_model import Ridge, Lasso, ElasticNet
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.preprocessing import StandardScaler

def generate_synthetic_data(start_date='2018-01-01', end_date='2023-12-31'):
    """
    Generates synthetic daily financial time series data.
    """
    dates = pd.date_range(start=start_date, end=end_date, freq='B')
    n = len(dates)

    # Simple random walk with drift and seasonality
    np.random.seed(42)
    returns = np.random.normal(0.0005, 0.01, n)
    price = 100 * np.exp(np.cumsum(returns))

    # Add some seasonality
    seasonality = 5 * np.sin(np.linspace(0, 4 * np.pi, n))
    price += seasonality

    df = pd.DataFrame({'Date': dates, 'Close': price})
    df.set_index('Date', inplace=True)
    return df

def create_features(df, lags=[1, 2, 3, 5, 10, 21], windows=[5, 10, 21, 63]):
    """
    Creates autoregressive lags and moving average features.
    """
    data = df.copy()

    # Lagged returns/prices
    for lag in lags:
        data[f'lag_{lag}'] = data['Close'].shift(lag)

    # Moving averages - shifted by 1 to avoid data leakage
    for window in windows:
        data[f'ma_{window}'] = data['Close'].shift(1).rolling(window=window).mean()

    # Drop rows with NaN due to feature creation
    data.dropna(inplace=True)
    return data

def train_and_evaluate_models(data):
    """
    Trains Ridge, Lasso, and ElasticNet models using TimeSeriesSplit cross-validation.
    Returns the best model and evaluation metrics.
    """
    X = data.drop(columns=['Close'])
    y = data['Close']

    # Split into Train+Val and Exclusive Test set (last 20% of data)
    split_idx = int(len(data) * 0.8)
    X_train_val, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
    y_train_val, y_test = y.iloc[:split_idx], y.iloc[split_idx:]

    scaler = StandardScaler()
    X_train_val_scaled = scaler.fit_transform(X_train_val)
    X_test_scaled = scaler.transform(X_test)

    models = {
        'Ridge': Ridge(alpha=1.0),
        'Lasso': Lasso(alpha=0.1, max_iter=10000),
        'ElasticNet': ElasticNet(alpha=0.1, l1_ratio=0.5, max_iter=10000)
    }

    tscv = TimeSeriesSplit(n_splits=5)

    best_model_name = None
    best_rmse = float('inf')
    best_model = None
    all_metrics = []

    for name, model in models.items():
        cv_rmses = []
        for train_idx, val_idx in tscv.split(X_train_val_scaled):
            X_cv_train, X_cv_val = X_train_val_scaled[train_idx], X_train_val_scaled[val_idx]
            y_cv_train, y_cv_val = y_train_val.iloc[train_idx], y_train_val.iloc[val_idx]

            model.fit(X_cv_train, y_cv_train)
            preds = model.predict(X_cv_val)
            cv_rmses.append(np.sqrt(mean_squared_error(y_cv_val, preds)))

        avg_cv_rmse = np.mean(cv_rmses)

        # Fit on all train_val data to evaluate on exclusive test set
        model.fit(X_train_val_scaled, y_train_val)
        test_preds = model.predict(X_test_scaled)

        rmse = np.sqrt(mean_squared_error(y_test, test_preds))
        mae = mean_absolute_error(y_test, test_preds)
        r2 = r2_score(y_test, test_preds)

        metrics = {
            'Model': name,
            'CV_RMSE': avg_cv_rmse,
            'Test_RMSE': rmse,
            'Test_MAE': mae,
            'Test_R2': r2
        }
        all_metrics.append(metrics)

        if rmse < best_rmse:
            best_rmse = rmse
            best_model_name = name
            best_model = model

    metrics_df = pd.DataFrame(all_metrics)

    # Final Backtesting on Test Set with best model
    best_test_preds = best_model.predict(X_test_scaled)
    backtest_df = pd.DataFrame({
        'Actual': y_test,
        'Predicted': best_test_preds,
        'Error': y_test - best_test_preds
    }, index=y_test.index)

    # Calculate Residual Std Dev for stochastic shocks
    residual_std = np.std(backtest_df['Error'])

    return best_model, scaler, metrics_df, backtest_df, residual_std, best_model_name

def simulate_future(df, model, scaler, residual_std, forecast_end_date='2027-12-31', lags=[1, 2, 3, 5, 10, 21], windows=[5, 10, 21, 63]):
    """
    Simulates future prices autoregressively until forecast_end_date.
    Includes stochastic shocks and confidence bands.
    """
    last_date = df.index.max()
    forecast_dates = pd.date_range(start=last_date + pd.Timedelta(days=1), end=forecast_end_date, freq='B')

    current_df = df.copy()
    projections = []

    np.random.seed(42)

    for date in forecast_dates:
        # Create features for the latest date
        # We only need the last row to predict the next value
        # But moving averages need a window of data

        # Latest available 'Close' is at current_df.index.max()
        # We need to compute features for the NEW date

        # To avoid repeated full computation, we just need the values for lags and windows
        feature_row = {}
        for lag in lags:
            feature_row[f'lag_{lag}'] = current_df['Close'].iloc[-lag]

        for window in windows:
            feature_row[f'ma_{window}'] = current_df['Close'].iloc[-window:].mean()

        # Prepare for prediction
        X_new = pd.DataFrame([feature_row])
        X_new_scaled = scaler.transform(X_new)

        # Base prediction
        pred_base = model.predict(X_new_scaled)[0]

        # Stochastic shock
        shock = np.random.normal(0, residual_std)
        pred_with_shock = pred_base + shock

        # Confidence bands (e.g., 95% interval)
        # In multi-step autoregressive forecasts, uncertainty compounds.
        # A common proxy is multiplying the base error by sqrt(steps_ahead).
        steps_ahead = len(projections) + 1
        compounded_std = residual_std * np.sqrt(steps_ahead)

        upper_bound = pred_base + 1.96 * compounded_std
        lower_bound = pred_base - 1.96 * compounded_std

        projections.append({
            'Date': date,
            'Forecast': pred_base,
            'Forecast_with_Shock': pred_with_shock,
            'Lower_95': lower_bound,
            'Upper_95': upper_bound
        })

        # Update current_df with the new prediction to use in next step (autoregressive)
        # We use pred_base for the next features to keep it stable, or pred_with_shock for "realism"
        # The prompt says "simulando así una incertidumbre real", so we'll use the stochastic one for the feedback loop
        new_row = pd.DataFrame({'Close': [pred_with_shock]}, index=[date])
        current_df = pd.concat([current_df, new_row])

    projection_df = pd.DataFrame(projections)
    projection_df.set_index('Date', inplace=True)
    return projection_df

def export_to_excel(metrics_df, backtest_df, projection_df, filename='Financial_Forecast_Report.xlsx'):
    """
    Exports the data to a multi-tab Excel file with professional formatting.
    """
    with pd.ExcelWriter(filename, engine='xlsxwriter') as writer:
        # 1. Model Evaluation Metrics
        metrics_df.to_excel(writer, sheet_name='Model Evaluation', index=False)

        # 2. Historical Backtesting
        backtest_df.to_excel(writer, sheet_name='Backtesting')

        # 3. Future Projections
        projection_df.to_excel(writer, sheet_name='Future Projections')

        workbook = writer.book

        # Define formats
        header_format = workbook.add_format({
            'bold': True,
            'text_wrap': True,
            'valign': 'top',
            'fg_color': '#D7E4BC',
            'border': 1
        })

        num_format = workbook.add_format({'num_format': '#,##0.00'})
        date_format = workbook.add_format({'num_format': 'yyyy-mm-dd'})

        # Apply formatting to each sheet
        sheets = {
            'Model Evaluation': (metrics_df, False),
            'Backtesting': (backtest_df, True),
            'Future Projections': (projection_df, True)
        }

        for sheet_name, (df, has_index) in sheets.items():
            worksheet = writer.sheets[sheet_name]

            # Format header
            if has_index:
                # Date index
                worksheet.write(0, 0, 'Date', header_format)
                for col_num, value in enumerate(df.columns.values):
                    worksheet.write(0, col_num + 1, value, header_format)

                # Format columns
                worksheet.set_column(0, 0, 15, date_format)
                worksheet.set_column(1, len(df.columns), 15, num_format)
            else:
                for col_num, value in enumerate(df.columns.values):
                    worksheet.write(0, col_num, value, header_format)

                # Format columns
                worksheet.set_column(0, len(df.columns) - 1, 15, num_format)
                # Ensure the first column (Model name) is not using num_format if it's text
                if sheet_name == 'Model Evaluation':
                    worksheet.set_column(0, 0, 15) # Default for text

    print(f"Report exported to {filename}")

if __name__ == "__main__":
    # Test data generation and feature engineering
    raw_data = generate_synthetic_data()
    featured_data = create_features(raw_data)

    best_model, scaler, metrics_df, backtest_df, residual_std, model_name = train_and_evaluate_models(featured_data)

    print("\nModel Evaluation Metrics:")
    print(metrics_df)
    print(f"\nBest Model: {model_name}")
    print(f"Residual Std Dev: {residual_std:.4f}")

    print("\nSimulating future projections...")
    projections = simulate_future(featured_data, best_model, scaler, residual_std)
    print(f"Projections generated until {projections.index.max()}")
    print(projections.head())

    print("\nExporting results to Excel...")
    export_to_excel(metrics_df, backtest_df, projections)
