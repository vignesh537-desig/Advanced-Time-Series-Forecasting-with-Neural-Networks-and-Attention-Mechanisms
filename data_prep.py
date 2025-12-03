"""
Data Preprocessing Pipeline for Time Series Forecasting
Handles data acquisition, preprocessing, scaling, and window creation
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from typing import Tuple, Optional
import warnings
warnings.filterwarnings('ignore')


class TimeSeriesPreprocessor:
    """
    Comprehensive preprocessing pipeline for multivariate time series data.
    Includes scaling, differencing, and look-back window creation.
    """
    
    def __init__(self, seq_length: int = 96, pred_horizon: int = 24, 
                 scaling_method: str = 'standard'):
        """
        Initialize preprocessor with configuration.
        
        Args:
            seq_length: Length of input sequence (look-back window)
            pred_horizon: Number of steps to forecast ahead
            scaling_method: 'standard' or 'minmax'
        """
        self.seq_length = seq_length
        self.pred_horizon = pred_horizon
        self.scaling_method = scaling_method
        self.scaler = StandardScaler() if scaling_method == 'standard' else MinMaxScaler()
        self.feature_scalers = {}
        
    def load_and_generate_data(self, n_samples: int = 10000, 
                               n_features: int = 7) -> pd.DataFrame:
        """
        Generate synthetic multivariate time series data mimicking energy load patterns.
        Includes trend, seasonality, and noise components.
        
        Args:
            n_samples: Number of time steps to generate
            n_features: Number of features (variables) in the dataset
            
        Returns:
            DataFrame with multivariate time series data
        """
        np.random.seed(42)
        
        # Time index
        time_idx = np.arange(n_samples)
        
        # Create base patterns
        # Daily seasonality (24-hour cycle)
        daily_pattern = np.sin(2 * np.pi * time_idx / 24)
        
        # Weekly seasonality (168-hour cycle)
        weekly_pattern = np.sin(2 * np.pi * time_idx / 168)
        
        # Trend component
        trend = 0.0001 * time_idx
        
        # Generate features
        data = {}
        for i in range(n_features):
            # Each feature has different weights for components
            feature_data = (
                50 + trend * (i + 1) +
                10 * daily_pattern * np.random.uniform(0.8, 1.2) +
                5 * weekly_pattern * np.random.uniform(0.5, 1.0) +
                np.random.normal(0, 2, n_samples)  # Noise
            )
            
            # Add some non-linear interactions
            if i > 0:
                feature_data += 0.1 * data[f'feature_{i-1}'] * np.random.uniform(0.5, 1.5)
            
            data[f'feature_{i}'] = feature_data
        
        df = pd.DataFrame(data)
        
        # Add timestamp
        df['timestamp'] = pd.date_range(start='2023-01-01', periods=n_samples, freq='H')
        
        return df
    
    def create_sequences(self, data: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Create look-back windows for time series modeling.
        
        Args:
            data: Scaled time series data (n_samples, n_features)
            
        Returns:
            X: Input sequences (n_sequences, seq_length, n_features)
            y: Target sequences (n_sequences, pred_horizon, n_features)
        """
        X, y = [], []
        
        for i in range(len(data) - self.seq_length - self.pred_horizon + 1):
            # Input sequence
            X.append(data[i:i + self.seq_length])
            
            # Target sequence (next pred_horizon steps)
            y.append(data[i + self.seq_length:i + self.seq_length + self.pred_horizon])
        
        return np.array(X), np.array(y)
    
    def fit_transform(self, df: pd.DataFrame, 
                     target_cols: Optional[list] = None) -> Tuple[np.ndarray, np.ndarray]:
        """
        Fit scaler and transform data, then create sequences.
        
        Args:
            df: DataFrame with time series data
            target_cols: List of column names to use (if None, use all numeric columns)
            
        Returns:
            X: Input sequences
            y: Target sequences
        """
        # Select columns
        if target_cols is None:
            target_cols = df.select_dtypes(include=[np.number]).columns.tolist()
            if 'timestamp' in target_cols:
                target_cols.remove('timestamp')
        
        # Extract and scale data
        data = df[target_cols].values
        scaled_data = self.scaler.fit_transform(data)
        
        # Create sequences
        X, y = self.create_sequences(scaled_data)
        
        print(f"Created sequences - X shape: {X.shape}, y shape: {y.shape}")
        return X, y
    
    def transform(self, df: pd.DataFrame, target_cols: Optional[list] = None) -> Tuple[np.ndarray, np.ndarray]:
        """
        Transform new data using fitted scaler.
        
        Args:
            df: DataFrame with time series data
            target_cols: List of column names to use
            
        Returns:
            X: Input sequences
            y: Target sequences
        """
        if target_cols is None:
            target_cols = df.select_dtypes(include=[np.number]).columns.tolist()
            if 'timestamp' in target_cols:
                target_cols.remove('timestamp')
        
        data = df[target_cols].values
        scaled_data = self.scaler.transform(data)
        
        X, y = self.create_sequences(scaled_data)
        return X, y
    
    def inverse_transform(self, data: np.ndarray) -> np.ndarray:
        """
        Reverse scaling transformation.
        
        Args:
            data: Scaled data
            
        Returns:
            Original scale data
        """
        # Handle different shapes
        original_shape = data.shape
        
        if len(original_shape) == 3:
            # Reshape from (batch, seq, features) to (batch*seq, features)
            data_reshaped = data.reshape(-1, original_shape[-1])
            inverse = self.scaler.inverse_transform(data_reshaped)
            return inverse.reshape(original_shape)
        else:
            return self.scaler.inverse_transform(data)
    
    def train_val_test_split(self, X: np.ndarray, y: np.ndarray, 
                            train_ratio: float = 0.7, 
                            val_ratio: float = 0.15) -> Tuple:
        """
        Split sequences into train, validation, and test sets.
        
        Args:
            X: Input sequences
            y: Target sequences
            train_ratio: Proportion for training
            val_ratio: Proportion for validation
            
        Returns:
            X_train, X_val, X_test, y_train, y_val, y_test
        """
        n_samples = len(X)
        train_end = int(n_samples * train_ratio)
        val_end = int(n_samples * (train_ratio + val_ratio))
        
        X_train, y_train = X[:train_end], y[:train_end]
        X_val, y_val = X[train_end:val_end], y[train_end:val_end]
        X_test, y_test = X[val_end:], y[val_end:]
        
        print(f"\nData split:")
        print(f"Train: {X_train.shape[0]} samples")
        print(f"Val: {X_val.shape[0]} samples")
        print(f"Test: {X_test.shape[0]} samples")
        
        return X_train, X_val, X_test, y_train, y_val, y_test


if __name__ == "__main__":
    # Example usage
    print("=== Time Series Data Preprocessing ===\n")
    
    # Initialize preprocessor
    preprocessor = TimeSeriesPreprocessor(seq_length=96, pred_horizon=24)
    
    # Generate synthetic data
    print("Generating synthetic multivariate time series data...")
    df = preprocessor.load_and_generate_data(n_samples=10000, n_features=7)
    print(f"Generated data shape: {df.shape}")
    print(f"\nFirst few rows:\n{df.head()}")
    
    # Preprocess and create sequences
    print("\n\nPreprocessing data and creating sequences...")
    X, y = preprocessor.fit_transform(df)
    
    # Split data
    print("\nSplitting data...")
    X_train, X_val, X_test, y_train, y_val, y_test = preprocessor.train_val_test_split(X, y)
    
    print("\n✓ Data preprocessing complete!")
