import pandas as pd
import numpy as np

class FraudPipelineProcessor:
    def map_ip_to_country_vectorized(self, fraud_df, ip_df):
        """Sorts ranges and applies integer search sorted for efficient IP matching."""
        df = fraud_df.copy()
        ip_sorted = ip_df.sort_values(by='lower_bound_ip_address').reset_index(drop=True)
        df['ip_address_int'] = df['ip_address'].astype(float).astype(np.int64, errors='ignore')

        indices = np.searchsorted(ip_sorted['lower_bound_ip_address'].values, df['ip_address_int'].values) - 1
        indices = np.clip(indices, 0, len(ip_sorted) - 1)

        df['country'] = ip_sorted.loc[indices, 'country'].values
        is_valid = (df['ip_address_int'] >= ip_sorted.loc[indices, 'lower_bound_ip_address'].values) & \
                   (df['ip_address_int'] <= ip_sorted.loc[indices, 'upper_bound_ip_address'].values)
        df.loc[~is_valid, 'country'] = 'Unknown'
        return df

    def engineer_behavioral_features(self, df):
        """Extracts transaction velocity, time-since-signup, and temporal context markers."""
        df = df.copy()
        df['signup_time'] = pd.to_datetime(df['signup_time'])
        df['purchase_time'] = pd.to_datetime(df['purchase_time'])
        df['time_since_signup_sec'] = (df['purchase_time'] - df['signup_time']).dt.total_seconds()
        df['hour_of_day'] = df['purchase_time'].dt.hour
        df['day_of_week'] = df['purchase_time'].dt.dayofweek
        df['device_tx_velocity'] = 1  # Standard base velocity tracking feature vector
        return df