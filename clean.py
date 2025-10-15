#Save cleaning code from original implementation

from ucimlrepo import fetch_ucirepo 
import pandas as pd 
import numpy as np 
from sklearn import preprocessing 
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
# fetch dataset 

air_quality = fetch_ucirepo(id=360) 
X = air_quality.data.features
y = X['CO(GT)']
X = X.drop(['CO(GT)'],axis=1) # X now only contains features

# preprocessing
X = X.replace(to_replace=-200, value=np.nan)

#convert these string values to numeric values in form of seconds
X['Time'] = pd.to_timedelta(X['Time'])
X['Time'] = X['Time'].dt.total_seconds() 

# do same for date
X['Date'] = pd.to_datetime(X['Date'], format='%m/%d/%Y')
X['Date'] = (X['Date'].astype('int64') / 1_000_000_000) # Convert to timestamp

# imputation of missing values
imputer = SimpleImputer(missing_values=np.nan, strategy='mean')
X[:] = imputer.fit_transform(X) 

# scaling
scaler = preprocessing.StandardScaler().fit(X)
X_scaled = scaler.transform(X)

X_scaled_df = pd.DataFrame(X_scaled, columns=X.columns)#make it a df again
df_full_scaled = X_scaled_df.copy() 
df_full_scaled['CO(GT)'] = y 

#correlation matrix
full_corr_matrix = df_full_scaled.corr()

# sort features by correlation w target
target_corr = full_corr_matrix['CO(GT)'].abs().sort_values(ascending=False)
target_corr = target_corr.drop('CO(GT)')# remove targets correlation w itself

# defining threshold for removal
threshold = 0.05
low_corr_features = target_corr[target_corr < threshold].index.tolist()

X_pruned = X_scaled_df.drop(columns=low_corr_features)#final pruned df that removes low corr features

