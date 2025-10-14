#Main file to run all defined functions

from ucimlrepo import fetch_ucirepo 
import pandas as pd 
import numpy as np 
from sklearn import preprocessing 
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
  
# fetch dataset 

air_quality = fetch_ucirepo(id=360) 
# data (as pandas dataframes) 
X = air_quality.data.features 
y = air_quality.data.targets 
  

X = X.replace(to_replace=-200, value=np.nan)
print(X)

X['Time'] = pd.to_timedelta(X['Time'])#time delta objects represent an amount of time in days, minutes, seconds
#so they could be used to add or subtract to traditional dt objects
X['Time'] = X['Time'].dt.total_seconds() #gets total seconds so its a flat number as compared to dt


X['Date'] = pd.to_datetime(X['Date'], format='%m/%d/%Y')
X['Date'] = X['Date'].astype('int64') /1_000_000_000

imputer = SimpleImputer(missing_values=np.nan, strategy='mean')
imputer.fit(X)

scaler = preprocessing.StandardScaler().fit(X)
X_scaled = scaler.transform(X)

# metadata 
#print(air_quality.metadata) 
  
# variable information 
#print(air_quality.variables) 

#print(X_scaled)
print(X)