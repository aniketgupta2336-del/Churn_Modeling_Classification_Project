import pandas as pd
from sklearn.preprocessing import LabelEncoder,StandardScaler

def preprocessing_data(df):
    df = df.dropna()

    drop_cols = ['RowNumber', 'CustomerId', 'Surname']
    df = df.drop(columns=drop_cols)

    le = LabelEncoder()
    for col in df.select_dtypes(include='object').columns:
        df[col] = le.fit_transform(df[col])
        
    X = df.drop(columns=['Exited'])
    y = df['Exited']

    scaler = StandardScaler()
    X = scaler.fit_transform(X)

    return X,y
