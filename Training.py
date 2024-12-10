import pandas as pd
from sklearn.preprocessing import MinMaxScaler

def normalize_features(merged_data,input_features,output_features):
    # features = ['N10D', 'GPRD', 'GPRD_ACT', 'GPRD_THREAT', 'GPRD_MA30', 'GPRD_MA7', 'Open', 'High', 'Low', 'Close',
    #             'Volume']
    scaler = MinMaxScaler()

    scalerY = MinMaxScaler()
    normalized_data = scalerY.fit_transform(merged_data[output_features])

    normalized_data = scaler.fit_transform(merged_data[input_features])
    normalized_df = pd.DataFrame(normalized_data, columns=input_features)
    # Add the DAY column back
    normalized_df['DAY'] = merged_data['DAY']

    return normalized_df,scalerY