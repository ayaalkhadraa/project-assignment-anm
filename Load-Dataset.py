import pandas as pd

def read_GPR():
    csv_file_path = "C:/Users/ayagr/OneDrive/Desktop/usw-deep/data_gpr_daily_recent_.csv"

    columns_to_read = ["DAY", "N10D", "GPRD", "GPRD_ACT", "GPRD_THREAT", "GPRD_MA30", "GPRD_MA7"]
    geopolitical_data = pd.read_csv(csv_file_path, usecols=columns_to_read)

    print(geopolitical_data.head())
    return geopolitical_data


def read_bit_convert():
    bitcoin_csv_path = "C:/Users/ayagr/OneDrive/Desktop/usw-deep/btcusd_1-min_data.csv"
    bitcoin_data = pd.read_csv(bitcoin_csv_path)
    # Convert 'Timestamp' to datetime
    bitcoin_data['Timestamp'] = pd.to_datetime(bitcoin_data['Timestamp'], unit='s')

    bitcoin_data['Timestamp'] = bitcoin_data['Timestamp'].dt.strftime('%Y%m%d')
    bitcoin_data = bitcoin_data.rename(columns={'Timestamp': 'Day'})

    rows_per_day = 24 * 60

    daily_averages = []

    # Loop over the data in 24*60-min windows
    for i in range(839, len(bitcoin_data), rows_per_day):
        window = bitcoin_data.iloc[i:i + rows_per_day]
        if len(window) == rows_per_day:
            daily_mean = {
                'Day': window['Day'].iloc[0],
                'Open': window['Open'].mean(),
                'High': window['High'].mean(),
                'Low': window['Low'].mean(),
                'Close': window['Close'].mean(),
                'Volume': window['Volume'].mean()
            }
            daily_averages.append(daily_mean)

    daily_bitcoin_data = pd.DataFrame(daily_averages)

    print(daily_bitcoin_data.head())

    daily_bitcoin_data.to_csv("daily_bitcoin_data2.csv", index=False)

def read_daily_bitcoin():
    csv_file_path = "C:/Users/ayagr/OneDrive/Desktop/usw-deep/daily_bitcoin_data.csv"

    # columns_to_read = ["DAY", "N10D", "GPRD", "GPRD_ACT", "GPRD_THREAT", "GPRD_MA30", "GPRD_MA7"]
    data = pd.read_csv(csv_file_path)
    return data

def combine_datasets(gpr_data,daily_bitcoin_data):
    gpr_data['DAY'] = gpr_data['DAY'].astype(int)
    daily_bitcoin_data['Day'] = daily_bitcoin_data['Day'].astype(int)

    # Find the overlapping date range
    start_date = max(gpr_data['DAY'].min(), daily_bitcoin_data['Day'].min())
    end_date = min(gpr_data['DAY'].max(), daily_bitcoin_data['Day'].max())

    # Filter both DataFrames to include only rows within the overlapping range
    filtered_gpr_data = gpr_data[(gpr_data['DAY'] >= start_date) & (gpr_data['DAY'] <= end_date)]
    filtered_bitcoin_data = daily_bitcoin_data[
        (daily_bitcoin_data['Day'] >= start_date) & (daily_bitcoin_data['Day'] <= end_date)]

    filtered_bitcoin_data = filtered_bitcoin_data.rename(columns={'Day': 'DAY'})

    merged_data = pd.merge(filtered_gpr_data, filtered_bitcoin_data, on='DAY', how='inner')

    # Display the resulting merged DataFrame
    print(merged_data.head())

    # Optionally, save the merged dataset to a CSV file
    merged_data.to_csv("merged_data.csv", index=False)



if __name__ =="__main__":
    gpr_data = read_GPR()
    # read_bit_convert()
    daily_bitcoin_data=read_daily_bitcoin()


    combine_datasets(gpr_data,daily_bitcoin_data)