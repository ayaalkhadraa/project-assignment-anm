from sklearn.preprocessing import MinMaxScaler
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from torch import nn
import yaml
import matplotlib.pyplot as plt

def normalize_features(merged_data, input_features, output_features):
    scaler = MinMaxScaler()
    scalerY = MinMaxScaler()

    normalized_data = scalerY.fit_transform(merged_data[output_features])
    normalized_data = scaler.fit_transform(merged_data[input_features])
    normalized_df = pd.DataFrame(normalized_data, columns=input_features)
    normalized_df['DAY'] = merged_data['DAY']

    return normalized_df, scalerY

def prepare_sequences(data, past_days, feature_columns, target_columns):
    X, y, days = [], [], []
    for i in range(len(data) - past_days):
        X.append(data.iloc[i:i + past_days][feature_columns].values)
        y.append(data.iloc[i + past_days][target_columns].values)
        days.append(data.iloc[i + past_days]['DAY'])
    return np.array(X), np.array(y), np.array(days)

from sklearn.metrics import r2_score

def calculate_r2(y_true, y_pred):
    y_true_np = y_true.detach().cpu().numpy()
    y_pred_np = y_pred.detach().cpu().numpy()
    r2 = r2_score(y_true_np, y_pred_np, multioutput='uniform_average')
    return r2

class BitcoinLSTM(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim, num_layers, activation='relu', dropout=0.0):
        super(BitcoinLSTM, self).__init__()
        self.lstm = nn.LSTM(input_dim, hidden_dim, num_layers, bidirectional=False, batch_first=True, dropout=dropout)
        self.fc = nn.Linear(hidden_dim, output_dim)
        self.activation = getattr(torch, activation) if activation != 'none' else None

    def forward(self, x):
        out, _ = self.lstm(x)
        out = self.fc(out[:, -1, :])
        if self.activation:
            out = self.activation(out)
        return out

class TimeSeriesDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]

def plot_loss_curve(loss_history, save_path="training_loss_curve.png"):
    plt.figure(figsize=(8, 6))
    plt.plot(loss_history, label="Training Loss", color='blue')
    plt.xlabel("Epochs")
    plt.ylabel("Loss (MSE)")
    plt.title("Training Loss Curve")
    plt.legend()
    plt.grid(True)
    plt.savefig(save_path)
    print(f"Training loss curve saved to {save_path}")
    plt.show()

def train_model_with_r2_and_loss_curve(model, train_loader, criterion, optimizer, epochs, save_path):
    loss_history = []

    for epoch in range(epochs):
        model.train()
        train_loss = 0.0
        train_r2 = 0.0

        for X_batch, y_batch in train_loader:
            # Forward pass
            predictions = model(X_batch)
            loss = criterion(predictions, y_batch)

            # Backward pass and optimization
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            train_loss += loss.item()
            train_r2 += calculate_r2(y_batch, predictions)

        avg_train_loss = train_loss / len(train_loader)
        avg_train_r2 = train_r2 / len(train_loader)

        loss_history.append(avg_train_loss)  # Save the loss for this epoch
        print(f"Epoch {epoch+1}/{epochs}, Training Loss: {avg_train_loss:.5f}, R²: {avg_train_r2*100:.2f}")

    # Save the trained model
    torch.save(model.state_dict(), save_path)
    print(f"Model saved to {save_path}")

    # Plot the loss curve
    plot_loss_curve(loss_history)

def test_model_with_r2(model, test_loader, criterion):
    model.eval()
    test_loss = 0.0
    test_r2 = 0.0

    with torch.no_grad():
        for X_batch, y_batch in test_loader:
            predictions = model(X_batch)
            loss = criterion(predictions, y_batch)

            test_loss += loss.item()
            test_r2 += calculate_r2(y_batch, predictions)

    avg_test_loss = test_loss / len(test_loader)
    avg_test_r2 = test_r2 / len(test_loader)
    print(f"Test Loss: {avg_test_loss:.5f}, R²: {avg_test_r2:.4f}")
    return avg_test_r2

if __name__ == "__main__":
    filename_config = 'configuration.yaml'
    stream = open(filename_config)
    config = yaml.safe_load(stream)

    csv_file_path = config["dataset"]
    merged_dataset = pd.read_csv(csv_file_path)
    input_features = ['N10D', 'GPRD', 'GPRD_ACT', 'GPRD_THREAT', 'GPRD_MA30',
                      'GPRD_MA7', 'Open', 'High', 'Low', 'Close', 'Volume']
    output_features = config['output']
    normalized_df, scalerY = normalize_features(merged_dataset, input_features, output_features)

    import joblib
    joblib.dump(scalerY, 'scaler.pkl')

    L = config["seq_len"]
    epochs = config['num_epoch']

    X, y, days = prepare_sequences(normalized_df, L, input_features, output_features)
    train_size = int(0.8 * len(X))

    X_train, X_test = X[:train_size], X[train_size:]
    y_train, y_test = y[:train_size], y[train_size:]
    days_train, days_test = days[:train_size], days[train_size:]

    print("Trainingszeitraum:", days_train[0], "bis", days_train[-1])
    print("Testzeitraum:", days_test[0], "bis", days_test[-1])

    train_dataset = TimeSeriesDataset(X_train, y_train)
    test_dataset = TimeSeriesDataset(X_test, y_test)

    batch_size = config['batch_size']
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    input_dim = X_train.shape[2]
    hidden_dim = config['lstm_hidden_size']
    output_dim = y_train.shape[1]
    num_layers = config['num_lstm_layers']
    activation = config['activation']
    dropout = config['dropout']

    model = BitcoinLSTM(input_dim, hidden_dim, output_dim,
                        num_layers, activation=activation, dropout=dropout)

    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=config['learning_rate'])
    model_save_path = "bitcoin_lstm_model.pth"

    train_model_with_r2_and_loss_curve(model, train_loader,
                                       criterion, optimizer, epochs=epochs, save_path=model_save_path)

    test_r2 = test_model_with_r2(model, test_loader, criterion)
    print(f"Final Test R² Score: {test_r2*100:.2f}")
