
from sklearn.preprocessing import MinMaxScaler
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from torch import nn
import yaml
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

def prepare_sequences(data, past_days, feature_columns, target_columns):
    X, y, days = [], [], []
    for i in range(len(data) - past_days):
        # Input
        # past L days
        X.append(data.iloc[i:i + past_days][feature_columns].values)
        # Output   one day after the past L days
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
        self.lstm = nn.LSTM(input_dim, hidden_dim, num_layers, bidirectional=False,batch_first=True, dropout=dropout)
        self.fc = nn.Linear(hidden_dim, output_dim)
        self.activation = getattr(torch, activation) if activation != 'none' else None

    def forward(self, x):
        out, _ = self.lstm(x)
        out = self.fc(out[:, -1, :])
        if self.activation:
            out = self.activation(out)
        return out


class AttentionLSTM(nn.Module):
    def __init__(self, D_in, hidden_dim, D_out,
                 num_layers=1, activation='relu', dropout = 0.5):
        super(AttentionLSTM, self).__init__()

        # LSTM layer
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        bidirectional=False
        self.bidirectional = bidirectional
        self.lstm = nn.LSTM(input_dim, hidden_dim, num_layers, batch_first=True, bidirectional=bidirectional)

        # Attention layer
        self.attention = nn.Linear(hidden_dim * (2 if bidirectional else 1), 1, bias=False)

        # Fully connected layer
        self.fc = nn.Linear(hidden_dim * (2 if bidirectional else 1), output_dim)

    def forward(self, x):
        # x: (batch_size, seq_len, input_dim)
        lstm_out, _ = self.lstm(x)  # lstm_out: (batch_size, seq_len, hidden_dim)

        # Attention weights
        attention_scores = self.attention(lstm_out)  # (batch_size, seq_len, 1)
        attention_weights = torch.softmax(attention_scores, dim=1)  # (batch_size, seq_len, 1)

        # Weighted sum of LSTM outputs
        context_vector = torch.sum(attention_weights * lstm_out, dim=1)  # (batch_size, hidden_dim)

        # Output layer
        output = self.fc(context_vector)  # (batch_size, output_dim)
        return output, attention_weights
class AttentionLSTM2(nn.Module):

    def __init__(self, D_in, hidden_dim, D_out,
                 num_layers=1, activation='relu', dropout = 0.5):
        super(AttentionLSTM2, self).__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.bid = False
        if self.bid == True:
            D = 2
        else:
            D = 1
        # LSTM layer
        self.lstm = nn.LSTM(D_in, hidden_dim, num_layers,bidirectional=self.bid, batch_first=True, dropout=dropout)

        # Linear layers for query, key, value
        self.query_layer = nn.Linear(hidden_dim*D, hidden_dim*D)
        self.key_layer = nn.Linear(hidden_dim*D, hidden_dim*D)
        self.value_layer = nn.Linear(hidden_dim*D, hidden_dim*D)

        self.fc = nn.Linear(hidden_dim*D, D_out)
        self.sig = nn.Sigmoid()
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        lstm_out, _ = self.lstm(x)  # lstm_out: [batch_size, seq_len, hidden_dim]

        # Compute queries, keys, values
        queries = self.query_layer(lstm_out)
        keys = self.key_layer(lstm_out)
        values = self.value_layer(lstm_out)
        # Compute attention score
        attn_scores = torch.matmul(queries, keys.transpose(1, 2))
        # Scale attention scores
        attn_scores = attn_scores / (self.hidden_dim ** 0.5)
        # Normalize scores
        attn_weights = torch.softmax(attn_scores, dim=-1)

        # Weighted sum of values
        weighted_values = torch.matmul(attn_weights, values)  # [batch_size, seq_len, hidden_dim]
        context_vector = torch.sum(weighted_values, dim=1)
        x = self.fc(context_vector)  # [batch_size, num_classes]
        # x = self.dropout(x)
        # x = self.sig(x)
        return x
def train_model(model, train_loader, criterion, optimizer, epochs, save_path):
    for epoch in range(epochs):
        model.train()
        train_loss = 0.0

        for X_batch, y_batch in train_loader:
            # Forward pass
            predictions = model(X_batch)
            loss = criterion(predictions, y_batch)
            # Backward pass
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            train_loss += loss.item()

        avg_train_loss = train_loss / len(train_loader)
        print(f"Epoch {epoch+1}/{epochs}, Training Loss: {avg_train_loss:.4f}")

    torch.save(model.state_dict(), save_path)
    print(f"Model saved to {save_path}")
def train_model_with_r2(model, train_loader, criterion, optimizer, epochs, save_path):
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
        print(f"Epoch {epoch+1}/{epochs}, Training Loss: {avg_train_loss:.5f}, R²: {avg_train_r2*100:.2f}")

    # Save the trained model
    torch.save(model.state_dict(), save_path)
    print(f"Model saved to {save_path}")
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

class TimeSeriesDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]

def test_sequence(model, X_test_sample, day_test_sample):
    model.eval()
    with torch.no_grad():
        # Add batch dimension using unsqueeze
        input_tensor = torch.tensor(X_test_sample, dtype=torch.float32).unsqueeze(0)
        # Remove batch dimension using squeeze
        prediction = model(input_tensor).squeeze(0).numpy()
        print(f"Day: {day_test_sample}")
        print(f"Predicted: {prediction}")
        return prediction

if __name__ =="__main__":
    filename_config = 'configuration.yaml'
    stream = open(filename_config)
    config = yaml.safe_load(stream)

    csv_file_path = config["dataset"]

    merged_dataset = pd.read_csv(csv_file_path)
    input_features = ['N10D', 'GPRD', 'GPRD_ACT', 'GPRD_THREAT', 'GPRD_MA30',
                      'GPRD_MA7', 'Open', 'High', 'Low',
                      'Close','Volume']
    output_features = config['output']
    normalized_df,scalerY=normalize_features(merged_dataset,input_features,output_features)
    import joblib
    joblib.dump(scalerY, 'scaler.pkl')

    L = config["seq_len"]
    epochs=config['num_epoch']

    X, y, days = prepare_sequences(normalized_df, L, input_features, output_features)

    print(f"Input shape (X): {X.shape}")  # Shape: (samples, L, features)
    print(f"Output shape (y): {y.shape}")  # Shape: (samples, target_features)
    print(f"Days shape: {days.shape}")
    np.savez('prepared_data.npz', X=X, y=y, days=days)

    train_size = int(0.8 * len(X))
    test_size = len(X) - train_size

    X_train, X_test = X[:train_size], X[train_size:]
    y_train, y_test = y[:train_size], y[train_size:]
    days_train, days_test = days[:train_size], days[train_size:]

    train_dataset = TimeSeriesDataset(X_train, y_train)
    test_dataset = TimeSeriesDataset(X_test, y_test)

    batch_size = config['batch_size']
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)


# Model parameters
    # model parameters
    input_dim = X_train.shape[2]
    hidden_dim = config['lstm_hidden_size']
    output_dim = y_train.shape[1]
    num_layers = config['num_lstm_layers']
    activation = config['activation']
    dropout =  config['dropout']

    model = BitcoinLSTM(input_dim, hidden_dim, output_dim,
                        num_layers, activation=activation, dropout=dropout)
    #
    # model = AttentionLSTM2(input_dim, hidden_dim, output_dim,
    #                     num_layers, activation=activation, dropout=dropout)

    # loss , optimizer
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=config['learning_rate'])
    model_save_path = "bitcoin_lstm_model.pth"
    train_model_with_r2(model, train_loader,
                        criterion, optimizer, epochs=epochs, save_path=model_save_path)

    test_r2 = test_model_with_r2(model, test_loader, criterion)
    print(f"Final Test R² Score: {test_r2*100:.2f}")
    # example_index = 0  # Index of the sequence to test
    # test_sequence(model, X_test[example_index], days_test[example_index])