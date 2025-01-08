# Load the trained model
import numpy as np
import torch
from Training import BitcoinLSTM,AttentionLSTM2
from matplotlib.ticker import MaxNLocator
import yaml
def load_model(model_class, model_path, *model_args):
    model = model_class(*model_args)
    model.load_state_dict(torch.load(model_path))
    model.eval()
    print(f"Model loaded from {model_path}")
    return model


def denormalize_data(scaler, normalized_data):

    return scaler.inverse_transform(normalized_data)
def test_sequence_and_plot(model, X_test, y_test, days_test,scaler, start_index, config,days_to_plot=365):

    model.eval()
    predictions = []
    true_values = []
    selected_days = []

    with torch.no_grad():
        for i in range(start_index, start_index + days_to_plot):
            if i >= len(X_test):
                break
            input_tensor = torch.tensor(X_test[i], dtype=torch.float32).unsqueeze(0)  # Add batch dimension
            prediction = model(input_tensor).squeeze(0).numpy()
            predictions.append(prediction)
            true_values.append(y_test[i])
            selected_days.append(days_test[i])  # Store the corresponding DAY

    predictions = np.array(predictions)
    true_values = np.array(true_values)

    def denormalize_data(scaler, normalized_data):
        return scaler.inverse_transform(normalized_data)
    # Denormalize
    predictions_denormalized = denormalize_data(scaler, predictions)
    true_values_denormalized = denormalize_data(scaler, true_values)

    # Format the days for the x-axis
    formatted_days = [format_day(int(day)) for day in selected_days]
    # Plot the results
    import matplotlib.pyplot as plt
    for i, label in enumerate(config['output']):#, 'Volume']):
        plt.figure(figsize=(14, 7))

        plt.plot(formatted_days, true_values_denormalized[:, i], label=f"True {label}", alpha=0.7)
        plt.plot(formatted_days, predictions_denormalized[:, i], label=f"Predicted {label}", linestyle='--')
        plt.legend()
        plt.title(f"True vs Predicted Bitcoin {label} Prices")
        plt.xlabel("Days")
        plt.ylabel("Prices")
        plt.xticks(formatted_days[::10], rotation=10)

        plt.gca().xaxis.set_major_locator(MaxNLocator(integer=True, prune='both'))


        # plt.xticks(rotation=90)
        plt.grid(True)#True
        plt.tight_layout()

        plt.show()


def test_sequence_and_plot_2(model, X_test, y_test, days_test, start_index, days_to_plot=365):
    model.eval()
    with torch.no_grad():
        predictions = []
        true_values = []
        for i in range(start_index, start_index + days_to_plot):
            input_tensor = torch.tensor(X_test[i], dtype=torch.float32).unsqueeze(0)
            prediction = model(input_tensor).squeeze(0).numpy()
            predictions.append(prediction)
            true_values.append(y_test[i])

    predictions = np.array(predictions)
    true_values = np.array(true_values)

    import matplotlib.pyplot as plt
    plt.figure(figsize=(12, 6))
    for i, label in enumerate(['Open', 'High', 'Low', 'Close', 'Volume']):
        plt.plot(true_values[:, i], label=f"True {label}", alpha=0.7)
        plt.plot(predictions[:, i], label=f"Predicted {label}", linestyle='--')
    plt.legend()
    plt.title("Inference Plot: True vs Predicted Bitcoin Prices")
    plt.xlabel("Days")
    plt.ylabel("Normalized Values")
    plt.show()


def format_day(day):
    day_str = str(day)
    return f"{day_str[:4]}/{day_str[4:6]}/{int(day_str[6:])}"
if __name__ =="__main__":
    filename_config = 'configuration.yaml'
    stream = open(filename_config)
    config = yaml.safe_load(stream)

    model_save_path = "bitcoin_lstm_model.pth"
    data = np.load('prepared_data.npz')
    X, y, days = data['X'], data['y'], data['days']

    print(f"Input shape (X): {X.shape}")
    print(f"Output shape (y): {y.shape}")
    print(f"Days shape: {days.shape}")
    # np.savez('prepared_data.npz', X=X, y=y, days=days)

    train_size = int(0.8 * len(X))
    test_size = len(X) - train_size
    X_train, X_test = X[:train_size], X[train_size:]
    y_train, y_test = y[:train_size], y[train_size:]
    days_train, days_test = days[:train_size], days[train_size:]

    input_dim = X_train.shape[2]
    hidden_dim = config["lstm_hidden_size"]
    output_dim = y_train.shape[1]
    num_layers = config["num_lstm_layers"]
    activation = config["activation"]
    dropout = config["dropout"]
    # Load the saved model
    trained_model = load_model(
        BitcoinLSTM,
        model_save_path,
        input_dim,
        hidden_dim,
        output_dim,
        num_layers,
        activation,
        dropout
    )
    import joblib
    scaler = joblib.load('scaler.pkl')
    test_sequence_and_plot(
        model=trained_model,
        X_test=X_test,
        y_test=y_test,
        days_test=days_test,
        scaler=scaler,
        start_index=0,
        config=config,
        days_to_plot=365+365+365
    )


