# Load the trained model
import numpy as np
import torch
from Training import BitcoinLSTM
from matplotlib.ticker import MaxNLocator
import yaml
import joblib
from sklearn.metrics import r2_score, mean_squared_error

def load_model(model_class, model_path, *model_args):
    model = model_class(*model_args)
    model.load_state_dict(torch.load(model_path))
    model.eval()
    print(f"Model loaded from {model_path}")
    return model

def denormalize_data(scaler, normalized_data):
    return scaler.inverse_transform(normalized_data)

def random_model_baseline(y_test, scaler):
    random_predictions = np.random.uniform(
        low=y_test.min(axis=0), high=y_test.max(axis=0), size=y_test.shape
    )
    return denormalize_data(scaler, random_predictions)

def test_sequence_and_plot_with_baseline(model, X_test, y_test, days_test, scaler, start_index, config, days_to_plot=365):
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

    # Generate random baseline predictions
    random_predictions = random_model_baseline(true_values, scaler)

    # Denormalize
    predictions_denormalized = denormalize_data(scaler, predictions)
    true_values_denormalized = denormalize_data(scaler, true_values)

    # Format the days for the x-axis
    formatted_days = [format_day(int(day)) for day in selected_days]

    # Plot the results
    import matplotlib.pyplot as plt
    for i, label in enumerate(config['output']):
        plt.figure(figsize=(14, 7))

        plt.plot(formatted_days, true_values_denormalized[:, i], label=f"True {label}", alpha=0.7)
        plt.plot(formatted_days, predictions_denormalized[:, i], label=f"Predicted {label}", linestyle='--')
        plt.plot(formatted_days, random_predictions[:, i], label=f"Random {label}", linestyle=':')

        plt.legend()
        plt.title(f"True vs Predicted vs Random Baseline Bitcoin {label} Prices")
        plt.xlabel("Days")
        plt.ylabel("Prices")
        plt.xticks(formatted_days[::10], rotation=10)
        plt.gca().xaxis.set_major_locator(MaxNLocator(integer=True, prune='both'))
        plt.grid(True)
        plt.tight_layout()
        plt.show()

    # Calculate and print metrics
    for i, label in enumerate(config['output']):
        r2_model = r2_score(true_values_denormalized[:, i], predictions_denormalized[:, i])
        r2_random = r2_score(true_values_denormalized[:, i], random_predictions[:, i])
        mse_model = mean_squared_error(true_values_denormalized[:, i], predictions_denormalized[:, i])
        mse_random = mean_squared_error(true_values_denormalized[:, i], random_predictions[:, i])

        print(f"{label} - Model R²: {r2_model:.4f}, Random R²: {r2_random:.4f}")
        print(f"{label} - Model MSE: {mse_model:.4f}, Random MSE: {mse_random:.4f}")

def format_day(day):
    day_str = str(day)
    return f"{day_str[:4]}/{day_str[4:6]}/{int(day_str[6:])}"

if __name__ == "__main__":
    filename_config = 'configuration.yaml'
    stream = open(filename_config)
    config = yaml.safe_load(stream)

    model_save_path = "bitcoin_lstm_model.pth"
    data = np.load('prepared_data.npz')
    X, y, days = data['X'], data['y'], data['days']

    print(f"Input shape (X): {X.shape}")
    print(f"Output shape (y): {y.shape}")
    print(f"Days shape: {days.shape}")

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

    scaler = joblib.load('scaler.pkl')
    test_sequence_and_plot_with_baseline(
        model=trained_model,
        X_test=X_test,
        y_test=y_test,
        days_test=days_test,
        scaler=scaler,
        start_index=0,
        config=config,
        days_to_plot=365+365+365
    )
