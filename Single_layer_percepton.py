import csv
import os
import numpy as np



# Activation Functions

def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def tanh(z):
    return np.tanh(z)


def relu(z):
    return np.maximum(0, z)


def linear(z):
    return z



# Activation Derivatives


def sigmoid_deriv(y):
    return y * (1 - y)


def tanh_deriv(y):
    return 1 - y ** 2


def relu_deriv(z):
    return (z > 0).astype(float)


def linear_deriv(z):
    return 1.0


# Loss Functions


def mse_loss(pred, target):
    return (pred - target) ** 2


def mse_deriv(pred, target):
    return 2 * (pred - target)


def bce_loss(pred, target):
    eps = 1e-12
    pred = np.clip(pred, eps, 1 - eps)
    return -(target * np.log(pred) + (1 - target) * np.log(1 - pred))


def bce_deriv(pred, target):
    eps = 1e-12
    pred = np.clip(pred, eps, 1 - eps)
    return (pred - target) / (pred * (1 - pred))


# CSV Dataset Input Parser


def load_csv_data(filepath):
    X_list = []
    Y_list = []

    with open(filepath, mode='r', encoding='utf-8') as file:
        reader = csv.reader(file)
        next(reader)  # Skip header row

        for row in reader:
            # Clean up row: skip completely empty rows or whitespace-only rows
            row = [val.strip() for val in row if val.strip()]
            if not row:
                continue

            try:
                float_row = [float(val) for val in row]

                # row[0] is the 1.00 dummy column -> we skip it.
                # row[-1] is the target class label.
                # Everything in between represents your dynamic features.
                X_list.append(float_row[1:-1])
                Y_list.append(float_row[-1])
            except ValueError as e:
                print(f"Skipping problematic or malformed data row: {row} -> Error: {e}")
                continue

    return np.array(X_list), np.array(Y_list)



# Load Dataset Arrays


script_dir = os.path.dirname(os.path.abspath(__file__))

possible_files = [
    "Single Layer Perceptron Dataset.csv",
    "Single Layer Percepton Dataset.csv",
]

dataset_path = None
for name in possible_files:
    candidate = os.path.join(script_dir, name)
    if os.path.exists(candidate):
        dataset_path = candidate
        break

print("Script directory:", script_dir)
print("Files in script directory:", os.listdir(script_dir))

if dataset_path is None:
    raise FileNotFoundError(
        "Dataset not found. Expected one of: " + str(possible_files)
    )

print("Using dataset:", dataset_path)
X_train, Y_train = load_csv_data(dataset_path)

# For testing, we can evaluate back on the training set
# or you can change this to a separate file like load_csv_data("test.csv")
X_test, Y_test = X_train, Y_train

samples = X_train.shape[0]
n = X_train.shape[1]


# Configurations & Model Hyperparameters


np.random.seed(42)  # For consistent, reproducible results
weights = np.random.randn(n)
bias = np.random.randn()

lr = 0.5
epochs = 500

activation_choice = "1"  # Default: 1. Sigmoid
loss_choice = "2"  # Default: 2. Binary Cross Entropy (BCE)


# Training


print("Training started...")
for epoch in range(epochs):

    total_loss = 0

    for X, target in zip(X_train, Y_train):

   
        # Forward Pass
        

        z = np.dot(X, weights) + bias

        if activation_choice == "1":
            y = sigmoid(z)
            da_dz = sigmoid_deriv(y)

        elif activation_choice == "2":
            y = tanh(z)
            da_dz = tanh_deriv(y)

        elif activation_choice == "3":
            y = relu(z)
            da_dz = relu_deriv(z)

        elif activation_choice == "4":
            y = linear(z)
            da_dz = linear_deriv(z)

        else:
            print("Invalid activation choice")
            exit()


        # Loss

        if loss_choice == "1":
            loss = mse_loss(y, target)
            dL_da = mse_deriv(y, target)

        elif loss_choice == "2":
            if activation_choice != "1":
                print("\nWarning: BCE works best with Sigmoid activation.")
            loss = bce_loss(y, target)
            dL_da = bce_deriv(y, target)

        else:
            print("Invalid loss choice")
            exit()

        total_loss += loss

  
        # Backpropagation
   

        delta = dL_da * da_dz

        dW = delta * X
        dB = delta


        # Gradient Descent

        weights -= lr * dW
        bias -= lr * dB

    # Tracking optimization curves every 50 epochs
    if (epoch + 1) % 50 == 0 or epoch == 0:
        avg_loss = total_loss / samples
        print(f"Epoch {epoch + 1:3d}: Loss = {avg_loss:.6f}")


# Final Model

print("\n----- TRAINED MODEL -----")
print("Weights:", weights)
print("Bias:", bias)

# Final Predictions Evaluation


print("\n----- EVALUATION -----")
correct_predictions = 0

for i, (X, target) in enumerate(zip(X_test, Y_test), start=1):

    z = np.dot(X, weights) + bias

    if activation_choice == "1":
        pred = sigmoid(z)
    elif activation_choice == "2":
        pred = tanh(z)
    elif activation_choice == "3":
        pred = relu(z)
    else:
        pred = linear(z)

    # Class choice evaluation
    binary_pred = 1.0 if pred >= 0.5 else 0.0
    if binary_pred == target:
        correct_predictions += 1

    print(
        f"Sample {i}: "
        f"Target = {target:.1f}, "
        f"Raw Output = {pred:.6f} -> "
        f"Predicted Class = {int(binary_pred)}"
    )

accuracy = (correct_predictions / len(X_test)) * 100
print(f"\nModel Accuracy: {accuracy:.2f}%")