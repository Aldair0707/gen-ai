import torch
import torch.nn as nn
import torch.optim as optim
from flask import Flask, jsonify, request

app = Flask(__name__)

# -----------------------------
# Modelo Autoencoder
# -----------------------------
class Autoencoder(nn.Module):

    def __init__(self):
        super().__init__()

        self.encoder = nn.Sequential(
            nn.Linear(3,2),
            nn.Sigmoid()
        )

        self.decoder = nn.Sequential(
            nn.Linear(2,3),
            nn.Sigmoid()
        )

    def forward(self, x):
        z = self.encoder(x)
        x_hat = self.decoder(z)
        return x_hat

def train_model():
    x_train = torch.tensor([[1.0, 0.0, 1.0]])
    local_model = Autoencoder()
    criterion = nn.MSELoss()
    optimizer = optim.SGD(local_model.parameters(), lr=0.5)

    for _ in range(200):
        optimizer.zero_grad()
        output = local_model(x_train)
        loss = criterion(output, x_train)
        loss.backward()
        optimizer.step()

    local_model.eval()
    return local_model


model = train_model()


@app.get("/health")
def health():
    return jsonify({"status": "ok"})


@app.post("/predict")
def predict():
    payload = request.get_json(silent=True) or {}
    values = payload.get("input")

    if not isinstance(values, list) or len(values) != 3:
        return jsonify({"error": "El campo 'input' debe ser una lista de 3 números."}), 400

    try:
        x = torch.tensor([[float(values[0]), float(values[1]), float(values[2])]])
    except (TypeError, ValueError):
        return jsonify({"error": "Los valores de 'input' deben ser numéricos."}), 400

    with torch.no_grad():
        encoded = model.encoder(x).squeeze(0).tolist()
        reconstructed = model(x).squeeze(0).tolist()

    return jsonify(
        {
            "input": values,
            "encoded": encoded,
            "reconstruction": reconstructed,
        }
    )


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)