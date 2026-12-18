from minitorch import Tensor
from minitorch.nn import Module, Sequential, Linear, ReLU, Sigmoid, BinaryCrossEntropyLoss
from minitorch.optim import SGD

# 1. Define a Multi-Layer Perceptron (MLP) for learning logical AND
class MLP(Module):
    def __init__(self):
        self.layers = Sequential(
            Linear(2, 3, seed=1241241),
            ReLU(),
            Linear(3, 1, seed=1241241),
            Sigmoid()
        )
    
    def forward(self, input: Tensor):
        return self.layers(input)

def main():
    print("=== Training Minitorch MLP to learn the AND Gate ===")
    
    model = MLP()
    loss_fn = BinaryCrossEntropyLoss()
    optimizer = SGD(model.parameters(), lr=0.5)

    # Truth table for AND:
    # 0 AND 0 = 0
    # 0 AND 1 = 0
    # 1 AND 0 = 0
    # 1 AND 1 = 1
    data = Tensor([[0, 0], [0, 1], [1, 0], [1, 1]])
    label = Tensor([0, 0, 0, 1])

    epochs = 1000
    n_samples = len(data)

    for epoch in range(epochs):
        for idx in range(n_samples):
            x = data[idx]
            y = label[idx]

            optimizer.zero_grad()
            pred = model.forward(x)
            loss_fn(pred, y)
            loss_fn.backward()
            optimizer.step()

        if (epoch + 1) % 200 == 0:
            total_loss = 0.0
            for idx in range(n_samples):
                p = model.forward(data[idx])
                loss_val = loss_fn(p, label[idx])
                total_loss += loss_val.data
            avg_loss = total_loss / n_samples
            print(f"Epoch {epoch + 1:4d}/{epochs} - Avg Loss: {avg_loss:.6f}")

    print("\n=== Predictions after training ===")
    for idx in range(n_samples):
        x = data[idx]
        x_vals = [v.data for v in x.to_list()]
        y_true = int(label[idx].item().data)
        pred_val = model.forward(x).item().data
        print(f"Input: {x_vals} | Target: {y_true} | Prediction: {pred_val:.4f} (approx {round(pred_val)})")

if __name__ == "__main__":
    main()
