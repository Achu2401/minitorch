from minitorch import Tensor
from minitorch.nn import AsymmetricLinear, Sequential, ReLU, Sigmoid, BinaryCrossEntropyLoss
from minitorch.optim import SGD

print("=== Testing Real Minitorch AsymmetricLinear Layer ===")

# Build MLP with AsymmetricLinear (4-bit weights, 8-bit inputs/gradients)
layer1 = AsymmetricLinear(2, 4, w_bits=4, g_bits=8, seed=42)
layer2 = AsymmetricLinear(4, 1, w_bits=4, g_bits=8, seed=42)

model = Sequential(
    layer1,
    ReLU(),
    layer2,
    Sigmoid()
)

# Inspect Memory Footprint
mem1 = layer1.memory_footprint()
mem2 = layer2.memory_footprint()
total_fp32 = mem1['fp32_total_bytes'] + mem2['fp32_total_bytes']
total_asym = mem1['asym_total_bytes'] + mem2['asym_total_bytes']
savings = (1.0 - (total_asym / total_fp32)) * 100

print(f"Layer 1 (2x4): FP32 = {mem1['fp32_total_bytes']}B | Asym = {mem1['asym_total_bytes']}B")
print(f"Layer 2 (4x1): FP32 = {mem2['fp32_total_bytes']}B | Asym = {mem2['asym_total_bytes']}B")
print(f"Total Model Memory Savings: {savings:.1f}%")

# Packed weights
packed1 = layer1.get_packed_weights()
print(f"Layer 1 Packed Weights Hex (uint8 bytearray): {packed1.hex()}")

# Train on AND gate
optimizer = SGD(model.parameters(), lr=0.5)
loss_fn = BinaryCrossEntropyLoss()

data = Tensor([[0, 0], [0, 1], [1, 0], [1, 1]])
labels = Tensor([0, 0, 0, 1])

print("\n--- Training for 300 epochs using pure Minitorch engine ---")
for epoch in range(300):
    for idx in range(len(data)):
        x = data[idx]
        y = labels[idx]

        optimizer.zero_grad()
        pred = model(x)
        loss = loss_fn(pred, y)
        loss_fn.backward()
        optimizer.step()

print("\n=== Predictions from Minitorch Asymmetric Model ===")
for idx in range(len(data)):
    x = data[idx]
    x_raw = [v.data for v in x.to_list()]
    y_true = int(labels[idx].item().data)
    pred_val = model(x).item().data
    print(f"Input: {x_raw} | Target: {y_true} | Prediction: {pred_val:.4f} (rounded: {round(pred_val)})")
