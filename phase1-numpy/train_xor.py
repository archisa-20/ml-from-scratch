import numpy as np
from neural_net import NeuralNetwork

# XOR truth table
X = np.array([[0, 0],
              [0, 1],
              [1, 0],
              [1, 1]], dtype=float)

# one-hot: [1,0] = false, [0,1] = true
y = np.array([[1, 0],
              [0, 1],
              [0, 1],
              [1, 0]], dtype=float)

# 2 inputs → 8 hidden → 2 outputs
net = NeuralNetwork(layer_sizes=[2, 8, 2], lr=0.5)

print("Training on XOR...\n")
net.train(X, y, epochs=5000)

print("\nFinal predictions:")
probs = net.forward(X)
preds = net.predict(X)

for inp, pred, prob in zip(X, preds, probs):
    correct = "✓" if pred == ([0,1,1,0][int(inp[0]*2 + inp[1])]) else "✗"
    print(f"  {inp.astype(int)} → class {pred}  (confidence: {prob[pred]:.2%})  {correct}")   