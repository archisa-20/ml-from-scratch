import numpy as np
import urllib.request
import gzip
import os
from neural_net import NeuralNetwork

def download_mnist():
    base="https://storage.googleapis.com/cvdf-datasets/mnist/"

    files=[
        "train-images-idx3-ubyte.gz",
        "train-labels-idx1-ubyte.gz",
        "t10k-images-idx3-ubyte.gz",
        "t10k-labels-idx1-ubyte.gz"
    ]

    os.makedirs("data", exist_ok=True)

    for f in files:
        path = f"data/{f}"
        if not os.path.exists(path):
            print(f"Downloading {f}...")
            urllib.request.urlretrieve(base+f,path)
    print("All files ready\n")

def load_images(path):
    with gzip.open(path,'rb') as f:
        f.read(16)
        return np.frombuffer(f.read(),dtype=np.uint8).reshape(-1,784)
    
def load_labels(path):
    with gzip.open(path, 'rb') as f:
        f.read(8)
        return np.frombuffer(f.read(), dtype=np.uint8)
    
def one_hot(labels, num_classes=10):
    out=np.zeros((len(labels), num_classes))
    out[np.arange(len(labels)), labels]=1
    return out

download_mnist()

X_train=load_images("data/train-images-idx3-ubyte.gz")
X_test=load_images("data/t10k-images-idx3-ubyte.gz")

y_train=load_labels("data/train-labels-idx1-ubyte.gz")
y_test= load_labels("data/t10k-labels-idx1-ubyte.gz")

X_train=X_train/255.0
X_test=X_test/255.0

y_train_oh=one_hot(y_train)
y_test_oh=one_hot(y_test)

print(f"Training set: {X_train.shape}->{y_train_oh.shape}")
print(f"Test set: {X_test.shape}->{y_test_oh.shape}\n")

net=NeuralNetwork(layer_sizes=[784,128,64,10],lr=0.1)

print("Training on MNIST...\n")
net.train(
    X_train,
    y_train_oh,
    epochs=20,
    verbose=True
)

test_acc=net.accuracy(X_test,y_test_oh)
print(f"\n Final test accuracy: {test_acc:.2%}")

print("\nSample predictions (first 10 test images):")
preds=net.predict(X_test[:10])

print(f" Predicted: {preds}")
print(f" Actual : {y_test[:10]}")

