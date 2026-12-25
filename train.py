import gzip
import urllib.request
from pathlib import Path

import numpy as np

from engine import Tensor
from nn import MLP, Adam, cross_entropy

URL = "https://raw.githubusercontent.com/fgnt/mnist/master/"
DATA_DIR = Path(__file__).parent / "data"
EPOCHS = 5
BATCH_SIZE = 64


def load_file(name, header_size):
    path = DATA_DIR / name
    if not path.exists():
        DATA_DIR.mkdir(exist_ok=True)
        with urllib.request.urlopen(URL + name) as response:
            path.write_bytes(response.read())
    raw = gzip.decompress(path.read_bytes())
    return np.frombuffer(raw, dtype=np.uint8, offset=header_size)


def load_images(name):
    return load_file(name, 16).reshape(-1, 784) / 255


def load_labels(name):
    return load_file(name, 8)


X_train = load_images("train-images-idx3-ubyte.gz")
y_train = load_labels("train-labels-idx1-ubyte.gz")
X_test = load_images("t10k-images-idx3-ubyte.gz")
y_test = load_labels("t10k-labels-idx1-ubyte.gz")

model = MLP([784, 128, 10])
optimizer = Adam(model.parameters())
rng = np.random.default_rng(0)

for epoch in range(EPOCHS):
    order = rng.permutation(len(X_train))
    total_loss = 0

    for i in range(0, len(X_train), BATCH_SIZE):
        batch = order[i:i + BATCH_SIZE]
        loss = cross_entropy(model(Tensor(X_train[batch])), y_train[batch])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total_loss += loss.data.item() * len(batch)

    predictions = model(Tensor(X_test)).data.argmax(axis=1)
    accuracy = (predictions == y_test).mean()
    print(f"epoch {epoch + 1}  loss {total_loss / len(X_train):.4f}  test accuracy {accuracy:.2%}")
