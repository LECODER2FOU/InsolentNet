# tensor-insolentnet

A tiny neural network library written from scratch with NumPy. It has its own automatic differentiation, and it trains a network to **97.7% test accuracy on MNIST** in 5 epochs.

It is inspired by Andrej Karpathy's [micrograd](https://github.com/karpathy/micrograd), but each node of the graph holds a whole array instead of a single number.

## Run it

```bash
pip install -r requirements.txt
python train.py
```

The first run downloads MNIST (about 12 MB) into `data/`.

## Files

| File | Contents |
|---|---|
| `engine.py` | `Tensor` and automatic differentiation |
| `nn.py` | `Linear`, `MLP`, cross-entropy loss, Adam optimizer |
| `train.py` | MNIST loading and training loop |

## Model

One hidden layer of 128 neurons with ReLU (101,770 parameters), trained with Adam (learning rate 0.001, batch size 64).

The loss is the cross-entropy, averaged over the batch:

$$L = \log\Big(\sum_j e^{z_j}\Big) - z_y$$
