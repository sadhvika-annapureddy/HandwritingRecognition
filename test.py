import numpy as np
import matplotlib.pyplot as plt
class RNN:
    def __init__(self, in_d, hid_d, out_d, lr=0.001, T=5):
        self.T = T
        self.lr = lr
        self.Wxh = np.random.randn(hid_d, in_d) * 0.01
        self.Whh = np.random.randn(hid_d, hid_d) * 0.01
        self.Why = np.random.randn(out_d, hid_d) * 0.01
        self.bh = np.zeros((hid_d, 1))
        self.by = np.zeros((out_d, 1))
    def forward(self, inputs):
        self.hs = {-1: np.zeros((self.Wxh.shape[0], 1))}
        self.ys = {}
        for t in range(self.T):
            self.hs[t] = np.tanh(self.Wxh @ inputs[t] + self.Whh @ self.hs[t-1] + self.bh)
            self.ys[t] = self.Why @ self.hs[t] + self.by
        return self.ys
    def backward(self, inputs, targets):
        dWxh = np.zeros_like(self.Wxh)
        dWhh = np.zeros_like(self.Whh)
        dWhy = np.zeros_like(self.Why)
        dbh = np.zeros_like(self.bh)
        dby = np.zeros_like(self.by)
        dh_next = np.zeros_like(self.hs[0])
        for t in reversed(range(self.T)):
            dy = self.ys[t] - targets[t]
            dWhy += dy @ self.hs[t].T
            dby += dy
            dh = self.Why.T @ dy + dh_next
            dh_raw = (1 - self.hs[t]**2) * dh
            dbh += dh_raw
            dWxh += dh_raw @ inputs[t].T
            dWhh += dh_raw @ self.hs[t-1].T
            dh_next = self.Whh.T @ dh_raw
        for dp in [dWxh, dWhh, dWhy, dbh, dby]:
            np.clip(dp, -5, 5, out=dp)
        self.Wxh -= self.lr * dWxh
        self.Whh -= self.lr * dWhh
        self.Why -= self.lr * dWhy
        self.bh -= self.lr * dbh
        self.by -= self.lr * dby
    def train(self, data, labels, epochs=50):
        for ep in range(epochs):
            loss = 0
            for inputs, targets in zip(data, labels):
                outs = self.forward(inputs)
                self.backward(inputs, targets)
                loss += np.sum((outs[self.T-1] - targets[self.T-1])**2) / 2
            if ep % 10 == 0:
                print(f"Epoch {ep}, Loss: {loss:.4f}")
T, in_d, hid_d, out_d = 5, 3, 4, 2
rnn_data = [np.random.randn(T, in_d, 1) * 0.1 for _ in range(100)]
rnn_labels = [np.random.randn(T, out_d, 1) * 0.1 for _ in range(100)]
rnn = RNN(in_d, hid_d, out_d, T=T)
print("\n--- LAB 6b: RNN with BPTT ---")
rnn.train(rnn_data, rnn_labels, epochs=50)

