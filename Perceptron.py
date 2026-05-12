import numpy as np
import matplotlib.pyplot as plt


class Perceptron:
    def __init__(self, alpha=0.1, epoch=10):
        self.alpha = alpha
        self.epoch = epoch
        self.w_ = None

    def weighted_sum(self, X):
        return np.dot(X, self.w_[1:]) + self.w_[0]

    def predict(self, X):
        return np.where(self.weighted_sum(X) >= 0.0, 1, -1)

    def plot_decision_boundary(self, X, t, epoch):
        plt.figure()
        plt.scatter(
            X[:, 0],
            X[:, 1],
            c=t.ravel(),
            marker="o",
            edgecolors="k",
            cmap=plt.cm.RdYlBu,
        )

        x_min, x_max = X[:, 0].min() - 1, X[:, 0].max() + 1
        y_min, y_max = X[:, 1].min() - 1, X[:, 1].max() + 1

        x_vals = np.linspace(x_min, x_max, 100)
        if self.w_[2] == 0:
            y_vals = np.zeros_like(x_vals)
        else:
            y_vals = -(self.w_[0] + self.w_[1] * x_vals) / self.w_[2]

        plt.plot(x_vals, y_vals, "b-", label=f"Decision boundary (Epoch {epoch + 1})")
        plt.xlim(x_min, x_max)
        plt.ylim(y_min, y_max)
        plt.title(f"Decision Boundary Pada Epoch {epoch + 1}")
        plt.xlabel("X1")
        plt.ylabel("X2")
        plt.legend()
        plt.grid(True)
        plt.show()

    def fit(self, X, t):
        self.w_ = np.zeros(1 + X.shape[1], dtype=float)

        with open("HasilPerceptron.txt", "w", encoding="utf-8") as f:
            f.write("Masalah OR dengan Perceptron\n")
            f.write("----------------------------\n")
            f.write(f"Input :\n{X}\n")
            f.write(f"Target:\n{t}\n")
            f.write(f"Bobot awal   : {self.w_[1:]}\n")
            f.write(f"Bias awal    : {self.w_[0]}\n")
            f.write(f"Learning rate: {self.alpha}\n")
            f.write(f"Max Epoch    : {self.epoch}\n")

            for epoch in range(self.epoch):
                f.write(f"\nEpoch {epoch + 1}/{self.epoch}\n")
                f.write("----------\n")
                errors = np.array([], dtype=float)

                for xi, target in zip(X, t.ravel()):
                    y_pred = self.predict(xi)
                    err = target - y_pred
                    errors = np.append(errors, err)

                    update = self.alpha * err
                    self.w_[1:] += update * xi
                    self.w_[0] += update

                    f.write(
                        "Input: {}, Target: {}, Predict: {}, Error: {}, Bobot: {}, Bias: {}\n".format(
                            xi, target, y_pred, err, self.w_[1:], self.w_[0]
                        )
                    )

                self.plot_decision_boundary(X, t, epoch)

                sse = np.sum(errors**2)
                f.write(f"Sum Square Error(SSE): {sse}\n")

                if sse == 0 or epoch + 1 == self.epoch:
                    f.write("---------------------------------------------------------------\n")
                    f.write(f"Pelatihan berhenti pada epoch ke-{epoch + 1} karena ")
                    if sse == 0:
                        f.write("Sum Square Error(SSE) mencapai target.\n")
                    else:
                        f.write("max epoch tercapai.\n")
                    f.write(f"\nBobot akhir : {self.w_[1:]}\n")
                    f.write(f"Bias akhir  : {self.w_[0]}")
                    break
