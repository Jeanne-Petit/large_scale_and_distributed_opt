import matplotlib.pyplot as plt
import numpy as np
from scipy.special import wrightomega

T_min = 1
T_max = 1000
N = 200
t_min = 0
t_max = 1.5
M = 50


def exponential_T(T_min, T_max, N):
    range_n = np.linspace(0, N - 1, N, endpoint=True)
    range_n = range_n * np.log(T_min / T_max) / (N - 1)
    return T_min * np.exp(-range_n)


def load_x(filename: str):
    return np.loadtxt(filename)


def plot_exponential(x, T):
    plt.plot(T, x)
    plt.xscale("log")
    plt.show()


def regular_sampling(t_min, t_max, M):
    range_m = np.linspace(0, M - 1, M)
    range_m = range_m * (t_max - t_min) / (M - 1)
    return t_min + range_m


def construct_K(T, t):
    return np.exp(-np.outer(t, T))


def noisy_data(sigma, K, x, seed=None):
    z = K @ x
    sigma_1 = sigma * z[0]
    omega = np.random.default_rng(seed).normal(0, sigma_1, size=z.shape)

    return z + omega


def plot_noisy_data(y, t):
    plt.plot(t, y)
    plt.show()


def normalized_quadratic_error(x_hat, x):
    return (np.linalg.norm(x_hat - x, ord=2) / np.linalg.norm(x, ord=2)) ** 2


## 0: Trainer


class Trainer:
    def __init__(self, models, K, y, log=True):
        self.K = K
        self.y = y
        self.log = log
        self.models = models

    def train(self):
        for model in self.models:
            if self.log:
                print(f"Starting training of model {model.__class__.__name__}")
            model.fit(self.K, self.y)

    def weights(self):
        return {model.__class__.__name__: model.weights for model in self.models}

    def losses(self):
        return {
            model.__class__.__name__: np.linalg.norm(model.predict(self.K) - self.y)
            for model in self.models
        }


## 1: smoothness prior: compares gradient descent vs prox methods
class RidgeEstimator:
    def __init__(self, lr, beta, max_iter=10000, log=True, eps=1e-8):
        self.lr = lr
        self.beta = beta
        self.weights = None
        self.max_iter = max_iter
        self.log = log
        self.eps = eps

    def shrink(self, x):
        return 1 / (1 + self.lr * self.beta) * x

    def fit(self, K, y):
        w = np.zeros(K.shape[1])

        i = 0
        converged = False
        while i < self.max_iter:
            i += 1
            w_prev = w
            grad = K.T @ (K @ w - y)
            w = w - self.lr * grad
            w = self.shrink(w)
            if np.linalg.norm(w - w_prev) < self.eps:
                converged = True
                break
        if self.log:
            if converged:
                print(f"Converged after {i} iterations.")
            else:
                print(f"Did not converge after {i} iterations.")
        self.weights = w

    def predict(self, K):
        return K @ self.weights


## 2: smoothness + constraints: projected gradient ?
class ProjectedEstimator:
    pass


## 3: sparsity prior
class LassoEstimator:
    def __init__(self, lr, beta, max_iter=10000, log=True, eps=1e-8):
        self.lr = lr
        self.beta = beta
        self.weights = None
        self.max_iter = max_iter
        self.log = log
        self.eps = eps

    def soft_threshold(self, x: np.ndarray):
        return np.sign(x) * np.maximum(np.abs(x) - self.lr * self.beta, 0)

    def fit(self, K: np.ndarray, y: np.ndarray):
        w = np.zeros(K.shape[1])

        i = 0
        converged = False
        while i < self.max_iter:
            i += 1
            w_prev = w
            grad = K.T @ (K @ w - y)
            w = w - self.lr * grad
            w = self.soft_threshold(w)
            if np.linalg.norm(w - w_prev) < self.eps:
                converged = True
                break
        if self.log:
            if converged:
                print(f"Converged after {i} iterations.")
            else:
                print(f"Did not converge after {i} iterations.")
        self.weights = w

    def predict(self, K):
        return K @ self.weights


def prox_entropy(x: np.ndarray, c: float):
    """Prox operator of c * ent, coordinate-wise.

    c * W(exp(x/c - 1) / c) with W = Lambert W, computed through the Wright
    omega function (w + log w = a) to avoid overflow of exp for small c.
    """
    return c * wrightomega(x / c - 1 - np.log(c)).real


## 4: maximum entropy: Douglas-Rachford on f(x) + beta * ent(x), f = 1/2 ||Kx - y||^2
class Douglas_Rachford:
    def __init__(
        self,
        beta: float,
        lambd: float = 1.0,
        gamma: float = 1.0,
        log=False,
        max_iter=10000,
        eps=1e-8,
    ) -> None:
        self.beta = beta
        self.gamma = gamma
        self.lambd = lambd  # relaxation, in (0, 2)
        self.log = log
        self.max_iter = max_iter
        self.eps = eps
        self.weights = None

    def fit(self, K: np.ndarray, y: np.ndarray):
        N = K.shape[1]
        # prox_{gamma f}(z) = (I + gamma K^T K)^{-1} (z + gamma K^T y): factor once
        self.A = np.linalg.inv(np.eye(N) + self.gamma * K.T @ K)
        self.b = self.gamma * K.T @ y

        z = np.full(N, 1.0 / N)  # auxiliary DR variable (not the solution)
        converged = False
        for i in range(1, self.max_iter + 1):
            x = self.prox_data(z)
            u = self.prox_ent(2 * x - z)
            step = self.lambd * (u - x)
            z = z + step
            if np.linalg.norm(step) < self.eps:
                converged = True
                break

        if self.log:
            if converged:
                print(f"Converged after {i} iterations.")
            else:
                print(f"Did not converge after {i} iterations.")
        self.weights = u
        return self

    def prox_data(self, z: np.ndarray):
        """Prox operator of gamma * (x => 1/2 ||Kx - y||^2)"""
        return self.A @ (z + self.b)

    def prox_ent(self, x: np.ndarray):
        """Prox operator of gamma * beta * ent"""
        return prox_entropy(x, self.gamma * self.beta)

    def predict(self, K):
        return K @ self.weights


## 5: constrained maximum entropy (Q8): ADMM
class ADMM:
    """ADMM for  min_x ent(x)  s.t.  ||Kx - y||^2 <= eta * M * sigma^2.

    Equivalent to  min_x ent(x) + iota_B(Kx)  with B = {u : ||u - y|| <= sqrt(eta M) sigma}.
    Since K^T K is singular (M < N), we split with  L x = (x, Kx),  f = 0  and
    g(a, b) = ent(a) + iota_B(b).  Then L*L = I + K^T K is invertible and the
    x-step is an explicit linear solve. With p = (p_a, p_b) the split variable
    (y_n in the slides) and q = (q_a, q_b) the scaled dual variable (z_n):

        x_n = (I + K^T K)^{-1} [ (p_a - q_a) + K^T (p_b - q_b) ]       (f = 0)
        s_n = L x_n = (x_n, K x_n)
        p_a = prox_{ent/gamma}(q_a + x_n),   p_b = P_B(q_b + K x_n)
        q   = q + s_n - p

    gamma plays the role of the penalty parameter (prox_{g/gamma} in the slides).
    """

    def __init__(
        self,
        eta: float,
        sigma: float,
        gamma: float = 1.0,
        log=False,
        max_iter=20000,
        eps=1e-8,
    ) -> None:
        self.eta = eta
        self.sigma = sigma  # std of the noise on the data y
        self.gamma = gamma
        self.log = log
        self.max_iter = max_iter
        self.eps = eps
        self.weights = None

    def fit(self, K: np.ndarray, y: np.ndarray):
        M, N = K.shape
        radius = np.sqrt(self.eta * M) * self.sigma
        A = np.linalg.inv(np.eye(N) + K.T @ K)  # (L*L)^{-1}: factor once

        def proj_ball(u):  # P_B
            d = u - y
            return y + min(1.0, radius / max(np.linalg.norm(d), 1e-300)) * d

        p_a = np.full(N, 1.0 / N)
        p_b = K @ p_a
        q_a = np.zeros(N)
        q_b = np.zeros(M)
        converged = False
        for i in range(1, self.max_iter + 1):
            x = self.minimize_step(A, K, p_a - q_a, p_b - q_b)
            s_a, s_b = x, K @ x
            p_a_new = prox_entropy(q_a + s_a, 1.0 / self.gamma)  # in dom(ent)
            p_b_new = proj_ball(q_b + s_b)
            q_a = q_a + s_a - p_a_new
            q_b = q_b + s_b - p_b_new

            # primal residual ||L x - p||, dual residual gamma * ||L^T (p_new - p_old)||
            r_pri = np.hypot(np.linalg.norm(s_a - p_a_new), np.linalg.norm(s_b - p_b_new))
            d_a, d_b = p_a_new - p_a, p_b_new - p_b
            r_dual = self.gamma * np.linalg.norm(d_a + K.T @ d_b)
            p_a, p_b = p_a_new, p_b_new
            if r_pri < self.eps and r_dual < self.eps:
                converged = True
                break

        if self.log:
            if converged:
                print(f"Converged after {i} iterations.")
            else:
                print(f"Did not converge after {i} iterations.")
        self.weights = p_a
        return self

    @staticmethod
    def minimize_step(A, K, r_a, r_b):
        """argmin_x 1/2 ||x - r_a||^2 + 1/2 ||Kx - r_b||^2"""
        return A @ (r_a + K.T @ r_b)

    def predict(self, K):
        return K @ self.weights


def tp1():
    T = exponential_T(T_min, T_max, N)
    print(T.shape)
    assert len(T) == N, "Error on length T"

    filename = "x.txt"
    x = load_x(filename)

    plot_exponential(x, T)

    t = regular_sampling(t_min, t_max, M)

    K = construct_K(T, t)
    print(K.shape)

    sigma = 0.01
    y = noisy_data(sigma, K, x, seed=0)
    # plot_noisy_data(y, t)

    lasso = LassoEstimator(lr=1e-3, beta=0.1)
    ridge = RidgeEstimator(lr=1e-3, beta=0.1)
    trainer = Trainer([lasso, ridge], K, y, log=True)
    trainer.train()
    print(trainer.losses())

    pred = lasso.predict(K)
    print(f"Difference between pred and y: {np.linalg.norm(pred - y, 2)}")

    xs = trainer.weights()
    print(f"{xs=}")
    for model in xs:
        plot_exponential(xs[model], T)


def tp2():
    """Part 2: maximum entropy regularization, solved with Douglas-Rachford."""
    T = exponential_T(T_min, T_max, N)
    x = load_x("x.txt")
    t = regular_sampling(t_min, t_max, M)
    K = construct_K(T, t)
    y = noisy_data(0.01, K, x, seed=0)

    dr = Douglas_Rachford(beta=1e-4, lambd=1.0, gamma=1.0, log=True, max_iter=20000)
    trainer = Trainer([dr], K, y, log=True)
    trainer.train()

    x_hat = dr.weights
    print(f"min(x_hat) = {x_hat.min():.2e} (must be >= 0)")
    print(f"Data misfit ||K x_hat - y||: {trainer.losses()['Douglas_Rachford']:.4e}")
    print(f"Normalized quadratic error: {normalized_quadratic_error(x_hat, x):.4f}")

    plt.plot(T, x, label="x")
    plt.plot(T, x_hat, "--", label="Douglas-Rachford")
    plt.xscale("log")
    plt.legend()
    plt.show()

    # Q8: constrained formulation, min ent(x) s.t. ||Kx - y||^2 <= eta * M * sigma^2
    sigma_noise = 0.01 * (K @ x)[0]  # std of the noise, as in noisy_data
    plt.plot(T, x, "k", label="x")
    for eta in [0.8, 1.0, 1.2]:
        admm = ADMM(eta, sigma_noise, gamma=10.0, log=True, max_iter=100000, eps=1e-10)
        admm.fit(K, y)
        x_c = admm.weights
        bound = eta * M * sigma_noise**2
        print(
            f"eta={eta}: ||Kx-y||^2 = {np.linalg.norm(K @ x_c - y) ** 2:.3e} (bound {bound:.3e}), "
            f"E={normalized_quadratic_error(x_c, x):.4f}"
        )
        plt.plot(T, x_c, "--", label=f"ADMM eta={eta}")
    plt.xscale("log")
    plt.legend()
    plt.show()


if __name__ == "__main__":
    # tp1()
    tp2()
