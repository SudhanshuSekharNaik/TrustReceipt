"""Phase 6: our own penalised logistic regression, and honest cross-validation over whole receipts."""
import numpy as np

from .signals import DESIGN, columns, matrix

STRENGTHS = (0.1, 1.0, 10.0, 100.0)          # penalties tried; larger = simpler model


def sigmoid(t):
    return 1 / (1 + np.exp(-np.clip(t, -500, 500)))


def loss(Z, y, w, b, strength):
    t = Z @ w + b
    return float(np.sum(np.logaddexp(0, t) - y * t) + 0.5 * strength * w @ w)


def newton(Z, y, strength, steps=100, tolerance=1e-8):
    """Minimise log loss + strength/2 * |w|^2. The intercept is not penalised."""
    X = np.column_stack([Z, np.ones(len(Z))])
    penalty = np.append(np.full(Z.shape[1], float(strength)), 0.0)
    theta = np.zeros(X.shape[1])
    for _ in range(steps):
        p = sigmoid(X @ theta)
        gradient = X.T @ (p - y) + penalty * theta
        if np.abs(gradient).max() < tolerance * len(y):
            break
        hessian = (X * (p * (1 - p))[:, None]).T @ X + np.diag(penalty + 1e-10)
        step = np.linalg.solve(hessian, gradient)
        now, size = loss(Z, y, theta[:-1], theta[-1], strength), 1.0
        while size > 1e-6:                     # halve the step until the loss really falls
            new = theta - size * step
            if loss(Z, y, new[:-1], new[-1], strength) <= now:
                break
            size /= 2
        theta = new
    return theta[:-1], float(theta[-1])


# ---------------------------------------------------------------- scaling, learned from training rows only

def fit_scaler(X):
    mean = np.nan_to_num(np.nanmean(np.where(np.isnan(X).all(0), 0.0, X), axis=0))
    spread = np.nanstd(np.where(np.isnan(X).all(0), 0.0, X), axis=0)
    return mean, np.where(spread < 1e-9, 1.0, spread)


def scale(X, mean, spread):
    """A missing input becomes 0, its training mean, so it moves the score neither up nor down."""
    return np.nan_to_num((X - mean) / spread, nan=0.0)


# ---------------------------------------------------------------- folds

def folds(groups, k=5, seed=0):
    """Fold number for each row. All rows of a group share a fold, and folds have about equal size."""
    names, count = np.unique(groups, return_counts=True)
    order = np.random.default_rng(seed).permutation(len(names))
    order = order[np.argsort(-count[order], kind="stable")]
    size, where = np.zeros(k), {}
    for i in order:
        f = int(size.argmin())
        where[names[i]] = f
        size[f] += count[i]
    return np.array([where[g] for g in groups])


def log_loss(p, y):
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def choose_strength(X, y, groups, seed=0):
    f = folds(groups, seed=seed)
    total = {}
    for s in STRENGTHS:
        out = np.empty(len(y))
        for k in np.unique(f):
            train, held = f != k, f == k
            scaler = fit_scaler(X[train])
            w, b = newton(scale(X[train], *scaler), y[train], s)
            out[held] = sigmoid(scale(X[held], *scaler) @ w + b)
        total[s] = log_loss(out, y)
    return min(total, key=total.get), total


# ---------------------------------------------------------------- the model

def fit(rows, groups=DESIGN):
    """Final model on all given rows. Plain numbers, so it can be saved as JSON and read by a person."""
    X, y = matrix(rows, groups), np.array([r["correct"] for r in rows], float)
    strength, tried = choose_strength(X, y, np.array([r["group"] for r in rows]))
    mean, spread = fit_scaler(X)
    w, b = newton(scale(X, mean, spread), y, strength)
    return {"groups": list(groups), "inputs": columns(groups), "mean": mean.tolist(), "spread": spread.tolist(),
            "weights": w.tolist(), "intercept": b, "strength": strength, "tried": {str(k): v for k, v in tried.items()}}


def review_first(conf, rows):
    """Confidence 0 for an unread field, or when neither Reading B nor OCR could check it."""
    return np.where([r["x"]["unread"] or r["x"]["no_check"] for r in rows], 0.0, conf)


def score(model, rows):
    Z = scale(matrix(rows, model["groups"]), np.array(model["mean"]), np.array(model["spread"]))
    return review_first(sigmoid(Z @ np.array(model["weights"]) + model["intercept"]), rows)


def held_out(rows, groups=DESIGN, trainer=None, seed=0):
    """A score for every row from a model that never saw its receipt. Penalty chosen inside each training part."""
    f = folds(np.array([r["group"] for r in rows]), seed=seed)
    conf = np.empty(len(rows))
    for k in np.unique(f):
        train = [r for r, g in zip(rows, f) if g != k]
        held = [r for r, g in zip(rows, f) if g == k]
        conf[f == k] = trainer(train, held) if trainer else score(fit(train, groups), held)
    return conf


def boosted_trees(groups=DESIGN):
    """The swap experiment: gradient boosting from scikit-learn instead of our logistic regression."""
    def trainer(train, held):
        from sklearn.ensemble import HistGradientBoostingClassifier
        m = HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=150, random_state=0)
        m.fit(matrix(train, groups), [r["correct"] for r in train])
        return review_first(m.predict_proba(matrix(held, groups))[:, 1], held)
    return trainer
