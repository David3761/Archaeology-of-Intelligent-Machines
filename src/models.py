"""Models for the concrete strength comparison.

Every model has the same interface:

    model.fit(X, y, groups=None)   # groups = mix_id of the training rows (optional)
    model.predict(X)

Rules followed here (they are in the project checklist):
- Inputs are scaled INSIDE each model, using the training rows only.
- Settings are chosen using the training rows only. The grid search below
  runs on the training rows that fit() receives, never on test rows.
- Settings are chosen with GroupKFold, so all rows of one mix stay on the
  same side inside the inner split too.

Settings tried (write this in the report):
- CubicRidge: alpha in ALPHAS below, chosen by 5-fold grouped cross-validation.
- NeuralNet: fixed settings, see NN_SETTINGS. Change them only by comparing
  results on training rows (for example with grouped cross-validation).
"""
import numpy as np
from sklearn.compose import TransformedTargetRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.model_selection import GridSearchCV, GroupKFold, KFold
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

FEATURES = ["cement", "slag", "fly_ash", "water", "superplasticizer",
            "coarse_agg", "fine_agg", "age"]
TARGET = "strength"

ALPHAS = [0.01, 0.1, 1.0, 10.0, 100.0, 1000.0]
NN_SETTINGS = dict(hidden_layer_sizes=(64, 64), alpha=1e-3, max_iter=3000,
                   learning_rate_init=1e-3)


class LinearModel:
    """Simplest baseline: scaling + ordinary linear regression."""

    name = "Linear regression"

    def __init__(self):
        self.pipe = Pipeline([("scale", StandardScaler()),
                              ("lr", LinearRegression())])

    def fit(self, X, y, groups=None):
        self.pipe.fit(X, y)
        return self

    def predict(self, X):
        return self.pipe.predict(X)


class CubicRidge:
    """The 'complete polynomial': all terms up to degree 3, with ridge penalty.

    With 8 inputs this has 164 terms (without the constant), which is the kind
    of big complete polynomial that Ivakhnenko wanted to avoid fitting directly.
    The ridge strength alpha is chosen on the training rows only.
    """

    name = "Cubic + ridge"

    def __init__(self, alphas=ALPHAS, n_splits=5):
        self.alphas = alphas
        self.n_splits = n_splits
        self.best_alpha_ = None

    def _pipe(self):
        return Pipeline([("scale", StandardScaler()),
                         ("poly", PolynomialFeatures(degree=3, include_bias=False)),
                         ("ridge", Ridge())])

    def fit(self, X, y, groups=None):
        if groups is not None and len(np.unique(groups)) >= self.n_splits:
            cv = GroupKFold(n_splits=self.n_splits)
        else:
            cv = KFold(n_splits=self.n_splits, shuffle=True, random_state=0)
            groups = None
        search = GridSearchCV(self._pipe(),
                              {"ridge__alpha": self.alphas},
                              cv=cv, scoring="neg_root_mean_squared_error")
        search.fit(X, y, groups=groups)
        self.best_alpha_ = search.best_params_["ridge__alpha"]
        self.pipe = search.best_estimator_   # refitted on all training rows
        return self

    def predict(self, X):
        return self.pipe.predict(X)


class NeuralNet:
    """Neural network trained with backpropagation (scikit-learn MLPRegressor).

    Inputs and the target are both scaled, using the training rows only.
    """

    name = "Neural network"

    def __init__(self, random_state=0, **settings):
        params = dict(NN_SETTINGS)
        params.update(settings)
        mlp = MLPRegressor(random_state=random_state, **params)
        self.pipe = Pipeline([
            ("scale", StandardScaler()),
            ("mlp", TransformedTargetRegressor(regressor=mlp,
                                               transformer=StandardScaler())),
        ])

    def fit(self, X, y, groups=None):
        self.pipe.fit(X, y)
        return self

    def predict(self, X):
        return self.pipe.predict(X)


class GMDHModel:
    """Adapter that gives Person A's GMDH (src/gmdh.py) the common interface.

    Person A's class needs checking rows passed in: fit(X_train, y_train, X_check, y_check).
    This adapter does what the project checklist asks:
    - scales the inputs using the training rows only;
    - splits the checking rows (default 40%) off the training rows only,
      grouped by mix, and never touches the test rows;
    - limits predictions to the range of strengths seen in training.
    """

    name = "GMDH"

    def __init__(self, width=14, max_layers=8, check_size=0.4, random_state=0):
        self.width = width
        self.max_layers = max_layers
        self.check_size = check_size
        self.random_state = random_state

    def fit(self, X, y, groups=None):
        try:
            from src.gmdh import GMDH
        except ImportError:
            from gmdh import GMDH
        from sklearn.model_selection import GroupShuffleSplit, ShuffleSplit

        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        self.scaler_ = StandardScaler().fit(X)
        Xs = self.scaler_.transform(X)

        splitter = None
        if groups is not None and len(np.unique(groups)) >= 5:
            splitter = GroupShuffleSplit(n_splits=1, test_size=self.check_size,
                                         random_state=self.random_state)
            parts = next(splitter.split(Xs, y, groups))
        else:
            splitter = ShuffleSplit(n_splits=1, test_size=self.check_size,
                                    random_state=self.random_state)
            parts = next(splitter.split(Xs, y))
        train_idx, check_idx = parts

        with np.errstate(all="ignore"):
            self.net_ = GMDH(self.width, self.max_layers).fit(
                Xs[train_idx], y[train_idx], Xs[check_idx], y[check_idx])
        self.y_min_, self.y_max_ = y.min(), y.max()   # strength range seen in training
        self.n_layers_ = len(self.net_.layers)
        return self

    def predict(self, X):
        Xs = self.scaler_.transform(np.asarray(X, dtype=float))
        with np.errstate(all="ignore"):
            pred = self.net_.predict(Xs)
        pred = np.nan_to_num(pred, nan=(self.y_min_ + self.y_max_) / 2,
                             posinf=self.y_max_, neginf=self.y_min_)
        return np.clip(pred, self.y_min_, self.y_max_)


def make_models():
    """Return the four models to compare, as a dict name -> fresh model object."""
    return {
        LinearModel.name: LinearModel(),
        CubicRidge.name: CubicRidge(),
        GMDHModel.name: GMDHModel(),
        NeuralNet.name: NeuralNet(),
    }


if __name__ == "__main__":
    # Quick self-test on one grouped split. Run from the project root:
    #     python src/models.py
    import pandas as pd
    from sklearn.metrics import mean_squared_error
    from sklearn.model_selection import GroupShuffleSplit

    df = pd.read_csv("data/concrete_clean.csv")
    X = df[FEATURES].to_numpy()
    y = df[TARGET].to_numpy()
    groups = df["mix_id"].to_numpy()

    split = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=0)
    train_idx, test_idx = next(split.split(X, y, groups))

    for name, model in make_models().items():
        model.fit(X[train_idx], y[train_idx], groups=groups[train_idx])
        pred = model.predict(X[test_idx])
        rmse = np.sqrt(mean_squared_error(y[test_idx], pred))
        extra = f" (alpha={model.best_alpha_})" if hasattr(model, "best_alpha_") else ""
        print(f"{name:20s} RMSE = {rmse:.2f}{extra}")
