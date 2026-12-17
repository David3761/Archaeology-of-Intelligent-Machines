"""Multilayer GMDH as described by Ivakhnenko (1971): quadratic units on pairs, selected on a separate checking set."""
from itertools import combinations

import numpy as np


def build_terms(first, second):
    return np.column_stack([np.ones_like(first), first, second, first**2, second**2, first * second])


class GMDH:
    def __init__(self, width=14, max_layers=8):
        self.width = width
        self.max_layers = max_layers

    def fit(self, X_train, y_train, X_check, y_check):
        self.layers, self.check_errors = [], []
        train, check = X_train, X_check
        for _ in range(self.max_layers):
            units = []
            for left, right in combinations(range(train.shape[1]), 2):
                weights = np.linalg.lstsq(build_terms(train[:, left], train[:, right]), y_train, rcond=None)[0]
                error = np.mean((build_terms(check[:, left], check[:, right]) @ weights - y_check) ** 2)
                units.append((error, left, right, weights))
            units.sort(key=lambda unit: unit[0])
            units = units[: self.width]
            if self.check_errors and units[0][0] >= self.check_errors[-1]:
                break
            self.layers.append(units)
            self.check_errors.append(units[0][0])
            train, check = self._apply(train, units), self._apply(check, units)
        return self

    @staticmethod
    def _apply(values, units):
        return np.column_stack([build_terms(values[:, left], values[:, right]) @ weights
                                for _, left, right, weights in units])

    def predict(self, X):
        for units in self.layers:
            X = self._apply(X, units)
        return X[:, 0]
