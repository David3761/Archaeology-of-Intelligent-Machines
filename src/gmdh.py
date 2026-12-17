"""GMDH (Group Method of Data Handling), reteaua polinomiala pe straturi a lui Ivakhnenko (1971)."""
from itertools import combinations
import numpy as np


def build_terms(first, second):
    """Intoarce sase coloane, cate una pentru fiecare weight al unei unitati (w0-w5)."""
    ones = np.ones(len(first))
    return np.column_stack([
        ones,
        first,
        second,
        first**2,
        second**2,
        first * second,
    ])


class Unit:
    """O formula care se uita la doar doua coloane din date:
    iesire = w0 + w1·first + w2·second + w3·first² + w4·second² + w5·first·second
    """

    def __init__(self, first_column, second_column):
        self.first_column = first_column
        self.second_column = second_column

    def calculate_weights_and_error(self, X_train, y_train, X_check, y_check):
        """Calculeaza weights pe randurile de antrenare, apoi masoara eroarea pe cele de verificare."""
        terms = self.get_terms(X_train)
        self.weights, _, _, _ = np.linalg.lstsq(terms, y_train)
        differences = self.predict(X_check) - y_check
        self.check_error = np.mean(differences**2)
        if np.isnan(self.check_error):
            self.check_error = np.inf

    def predict(self, X):
        return self.get_terms(X) @ self.weights

    def get_terms(self, X):
        """Toate randurile din prima coloana si toate randurile din a doua"""
        first = X[:, self.first_column]
        second = X[:, self.second_column]
        return build_terms(first, second)


def fit_layer(X_train, y_train, X_check, y_check):
    """Intoarce cate o unitate antrenata pentru fiecare pereche de coloane."""
    column_count = X_train.shape[1]
    units = []

    for first_column, second_column in combinations(range(column_count), 2):
        unit = Unit(first_column, second_column)
        unit.calculate_weights_and_error(X_train, y_train, X_check, y_check)
        units.append(unit)

    return units


def get_outputs(units, X):
    """Intoarce iesirile unui strat, cate o coloana pentru fiecare unitate. Astea sunt intrarile stratului urmator."""
    columns = []
    for unit in units:
        columns.append(unit.predict(X))
    return np.column_stack(columns)


class GMDH:
    """O retea care adauga straturi cat timp cea mai mica eroare pe randurile de verificare continua sa scada."""

    def __init__(self, width=14, max_layers=8):
        self.width = width
        self.max_layers = max_layers

    def fit(self, X_train, y_train, X_check, y_check):
        X_train = np.asarray(X_train, dtype=float)
        y_train = np.asarray(y_train, dtype=float)
        X_check = np.asarray(X_check, dtype=float)
        y_check = np.asarray(y_check, dtype=float)

        if np.isnan(X_train).any() or np.isnan(X_check).any():
            raise ValueError("Some inputs are missing. Fill them in before fitting (the 1971 paper uses 0).")

        self.layers = []

        for _ in range(self.max_layers):
            units = fit_layer(X_train, y_train, X_check, y_check)
            units.sort(key=lambda unit: unit.check_error)
            best_units = units[:self.width]

            if len(self.layers) > 0:
                previous_layer = self.layers[-1]
                previous_error = previous_layer[0].check_error
                if best_units[0].check_error >= previous_error:
                    break

            self.layers.append(best_units)

            X_train = get_outputs(best_units, X_train)
            X_check = get_outputs(best_units, X_check)

        return self

    def predict(self, X):
        """Trece datele prin toate straturile si intoarce iesirea celei mai bune unitati din ultimul strat."""
        values = np.asarray(X, dtype=float)

        for units in self.layers:
            values = get_outputs(units, values)

        return values[:, 0]
