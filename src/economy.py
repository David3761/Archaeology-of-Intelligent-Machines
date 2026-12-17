"""Datele despre economia britanica din Ivakhnenko (1971): Table I, cele 14 intrari si impartirea anilor."""
from pathlib import Path
import pandas as pd

PROJECT_FOLDER = Path(__file__).parent.parent
TABLE_FILE = PROJECT_FOLDER / "data" / "economy_1971.csv"

# Cele 7 variabile din Table I, cate o valoare pe an:
#
# V = ce poate controla guvernul
#   V1   = taxele platite de gospodarii
#   V2   = taxele platite de companii
#   V3   = banii dati de guvern oamenilor
#   V4   = capitalul total al tarii
#   V5   = cheltuielile guvernului
#
# Phi = cat de bine merge economia
#   Phi1 = indicele pe care il prezice reteaua; cu cat e mai aproape de 1, cu atat mai bine
#   Phi2 = investitiile in strainatate, ale guvernului si ale companiilor

# Variabila din spatele fiecarei intrari si cu cati ani inainte de anul prezis este luata.
# De exemplu, ("V1", 3) inseamna taxele platite de gospodarii cu 3 ani inainte.
INPUT_LAGS = [
    ("V1", 0),    # x1
    ("V2", 0),    # x2
    ("V3", 0),    # x3
    ("V4", 0),    # x4
    ("V5", 0),    # x5
    ("V1", 1),    # x6
    ("V3", 1),    # x7
    ("Phi1", 2),  # x8
    ("V2", 2),    # x9
    ("V4", 2),    # x10
    ("V1", 3),    # x11
    ("Phi2", 4),  # x12
    ("V2", 4),    # x13
    ("V5", 4),    # x14
]

# In ordinea din Table III si Table IV din articol.
TRAIN_YEARS = [1966, 1964, 1967, 1968, 1959, 1962, 1958, 1965, 1961, 1960]
CHECK_YEARS = [1963, 1956, 1957]


def load_table():
    """Intoarce Table I, cate un rand pentru fiecare variabila si an."""
    return pd.read_csv(TABLE_FILE)


def get_deviations(table):
    """Intoarce deviatiile de la trend tiparite in articol, cu anii pe randuri si variabilele pe coloane."""
    return table.pivot(index="year", columns="variable", values="deviation")


def build_inputs(deviations):
    """Intoarce x1-x14 pentru 1956-1969. Intrarile pentru care Table I nu are date sunt NaN."""
    inputs = pd.DataFrame(index=deviations.index)

    for position, (variable, lag) in enumerate(INPUT_LAGS):
        name = f"x{position + 1}"
        inputs[name] = deviations[variable].shift(lag)

    return inputs.loc[1956:]
