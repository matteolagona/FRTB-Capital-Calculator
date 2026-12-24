import pandas as pd
import pytest

from frtb_sbm.capital import CapitalCalculator
from frtb_sbm.config import load_config
from frtb_sbm.regulation import Regulation
from frtb_sbm.sensitivities import FACTOR_COLUMNS, Sensitivities
from frtb_sbm.workspace import load_workspace


@pytest.fixture(scope="session")
def parameters():
    return load_config("regulation.yaml")


@pytest.fixture(scope="session")
def regulation(parameters):
    return Regulation(parameters, "EUR")


@pytest.fixture(scope="session")
def workspace():
    return load_workspace()


@pytest.fixture
def calculator(regulation):
    # Each row is (position, risk class, bucket, name, tenor, underlying tenor, one or two values)
    def build(delta=(), vega=(), curvature=()):
        tables = []
        for rows, values in ((delta, ["sensitivity"]), (vega, ["sensitivity"]), (curvature, ["up", "down"])):
            tables.append(pd.DataFrame(list(rows), columns=["position", *FACTOR_COLUMNS, *values]))
        positions = list(dict.fromkeys(name for table in tables for name in table["position"]))
        return CapitalCalculator(Sensitivities(*tables), regulation, positions)

    return build
