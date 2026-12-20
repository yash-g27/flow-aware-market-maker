import numpy as np

from flowmm.dealers.baseline import BaselineDealer
from flowmm.exchange.simulator import SessionRunner
from flowmm.generator.session import generate_session
from flowmm.strategy.calibration import calibrate
from flowmm.strategy.dealer import FlowDealer
from flowmm.strategy.flow_signal import vote_classes
from flowmm.strategy.quoting import round_to_tick
from flowmm.universe import generate_universe


def test_round_to_tick_never_worse_for_dealer():
    assert round_to_tick(100.001, 0.01, buy=True) == 100.01
    assert round_to_tick(100.009, 0.01, buy=False) == 100.0
    assert round_to_tick(100.02, 0.01, buy=True) == 100.02


def test_proportional_products_share_a_vote_class():
    E = np.array([[1.0, 0.0], [2.0, 0.0], [1.0, 1.0], [0.5, 0.5]])
    classes, reps = vote_classes(E)
    assert classes[0] == classes[1] and classes[2] == classes[3] and classes[0] != classes[2]
    assert len(reps) == 2


def test_calibration_finds_the_informed_customers():
    universe = generate_universe(4, n_bases=10, n_formulas=30, n_groups=3)
    sessions = [generate_session(universe, 120, seed=s) for s in range(3)]
    cal = calibrate(universe, sessions, horizons=range(4, 9))
    assert cal.horizon == 6
    assert cal.accuracy["C01"] > 0.53 and cal.accuracy["C07"] < 0.47


def test_flow_dealer_stays_within_risk_limits():
    universe = generate_universe(5, n_bases=10, n_formulas=30, n_groups=3)
    cal = calibrate(universe, [generate_session(universe, 60, seed=s) for s in range(2)], horizons=[6])
    session = generate_session(universe, 30, seed=99)
    out = SessionRunner(universe, session, {"flow": FlowDealer(cal), "base": BaselineDealer(3)}).run()
    assert out["flow"]["breaches"] == 0 and not out["flow"]["halted"]
    assert out["flow"]["customer_trades"] > 0
