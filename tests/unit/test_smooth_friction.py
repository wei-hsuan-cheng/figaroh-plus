"""Smooth friction bases (tanh Coulomb, smooth Stribeck) end to end."""

import numpy as np
import pinocchio as pin
import pytest

from figaroh.identification.config import (
    PHYSICAL_FIT_DEFAULTS,
    check_physical_fit_config,
    unified_to_legacy_identif_config,
)
from figaroh.identification.parameter import (
    add_standard_additional_parameters,
    get_standard_parameters,
)
from figaroh.identification import physical_fit as pf
from figaroh.tools.friction import (
    drivetrain_sidecar,
    friction_basis,
    friction_model_from_config,
    friction_settings,
    friction_torque,
)
from figaroh.tools.regressor import build_regressor_basic

SMOOTH = {"type": "smooth_coulomb_viscous", "epsilon": 0.02}
STRIBECK = {"type": "smooth_stribeck", "epsilon": 0.02, "v_s": 0.1}


class _Robot:
    def __init__(self, model):
        self.model = model
        self.data = model.createData()


@pytest.fixture(scope="module")
def robot():
    return _Robot(pin.buildSampleModelManipulator())


def _config(model, friction_model=None, **extra):
    cfg = {
        "has_friction": True,
        "has_actuator_inertia": False,
        "has_joint_offset": False,
        "is_joint_torques": True,
        "is_external_wrench": False,
        "force_torque": None,
        "act_idxv": list(range(model.nv)),
    }
    if friction_model is not None:
        cfg["friction_model"] = friction_model_from_config(friction_model, model.nv)
    cfg.update(extra)
    return cfg


def _samples(model, n=40, seed=0):
    rng = np.random.default_rng(seed)
    q = np.array([pin.randomConfiguration(model) for _ in range(n)])
    return q, rng.uniform(-1.5, 1.5, (n, model.nv)), rng.uniform(-3, 3, (n, model.nv))


# --- basis ----------------------------------------------------------------


@pytest.mark.parametrize("spec", [SMOOTH, STRIBECK])
def test_smooth_basis_is_odd_zero_at_rest_and_dissipative(spec):
    s = friction_model_from_config(spec, 1)
    v = np.linspace(-2, 2, 401)
    tau = friction_torque(v, 0.3, 1.2, 0.4, s["type"], s["epsilon"], s["v_s"])
    assert friction_torque(0.0, 0.3, 1.2, 0.4, s["type"], s["epsilon"], s["v_s"]) == 0
    np.testing.assert_allclose(tau, -tau[::-1], atol=1e-14)
    assert np.all(v * tau >= 0)
    # Coulomb limit at large speed
    far = friction_torque(50.0, 0.0, 1.2, 0.4, s["type"], s["epsilon"], s["v_s"])
    assert far == pytest.approx(1.2, abs=1e-9)


@pytest.mark.parametrize("spec", [SMOOTH, STRIBECK])
def test_smooth_basis_derivative_is_finite_and_matches_formula(spec):
    s = friction_model_from_config(spec, 1)
    args = (0.3, 1.2, 0.4, s["type"], s["epsilon"], s["v_s"])
    h = 1e-7
    slope0 = (friction_torque(h, *args) - friction_torque(-h, *args)) / (2 * h)
    expected = 0.3 + (1.2 + (0.4 if s["type"] == "smooth_stribeck" else 0.0)) / 0.02
    assert slope0 == pytest.approx(expected, rel=1e-5)
    v = np.linspace(-1, 1, 1001)
    dv = np.gradient(friction_torque(v, *args), v)
    assert np.all(np.isfinite(dv))


def test_default_basis_is_the_historical_sign_model():
    v = np.array([-1.0, 0.0, 2.0])
    b = friction_basis(v)
    np.testing.assert_array_equal(b["fs"], np.sign(v))
    np.testing.assert_array_equal(b["fv"], v)
    assert set(b) == {"fv", "fs"}


@pytest.mark.parametrize(
    "spec, match",
    [
        ({"type": "lugre"}, "unknown friction_model.type"),
        ({"type": "smooth_coulomb_viscous"}, "epsilon is required"),
        ({"type": "smooth_coulomb_viscous", "epsilon": 0.0}, "finite and positive"),
        ({"type": "smooth_coulomb_viscous", "epsilon": -1}, "finite and positive"),
        ({"type": "smooth_coulomb_viscous", "epsilon": float("nan")}, "finite"),
        ({"type": "smooth_coulomb_viscous", "epsilon": [0.1, 0.1]}, "6 values"),
        ({"type": "smooth_stribeck", "epsilon": 0.1}, "v_s is required"),
        ({"type": "smooth_coulomb_viscous", "epsilon": 0.1, "v_s": 0.1}, "only used"),
        ({"type": "coulomb_viscous", "epsilon": 0.1}, "not used"),
        ({"type": "smooth_coulomb_viscous", "eps": 0.1}, "unknown keys"),
    ],
)
def test_invalid_friction_config_is_rejected(spec, match):
    with pytest.raises(ValueError, match=match):
        friction_model_from_config(spec, 6)


def test_nonfinite_velocity_is_rejected():
    with pytest.raises(ValueError, match="nonfinite"):
        friction_basis([np.inf], "smooth_coulomb_viscous", 0.1)


def test_per_joint_widths_broadcast_and_parse_from_unified_config(robot):
    model = robot.model
    unified = {
        "joints": {"active_joints": list(model.names[1:])},
        "problem": {
            "model_components": {"friction": True},
            "friction_model": {"type": "smooth_coulomb_viscous", "epsilon": 0.05},
        },
    }
    cfg = unified_to_legacy_identif_config(robot, unified)
    np.testing.assert_array_equal(cfg["friction_model"]["epsilon"], np.full(6, 0.05))
    del unified["problem"]["friction_model"]
    cfg = unified_to_legacy_identif_config(robot, unified)
    assert cfg["friction_model"]["type"] == "coulomb_viscous"
    # hand-built dicts without the key keep the default model
    assert friction_settings({})["type"] == "coulomb_viscous"


# --- regressor and parameter layout ----------------------------------------


def test_default_mode_regressor_is_unchanged(robot):
    q, v, a = _samples(robot.model)
    W_old = build_regressor_basic(robot, q, v, a, _config(robot.model))
    W_new = build_regressor_basic(
        robot, q, v, a, _config(robot.model, {"type": "coulomb_viscous"})
    )
    np.testing.assert_array_equal(W_old, W_new)
    n, nv = len(q), robot.model.nv
    fs_cols = W_old[:, 11 * nv : 12 * nv]
    for j in range(nv):
        np.testing.assert_array_equal(fs_cols[j * n : (j + 1) * n, j], np.sign(v[:, j]))


@pytest.mark.parametrize("spec", [SMOOTH, STRIBECK])
def test_columns_align_with_parameter_keys(robot, spec):
    model = robot.model
    cfg = _config(model, spec, has_actuator_inertia=True, has_joint_offset=True)
    q, v, a = _samples(model)
    W = build_regressor_basic(robot, q, v, a, cfg)
    params = get_standard_parameters(model, cfg)
    params.update(add_standard_additional_parameters(model, cfg))
    assert W.shape[1] == len(params)
    keys = list(params)
    n = len(q)
    s = cfg["friction_model"]
    for j, joint in enumerate(model.names[1:]):
        rows = slice(j * n, (j + 1) * n)
        v_s = None if s["v_s"] is None else s["v_s"][j]
        basis = friction_basis(v[:, j], s["type"], s["epsilon"][j], v_s)
        for block, column in basis.items():
            np.testing.assert_allclose(W[rows, keys.index(f"{block}_{joint}")], column)
        np.testing.assert_allclose(W[rows, keys.index(f"Ia_{joint}")], a[:, j])
        np.testing.assert_allclose(W[rows, keys.index(f"off_{joint}")], 1.0)
    assert any(k.startswith("fst_") for k in keys) == (
        spec["type"] == "smooth_stribeck"
    )


def test_shuffled_active_joints_use_their_own_widths(robot):
    model = robot.model
    eps = np.array([0.01, 0.02, 0.03, 0.04, 0.05, 0.06])
    order = [3, 0, 5, 1, 4, 2]
    cfg = _config(model, {"type": "smooth_coulomb_viscous", "epsilon": eps[order]})
    cfg["act_idxv"] = order
    q, v, a = _samples(model, n=10)
    W = build_regressor_basic(robot, q, v, a, cfg)
    n, nv = len(q), model.nv
    for pos, j in enumerate(order):
        col = W[j * n : (j + 1) * n, 11 * nv + j]
        np.testing.assert_allclose(col, np.tanh(v[:, j] / eps[order][pos]))


@pytest.mark.parametrize("spec", [SMOOTH, STRIBECK])
def test_regressor_reproduces_rnea_plus_friction(robot, spec):
    """Full-regressor prediction equals a direct torque computation."""
    model = robot.model
    cfg = _config(model, spec, has_actuator_inertia=True)
    rng = np.random.default_rng(3)
    s = cfg["friction_model"]
    fv, fs, fst = rng.uniform(0.1, 1, 6), rng.uniform(0.5, 3, 6), rng.uniform(0.1, 1, 6)
    ia = rng.uniform(0.01, 0.2, 6)
    cfg.update(fv=fv.tolist(), fs=fs.tolist(), fst=fst.tolist(), Ia=ia.tolist())
    params = get_standard_parameters(model, cfg)
    params.update(add_standard_additional_parameters(model, cfg))
    q, v, a = _samples(model, n=25)
    v[0] = 0.0  # at rest
    v[1] = 1e-4  # near zero
    W = build_regressor_basic(robot, q, v, a, cfg)
    pred = (W @ np.array(list(params.values()))).reshape(6, -1).T
    data = model.createData()
    direct = np.array([pin.rnea(model, data, *x) for x in zip(q, v, a)])
    direct += ia * a + friction_torque(
        v, fv, fs, fst, s["type"], s["epsilon"], s["v_s"]
    )
    np.testing.assert_allclose(pred, direct, atol=1e-9)


# --- identification ---------------------------------------------------------


@pytest.mark.parametrize("spec", [SMOOTH, STRIBECK])
def test_single_joint_friction_is_recovered(spec):
    s = friction_model_from_config(spec, 1)
    v = np.concatenate([np.linspace(-1.5, 1.5, 601), np.linspace(-0.3, 0.3, 301)])
    truth = np.array([0.8, 2.5, 0.9])  # fv, fs, fst
    b = friction_basis(v, s["type"], s["epsilon"], s["v_s"])
    Y = np.column_stack([b[k] for k in b])
    tau = Y @ truth[: Y.shape[1]] + np.random.default_rng(0).normal(0, 0.01, len(v))
    est, *_ = np.linalg.lstsq(Y, tau, rcond=None)
    np.testing.assert_allclose(est, truth[: Y.shape[1]], atol=0.03)
    assert np.linalg.cond(Y) < 50


def test_nonnegative_extras_bound_holds_in_the_direct_fit():
    """A friction column whose unconstrained LS value is negative is clipped."""
    rng = np.random.default_rng(1)
    names = [
        "m_j",
        "mx_j",
        "my_j",
        "mz_j",
        "Ixx_j",
        "Ixy_j",
        "Iyy_j",
        "Ixz_j",
        "Iyz_j",
        "Izz_j",
        "fs_j",
    ]
    Y = rng.normal(size=(200, 11))
    theta = np.array([2.0, 0.1, 0, 0, 0.1, 0, 0.1, 0, 0, 0.1, -0.5])
    tau = Y @ theta
    prior = np.array([2.0, 0, 0, 0, 0.1, 0, 0.1, 0, 0, 0.1, 0.0])
    out = {}
    for bounded in (False, True):
        policy = pf.PhysicalPolicy(nonnegative_prefixes=("fs_",) if bounded else ())
        problem = pf.build_problem(Y, tau, names, ["j"], prior=prior, policy=policy)
        rec = pf.solve_direct_effort_fit(problem, solver="cvxopt")
        assert rec.solver_status == "optimal"
        out[bounded] = rec.theta[-1]
    assert out[False] < -0.4
    assert out[True] >= -1e-7


def test_nonnegative_extras_config_is_validated():
    cfg = dict(PHYSICAL_FIT_DEFAULTS, nonnegative_extras=True)
    assert check_physical_fit_config(cfg)["nonnegative_extras"] is True
    with pytest.raises(ValueError, match="true or false"):
        check_physical_fit_config(dict(PHYSICAL_FIT_DEFAULTS, nonnegative_extras="yes"))
    with pytest.raises(ValueError, match="only supported with method 'direct'"):
        check_physical_fit_config(
            dict(PHYSICAL_FIT_DEFAULTS, nonnegative_extras=True, method="log_cholesky")
        )


def test_drivetrain_sidecar_lists_every_joint():
    s = friction_model_from_config(STRIBECK, 2)
    params = {"fs_a": 1.0, "fv_a": 0.5, "fst_a": 0.2, "Ia_a": 0.1, "fs_b": 2.0}
    side = drivetrain_sidecar(params, ["a", "b"], s, gear_ratios=[100, 50])
    assert side["joint_names"] == ["a", "b"]
    a, b = side["joint_parameters"]["a"], side["joint_parameters"]["b"]
    assert a["friction"] == {
        "model": "smooth_stribeck",
        "coulomb_nm": 1.0,
        "viscous_nm_s_per_rad": 0.5,
        "epsilon_rad_s": 0.02,
        "stribeck_delta_nm": 0.2,
        "v_s_rad_s": 0.1,
    }
    assert a["reflected_inertia_kg_m2"] == 0.1 and a["gear_ratio"] == 100.0
    assert b["friction"]["viscous_nm_s_per_rad"] is None


def test_mass_ratio_bounds_config_is_validated():
    cfg = check_physical_fit_config(
        dict(PHYSICAL_FIT_DEFAULTS, mass_ratio_bounds=[0.7, 1.3])
    )
    assert cfg["mass_ratio_bounds"] == [0.7, 1.3]
    for bad in ([1.2, 1.3], [0.0, 2.0], [0.5], "x", [0.5, float("inf")]):
        with pytest.raises(ValueError, match="mass_ratio_bounds"):
            check_physical_fit_config(
                dict(PHYSICAL_FIT_DEFAULTS, mass_ratio_bounds=bad)
            )


def test_mass_ratio_bounds_hold_in_the_direct_fit():
    """A mass the data pushes to 3x nominal stays at the 1.3x bound.

    cvxopt breaks down numerically on this active-bound toy problem (math
    domain error in its scaling update), so QICS solves it.
    """
    pytest.importorskip("qics")
    rng = np.random.default_rng(2)
    names = [
        "m_j",
        "mx_j",
        "my_j",
        "mz_j",
        "Ixx_j",
        "Ixy_j",
        "Iyy_j",
        "Ixz_j",
        "Iyz_j",
        "Izz_j",
    ]
    Y = rng.normal(size=(300, 10))
    theta = np.array([6.0, 0.0, 0, 0, 0.2, 0, 0.2, 0, 0, 0.2])
    prior = np.array([2.0, 0.0, 0, 0, 0.1, 0, 0.1, 0, 0, 0.1])
    policy = pf.PhysicalPolicy(mass_ratio_bounds=(0.7, 1.3))
    problem = pf.build_problem(Y, Y @ theta, names, ["j"], prior=prior, policy=policy)
    rec = pf.solve_direct_effort_fit(problem, solver="qics")
    assert rec.solver_status == "optimal"
    assert rec.theta[0] == pytest.approx(2.6, abs=1e-6)
