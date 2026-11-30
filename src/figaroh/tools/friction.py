# Copyright [2026] FIGAROH contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Joint friction bases shared by the regressor, prediction and export.

Every model is linear in its amplitudes, so the identification stays a
(convex) least-squares or SDP problem; the shape widths are fixed inputs.

``coulomb_viscous`` (default, the historical model)::

    tau_f = fs * sign(v) + fv * v

``smooth_coulomb_viscous``::

    tau_f = fs * tanh(v / epsilon) + fv * v

``smooth_stribeck``::

    tau_f = (fs + fst * exp(-(v / v_s)**2)) * tanh(v / epsilon) + fv * v

``fs`` is the Coulomb amplitude in every mode, ``fst`` the low-speed excess
(Stribeck) amplitude. The smooth models are zero at rest: they do not model
sticking (set-valued static friction) or hysteresis. Small ``epsilon`` gives a
steep slope ``fs / epsilon + fv`` at zero velocity, which a gradient-based
controller has to integrate; choose it from the velocity noise and the
solver, not as small as possible.
"""

from __future__ import annotations

from typing import Any, Dict, Mapping, Optional, Sequence

import numpy as np

__all__ = [
    "FRICTION_MODES",
    "DEFAULT_FRICTION_MODE",
    "friction_model_from_config",
    "friction_basis",
    "friction_torque",
    "friction_blocks",
    "friction_mode",
    "friction_settings",
    "drivetrain_sidecar",
]

DEFAULT_FRICTION_MODE = "coulomb_viscous"
FRICTION_MODES = ("coulomb_viscous", "smooth_coulomb_viscous", "smooth_stribeck")


def _widths(value, n: Optional[int], name: str) -> np.ndarray:
    """A finite, positive width per joint (a scalar is broadcast to ``n``)."""
    if value is None:
        raise ValueError(f"friction_model.{name} is required for this mode")
    arr = np.asarray(value, dtype=float)
    if arr.ndim == 0 and n is not None:
        arr = np.full(n, float(arr))
    if arr.ndim > 1 or (n is not None and arr.shape != (n,)):
        raise ValueError(
            f"friction_model.{name} must be a scalar or have {n} values, got {np.shape(value)}"
        )
    if not np.all(np.isfinite(arr) & (arr > 0)):
        raise ValueError(f"friction_model.{name} must be finite and positive: {value}")
    return arr


def friction_model_from_config(
    spec: Optional[Mapping[str, Any]], n_joints: Optional[int] = None
) -> Dict[str, Any]:
    """Validate a ``friction_model`` config block.

    ``spec`` is ``None`` (default model) or a mapping with ``type`` and, for
    the smooth modes, ``epsilon`` (rad/s; scalar or one per active joint) and,
    for ``smooth_stribeck``, ``v_s`` (rad/s). Returns ``{"type", "epsilon",
    "v_s"}`` with widths as arrays (``None`` when unused).
    """
    if spec is None:
        return {
            "type": DEFAULT_FRICTION_MODE,
            "epsilon": None,
            "v_s": None,
            "_validated": True,
        }
    if not isinstance(spec, Mapping):
        raise ValueError(f"friction_model must be a mapping, got {type(spec).__name__}")
    unknown = set(spec) - {"type", "epsilon", "v_s", "_validated"}
    if unknown:
        raise ValueError(f"friction_model: unknown keys {sorted(unknown)}")
    mode = spec.get("type", DEFAULT_FRICTION_MODE)
    if mode not in FRICTION_MODES:
        raise ValueError(
            f"unknown friction_model.type {mode!r}; use one of {FRICTION_MODES}"
        )
    out = {"type": mode, "epsilon": None, "v_s": None, "_validated": True}
    if mode != DEFAULT_FRICTION_MODE:
        out["epsilon"] = _widths(spec.get("epsilon"), n_joints, "epsilon")
    elif spec.get("epsilon") is not None or spec.get("v_s") is not None:
        raise ValueError("friction_model: epsilon/v_s are not used by coulomb_viscous")
    if mode == "smooth_stribeck":
        out["v_s"] = _widths(spec.get("v_s"), n_joints, "v_s")
    elif spec.get("v_s") is not None:
        raise ValueError(
            f"friction_model.v_s is only used by smooth_stribeck, not {mode}"
        )
    return out


def friction_blocks(mode: str) -> Sequence[str]:
    """Per-joint friction column blocks of ``mode``, in column order."""
    if mode not in FRICTION_MODES:
        raise ValueError(f"unknown friction mode {mode!r}")
    return ("fv", "fs", "fst") if mode == "smooth_stribeck" else ("fv", "fs")


def friction_basis(v, mode: str = DEFAULT_FRICTION_MODE, epsilon=None, v_s=None):
    """Friction regressor columns at velocity ``v``.

    ``v`` is an array of any shape; ``epsilon``/``v_s`` broadcast against it
    (one per joint along the last axis). Returns ``{"fv", "fs"[, "fst"]}``.
    """
    v = np.asarray(v, dtype=float)
    if not np.all(np.isfinite(v)):
        raise ValueError("friction_basis: nonfinite velocity")
    if mode == DEFAULT_FRICTION_MODE:
        return {"fv": v, "fs": np.sign(v)}
    if mode not in FRICTION_MODES:
        raise ValueError(f"unknown friction mode {mode!r}")
    eps = np.asarray(epsilon, dtype=float)
    if eps.size == 0 or not np.all(np.isfinite(eps) & (eps > 0)):
        raise ValueError("friction_basis: epsilon must be finite and positive")
    s = np.tanh(v / eps)
    basis = {"fv": v, "fs": s}
    if mode == "smooth_stribeck":
        vs = np.asarray(v_s, dtype=float)
        if vs.size == 0 or not np.all(np.isfinite(vs) & (vs > 0)):
            raise ValueError("friction_basis: v_s must be finite and positive")
        basis["fst"] = np.exp(-((v / vs) ** 2)) * s
    return basis


def friction_torque(
    v, fv, fs, fst=None, mode: str = DEFAULT_FRICTION_MODE, epsilon=None, v_s=None
):
    """Friction effort ``sum_k amplitude_k * basis_k`` at velocity ``v``."""
    basis = friction_basis(v, mode, epsilon, v_s)
    tau = (
        np.asarray(fv, dtype=float) * basis["fv"]
        + np.asarray(fs, dtype=float) * basis["fs"]
    )
    if "fst" in basis:
        if fst is None:
            raise ValueError("friction_torque: smooth_stribeck needs fst")
        tau = tau + np.asarray(fst, dtype=float) * basis["fst"]
    return tau


def friction_settings(identif_config: Optional[Mapping[str, Any]]) -> Dict[str, Any]:
    """The validated ``friction_model`` of an identification config dict.

    Configs without the key (older configs, hand-built dicts) get the default
    ``coulomb_viscous`` model.
    """
    spec = (identif_config or {}).get("friction_model")
    if isinstance(spec, Mapping) and spec.get("_validated"):
        return dict(spec)
    out = friction_model_from_config(spec)
    return out


def friction_mode(identif_config: Optional[Mapping[str, Any]]) -> str:
    """Friction mode of an identification config dict (default when absent)."""
    return friction_settings(identif_config)["type"]


def drivetrain_sidecar(
    params: Mapping[str, float],
    joint_names: Sequence[str],
    settings: Mapping[str, Any],
    *,
    robot_urdf: str = "identified.urdf",
    gear_ratios: Optional[Sequence[float]] = None,
) -> Dict[str, Any]:
    """Runtime drivetrain specification (friction, reflected inertia, bias).

    URDF ``<dynamics friction damping>`` cannot express a tanh or Stribeck
    curve, so the identified friction goes to this mapping (write it as
    YAML) and the URDF keeps inertials only. ``params`` holds identified
    values keyed ``fv_<joint>``, ``fs_<joint>``, ``fst_<joint>``,
    ``Ia_<joint>``, ``off_<joint>``; missing ones are written as ``None``.
    The convention is the joint-side equivalent effort the fit used.
    """
    mode = settings["type"]
    n = len(joint_names)

    def per_joint(w):
        if w is None:
            return [None] * n
        w = np.asarray(w, dtype=float)
        return [float(w)] * n if w.ndim == 0 else [float(x) for x in w]

    eps, vs = per_joint(settings.get("epsilon")), per_joint(settings.get("v_s"))
    ratios = list(gear_ratios) if gear_ratios is not None else [None] * n

    def get(prefix, joint):
        value = params.get(f"{prefix}_{joint}")
        return None if value is None else float(value)

    joints = {}
    for k, joint in enumerate(joint_names):
        friction = {
            "model": mode,
            "coulomb_nm": get("fs", joint),
            "viscous_nm_s_per_rad": get("fv", joint),
        }
        if mode != DEFAULT_FRICTION_MODE:
            friction["epsilon_rad_s"] = eps[k]
        if mode == "smooth_stribeck":
            friction["stribeck_delta_nm"] = get("fst", joint)
            friction["v_s_rad_s"] = vs[k]
        joints[joint] = {
            "gear_ratio": None if ratios[k] is None else float(ratios[k]),
            "reflected_inertia_kg_m2": get("Ia", joint),
            "torque_feedback_scale": 1.0,
            "measurement_bias_nm": get("off", joint),
            "friction": friction,
        }
    return {
        "schema_version": 1,
        "robot_urdf": robot_urdf,
        "joint_names": list(joint_names),
        "convention": "joint_side_motor_equivalent",
        "units": "SI",
        "friction_formula": {
            "coulomb_viscous": "fs*sign(v) + fv*v",
            "smooth_coulomb_viscous": "fs*tanh(v/epsilon) + fv*v",
            "smooth_stribeck": "(fs + fst*exp(-(v/v_s)^2))*tanh(v/epsilon) + fv*v",
        }[mode],
        "joint_parameters": joints,
    }
