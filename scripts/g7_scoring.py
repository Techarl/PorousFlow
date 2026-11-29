"""Geometry-only baselines and consistent field, pressure drop and flux readouts."""

from collections import Counter
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.ndimage import binary_propagation, generate_binary_structure


@dataclass(frozen=True)
class Fixture:
    height: int
    core_bounds: tuple
    inlet_tap: tuple
    outlet_tap: tuple
    imposed_flux: float

    @property
    def core(self):
        return slice(*self.core_bounds)

    def drop(self, field):
        return float(
            field[slice(*self.inlet_tap)].mean(dtype="f8")
            - field[slice(*self.outlet_tap)].mean(dtype="f8")
        )

    def unit_profile(self, solid):
        xi = 0.5 * (sum(self.inlet_tap) - 1)
        xo = 0.5 * (sum(self.outlet_tap) - 1)
        return (~solid) * ((xo - np.arange(len(solid))) / (xo - xi))[:, None]


@dataclass
class Case:
    meta: dict
    solid: np.ndarray
    active: np.ndarray
    pressure: np.ndarray
    flux: float


def port_active(solid, diagonals):
    pore = ~solid
    seed = np.zeros_like(pore)
    seed[0] = pore[0]
    seed[-1] = pore[-1]
    return binary_propagation(
        seed, structure=generate_binary_structure(2, 2 if diagonals else 1), mask=pore
    )


def descriptors(case, fixture):
    pore = ~case.solid[fixture.core]
    open_fraction = pore.mean(axis=1)
    interfaces = np.count_nonzero(pore[:-1] != pore[1:]) + np.count_nonzero(
        pore[:, :-1] != pore[:, 1:]
    )
    return np.array(
        [
            pore.mean(),
            open_fraction.min(),
            1.0 / np.mean(1.0 / np.maximum(open_fraction, 1 / fixture.height)),
            interfaces / pore.size,
            case.meta["widest_path_clearance_px"] / fixture.height,
        ]
    )


class SimpleFits:
    """Train-only, static scalar and field predictions for one reference protocol."""

    names = (
        "zero",
        "train_mean_field",
        "mean_drop_profile",
        "geometry_log_ridge_profile",
    )

    def __init__(self, training, fixture, *, group_equal=False):
        self.fixture = fixture
        group_ids = [c.meta.get("group_id", i) for i, c in enumerate(training)]
        counts = Counter(group_ids)
        weights = np.array([1 / counts[g] if group_equal else 1.0 for g in group_ids])
        self.training_weights = weights
        support = np.stack([c.active for c in training])
        count = (weights[:, None, None] * support).sum(axis=0)
        total = (weights[:, None, None] * np.stack(
            [np.where(c.active, c.pressure, 0) for c in training]
        )).sum(axis=0)
        self.mean_field = total / np.where(count > 0, count, 1)
        self.mean_field -= self.mean_field[slice(*fixture.outlet_tap)].mean()
        x = np.stack([descriptors(c, fixture) for c in training])
        drops = np.array([fixture.drop(c.pressure) for c in training])
        if not (drops > 0).all():
            raise ValueError(
                "Positive reference drops required for the log scalar baseline"
            )
        self.mean_drop = float(np.average(drops, weights=weights))
        self.drop_floor = 0.01 * float(np.median(drops))
        rms = [
            np.sqrt(np.mean(c.pressure[fixture.core][c.active[fixture.core]] ** 2))
            for c in training
        ]
        self.rms_floor = 0.01 * float(np.median(rms))
        self.resistance_floor = 0.01 * float(
            np.median(drops / [c.flux for c in training])
        )
        self.xmean = np.average(x, weights=weights, axis=0)
        self.xstd = np.sqrt(np.average((x - self.xmean) ** 2, weights=weights, axis=0))
        self.xstd[self.xstd < 1e-12] = 1
        x = (x - self.xmean) / self.xstd
        y = np.log(drops)
        self.intercept = np.average(y, weights=weights)
        self.weights = np.linalg.solve(
            (x.T * weights) @ x + np.eye(x.shape[1]), (x.T * weights) @ (y - self.intercept)
        )
        # Stated cutoffs and explicit empty bins retain tied one-cell throat values.
        self.bin_edges = {
            "amplitude": np.quantile(drops, [1 / 3, 2 / 3]),
            "porosity": np.quantile(
                [c.meta["porosity"] for c in training], [1 / 3, 2 / 3]
            ),
            "throat": np.quantile(
                [c.meta["widest_path_clearance_px"] for c in training], [1 / 3, 2 / 3]
            ),
        }

    def predict(self, name, case):
        if name == "zero":
            return np.zeros_like(case.pressure)
        if name == "train_mean_field":
            return np.where(case.active, self.mean_field, 0)
        drop = self.mean_drop
        if name == "geometry_log_ridge_profile":
            x = (descriptors(case, self.fixture) - self.xmean) / self.xstd
            drop = np.exp(self.intercept + x @ self.weights)
        elif name != "mean_drop_profile":
            raise ValueError(name)
        return np.where(case.active, drop * self.fixture.unit_profile(case.solid), 0)

    def record(self):
        return dict(
            mean_drop=self.mean_drop,
            drop_floor=self.drop_floor,
            rms_floor=self.rms_floor,
            resistance_floor=self.resistance_floor,
            feature_order=[
                "porosity",
                "min_section",
                "harmonic_section",
                "interface_density",
                "throat_over_height",
            ],
            ridge_alpha=1.0,
            log_intercept=self.intercept,
            xmean=self.xmean.tolist(),
            xstd=self.xstd.tolist(),
            weights=self.weights.tolist(),
            bin_edges={k: v.tolist() for k, v in self.bin_edges.items()},
        )


def score(case, prediction, model, seed, fit):
    fixture = fit.fixture
    scalar = np.ndim(prediction) == 0
    drop = fixture.drop(case.pressure)
    pred_drop = float(prediction) if scalar else fixture.drop(prediction)
    error = pred_drop - drop
    truth_R, pred_R = drop / case.flux, pred_drop / fixture.imposed_flux
    row = {
        k: case.meta[k]
        for k in (
            "sample_id",
            "group_id",
            "family",
            "split",
            "porosity",
            "widest_path_clearance_px",
        )
    }
    row.update(
        model=model,
        seed=seed,
        drop_true=drop,
        drop_pred=pred_drop,
        drop_error=error,
        drop_abs=abs(error),
        drop_rel=abs(error) / max(abs(drop), fit.drop_floor),
        drop_clamped=abs(drop) < fit.drop_floor,
        negative_drop=pred_drop < 0,
        q_actual=case.flux,
        q_imposed=fixture.imposed_flux,
        R_true=truth_R,
        R_pred=pred_R,
        R_abs=abs(pred_R - truth_R),
        R_rel=abs(pred_R - truth_R) / max(abs(truth_R), fit.resistance_floor),
    )
    for name, value in (
        ("amplitude", drop),
        ("porosity", row["porosity"]),
        ("throat", row["widest_path_clearance_px"]),
    ):
        row[name + "_bin"] = ("low", "middle", "high")[
            np.searchsorted(fit.bin_edges[name], value, side="left")
        ]
    if scalar:
        return row
    delta = np.asarray(prediction, dtype="f8") - case.pressure
    a = case.active[fixture.core]
    core_rmse = np.sqrt(np.mean(delta[fixture.core][a] ** 2))
    core_true = np.sqrt(np.mean(case.pressure[fixture.core][a] ** 2))
    # Diagnostic identity for already-computed predictions only. It avoids dividing by predicted drop.
    amplitude_error = (error / drop) * case.pressure[fixture.core][a]
    shape_error = delta[fixture.core][a] - amplitude_error
    row.update(
        amplitude_component_mse=np.mean(amplitude_error**2),
        shape_component_mse=np.mean(shape_error**2),
        amplitude_shape_cross_mse=2.0 * np.mean(amplitude_error * shape_error),
        core_rmse=core_rmse,
        core_rel=core_rmse / core_true if core_true else np.nan,
        core_rel_floored=core_rmse / max(core_true, fit.rms_floor),
        core_rms_true=core_true,
        core_clamped=core_true < fit.rms_floor,
        full_rmse=np.sqrt(np.mean(delta**2)),
        full_rel=np.linalg.norm(delta.ravel())
        / max(np.linalg.norm(case.pressure.ravel()), 1e-30),
    )
    return row


def summarized(rows):
    # Count geometries only once within each member and subgroup.
    frames = []
    for field in ("all", "amplitude_bin", "porosity_bin", "throat_bin"):
        data = rows.assign(bin_value="all" if field == "all" else rows[field])
        grouped = data.groupby(["split", "model", "seed", "bin_value"], sort=True)
        agg = grouped.agg(
            n=("sample_id", "size"),
            groups=("group_id", "nunique"),
            core_rmse=("core_rmse", "mean"),
            core_rel=("core_rel", "mean"),
            full_rmse=("full_rmse", "mean"),
            drop_mae=("drop_abs", "mean"),
            drop_rel=("drop_rel", "mean"),
            drop_bias=("drop_error", "mean"),
            drop_p90=("drop_abs", lambda x: x.quantile(0.9)),
            drop_relative_p90=("drop_rel", lambda x: x.quantile(0.9)),
            core_relative_p90=("core_rel", lambda x: x.quantile(0.9)),
            negative_drop_rate=("negative_drop", "mean"),
            resistance_mae=("R_abs", "mean"),
            resistance_rel=("R_rel", "mean"),
        )
        frames.append(agg.reset_index().assign(binning=field))
    out = pd.concat(frames, ignore_index=True)
    by = ["split", "binning", "bin_value"]
    for name in SimpleFits.names:
        baseline = out[out.model == name].set_index(by)
        idx = pd.MultiIndex.from_frame(out[by])
        for m in ("core_rmse", "core_rel", "drop_mae", "drop_rel", "resistance_mae"):
            denom = baseline[m].reindex(idx).to_numpy()
            out[m + "_skill_vs_" + name] = 1 - out[m] / np.where(
                denom > 0, denom, np.nan
            )
    return out
