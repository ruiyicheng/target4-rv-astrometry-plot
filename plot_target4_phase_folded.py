#!/usr/bin/env python3
"""Plot the target 4 candidate after removing its fitted quadratic RV trend."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import minimize


T_REF = 2457936.875
TWOPI = 2.0 * np.pi

HERE = Path(__file__).resolve().parent
DATA_DIR = HERE / "data"
POSTERIOR = DATA_DIR / "result_target4_companion1.csv"


def solve_kepler(mean_anomaly: np.ndarray, eccentricity: np.ndarray) -> np.ndarray:
    """Solve Kepler's equation for broadcast-compatible arrays."""
    eccentric_anomaly = mean_anomaly + np.sign(np.sin(mean_anomaly)) * 0.85 * eccentricity
    for _ in range(12):
        correction = (
            eccentric_anomaly
            - eccentricity * np.sin(eccentric_anomaly)
            - mean_anomaly
        ) / (1.0 - eccentricity * np.cos(eccentric_anomaly))
        eccentric_anomaly -= correction
        if np.max(np.abs(correction)) < 1e-12:
            break
    return eccentric_anomaly


def rv_trajectories(times: np.ndarray, samples: np.ndarray) -> np.ndarray:
    """Return one Keplerian RV trajectory per posterior sample."""
    log_period, log_k, esino, ecoso, mean_at_ref = samples[:, :5].T
    period = np.exp(log_period)[:, None]
    semi_amplitude = np.exp(log_k)[:, None]
    eccentricity = (esino**2 + ecoso**2)[:, None]
    omega = np.arctan2(esino, ecoso)[:, None]
    mean_anomaly = np.mod(
        mean_at_ref[:, None] + TWOPI * (times[None, :] - T_REF) / period,
        TWOPI,
    )
    eccentric_anomaly = solve_kepler(mean_anomaly, eccentricity)
    true_anomaly = 2.0 * np.arctan2(
        np.sqrt(1.0 + eccentricity) * np.sin(eccentric_anomaly / 2.0),
        np.sqrt(1.0 - eccentricity) * np.cos(eccentric_anomaly / 2.0),
    )
    return semi_amplitude * (
        np.cos(true_anomaly + omega) + eccentricity * np.cos(omega)
    )


def load_rv_data() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    tables = [
        pd.read_csv(DATA_DIR / "target4_MIKE.dat", sep=r"\s+"),
        pd.read_csv(DATA_DIR / "target4_PFS.dat", sep=r"\s+"),
    ]
    times = np.concatenate([table["BJD"].to_numpy() for table in tables])
    velocities = np.concatenate([table["RV"].to_numpy() for table in tables])
    errors = np.concatenate([table["eRV"].to_numpy() for table in tables])
    instruments = np.concatenate(
        [np.full(len(table), index, dtype=int) for index, table in enumerate(tables)]
    )
    return times, velocities, errors, instruments


def profile_nuisance_model(
    times: np.ndarray,
    velocities: np.ndarray,
    errors: np.ndarray,
    instruments: np.ndarray,
    orbit: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit two offsets, a shared quadratic trend, and two RV jitters."""
    centered_time = (times - np.mean(times)) / np.ptp(times)
    design = np.column_stack(
        [instruments == 0, instruments == 1, centered_time, centered_time**2]
    ).astype(float)

    def fit_at_jitter(log_jitter: np.ndarray) -> tuple[float, np.ndarray]:
        variance = errors**2 + np.exp(2.0 * log_jitter[instruments])
        inverse_sigma = 1.0 / np.sqrt(variance)
        coefficients = np.linalg.lstsq(
            design * inverse_sigma[:, None],
            (velocities - orbit) * inverse_sigma,
            rcond=None,
        )[0]
        residual = velocities - orbit - design @ coefficients
        nll = 0.5 * np.sum(residual**2 / variance + np.log(2.0 * np.pi * variance))
        return float(nll), coefficients

    result = minimize(
        lambda log_jitter: fit_at_jitter(log_jitter)[0],
        np.log([3.0, 3.0]),
        method="L-BFGS-B",
        bounds=[(np.log(1e-6), np.log(1e6))] * 2,
    )
    _, coefficients = fit_at_jitter(result.x)
    return design @ coefficients, np.exp(result.x)


def main() -> None:
    posterior = pd.read_csv(POSTERIOR)
    samples = posterior[["logP", "logK", "esino", "ecoso", "Mo"]].to_numpy()
    times, velocities, errors, instruments = load_rv_data()

    period_samples = np.exp(samples[:, 0])
    amplitude_samples = np.exp(samples[:, 1])
    eccentricity_samples = samples[:, 2] ** 2 + samples[:, 3] ** 2
    period = float(np.median(period_samples))
    mean_at_ref = float(np.median(samples[:, 4]))

    observed_trajectories = rv_trajectories(times, samples)
    observed_orbit = np.median(observed_trajectories, axis=0)
    nuisance, jitters = profile_nuisance_model(
        times, velocities, errors, instruments, observed_orbit
    )
    detrended_velocity = velocities - nuisance
    effective_error = np.sqrt(errors**2 + jitters[instruments] ** 2)

    phase = np.mod(
        mean_at_ref / TWOPI + (times - T_REF) / period,
        1.0,
    )
    phase_grid = np.linspace(0.0, 1.0, 600)
    grid_times = T_REF + (phase_grid - mean_at_ref / TWOPI) * period
    grid_trajectories = rv_trajectories(grid_times, samples)
    lower, median_curve, upper = np.quantile(
        grid_trajectories, [0.16, 0.50, 0.84], axis=0
    )
    residual = detrended_velocity - observed_orbit

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.linewidth": 0.8,
            "xtick.direction": "in",
            "ytick.direction": "in",
        }
    )
    figure, (axis, residual_axis) = plt.subplots(
        2,
        1,
        figsize=(8.2, 6.2),
        sharex=True,
        gridspec_kw={"height_ratios": [3.2, 1.0], "hspace": 0.06},
        constrained_layout=False,
    )

    colors = ["#C44E34", "#2878B5"]
    labels = ["MIKE", "PFS"]
    for instrument, (color, label) in enumerate(zip(colors, labels)):
        selected = instruments == instrument
        axis.errorbar(
            phase[selected],
            detrended_velocity[selected],
            yerr=effective_error[selected],
            fmt="o",
            ms=4.2,
            color=color,
            ecolor=color,
            elinewidth=0.8,
            capsize=0,
            alpha=0.82,
            label=f"{label} ({selected.sum()})",
            zorder=2,
        )
        residual_axis.errorbar(
            phase[selected],
            residual[selected],
            yerr=effective_error[selected],
            fmt="o",
            ms=3.8,
            color=color,
            ecolor=color,
            elinewidth=0.7,
            capsize=0,
            alpha=0.78,
            zorder=2,
        )

    axis.fill_between(
        phase_grid,
        lower,
        upper,
        color="#9A9A9A",
        alpha=0.34,
        linewidth=0,
        label="Posterior 16-84%",
        zorder=1,
    )
    axis.plot(
        phase_grid,
        median_curve,
        color="#171717",
        linewidth=2.0,
        label="Posterior median",
        zorder=3,
    )
    residual_axis.axhline(0.0, color="#171717", linewidth=1.0, zorder=1)

    period_interval = np.quantile(period_samples, [0.16, 0.84])
    amplitude_interval = np.quantile(amplitude_samples, [0.16, 0.50, 0.84])
    eccentricity_interval = np.quantile(eccentricity_samples, [0.16, 0.50, 0.84])
    summary = (
        f"P = {period:.2f} (+{period_interval[1] - period:.2f}/"
        f"-{period - period_interval[0]:.2f}) d\n"
        f"K = {amplitude_interval[1]:.2f} (+{amplitude_interval[2] - amplitude_interval[1]:.2f}/"
        f"-{amplitude_interval[1] - amplitude_interval[0]:.2f}) m s$^{{-1}}$\n"
        f"e = {eccentricity_interval[1]:.2f} (+{eccentricity_interval[2] - eccentricity_interval[1]:.2f}/"
        f"-{eccentricity_interval[1] - eccentricity_interval[0]:.2f})"
    )
    axis.text(
        0.025,
        0.965,
        summary,
        transform=axis.transAxes,
        ha="left",
        va="top",
        fontsize=9.5,
        linespacing=1.35,
        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.82, "pad": 4},
        zorder=4,
    )

    axis.set_title("Target 4 candidate: phase-folded radial velocity", pad=12, fontsize=13)
    axis.set_ylabel("Detrended RV (m s$^{-1}$)")
    residual_axis.set_ylabel("O - C\n(m s$^{-1}$)")
    residual_axis.set_xlabel("Orbital phase (phase 0 = periastron)")
    residual_axis.set_xlim(0.0, 1.0)
    residual_axis.set_xticks(np.linspace(0.0, 1.0, 6))
    axis.legend(loc="upper right", frameon=False, fontsize=9, ncol=2)
    axis.grid(axis="y", color="#D8D8D8", linewidth=0.6, alpha=0.65)
    residual_axis.grid(axis="y", color="#D8D8D8", linewidth=0.6, alpha=0.65)
    figure.subplots_adjust(left=0.12, right=0.98, top=0.91, bottom=0.12)

    output_png = HERE / "target4_phase_folded_planet_quadratic.png"
    output_pdf = HERE / "target4_phase_folded_planet_quadratic.pdf"
    figure.savefig(output_png, dpi=220, facecolor="white")
    figure.savefig(output_pdf, facecolor="white")
    print(f"Saved {output_png}")
    print(f"Saved {output_pdf}")
    print(
        "Posterior medians: "
        f"P={period:.5f} d, K={amplitude_interval[1]:.5f} m/s, "
        f"e={eccentricity_interval[1]:.5f}"
    )
    print(f"Profiled RV jitters: MIKE={jitters[0]:.3f}, PFS={jitters[1]:.3f} m/s")


if __name__ == "__main__":
    main()
