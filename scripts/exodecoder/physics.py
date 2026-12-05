import numpy as np
from scipy.optimize import minimize

from inspect_epic import aperture_integrals


RIDGES = (0.0, 0.001, 0.01)


def projected_signal(longitude, solar_zenith, basis, area=None):
    brightness = np.maximum(0, np.cos(solar_zenith)) * basis(longitude)
    signal, aperture = aperture_integrals(brightness, area)
    return signal / aperture


def epic_moments(earth, disk):
    longitude = earth["Longitude"]
    zenith = earth["SunAngleZenith"]
    if longitude.shape != disk.shape or zenith.shape != disk.shape:
        return None
    if any(field.attrs.get("units") not in (b"degrees", "degrees") for field in (longitude, zenith)):
        return None
    lon = longitude[...][disk].astype(np.float64)
    sza = zenith[...][disk].astype(np.float64)
    if not ((np.abs(lon) <= 180).all() and ((0 <= sza) & (sza <= 180)).all()):
        return None
    lon, sza = np.deg2rad(lon), np.deg2rad(sza)
    return [
        projected_signal(lon, sza, basis)
        for basis in (np.ones_like, np.cos, np.sin)
    ]


def rmse(observed, forecast):
    return float(np.sqrt(np.mean(np.square(np.asarray(forecast) - observed))))


def fit(design, observed, ridge, harmonic=True):
    design, observed = np.asarray(design), np.asarray(observed)
    constant = design[:, 0]
    denominator = constant @ constant
    if denominator <= 0:
        raise ValueError("insufficient_data: zero illumination in the training design")
    baseline = float(np.clip(constant @ observed / denominator, 0, 1))
    if not harmonic:
        return np.array([baseline, 0.0, 0.0]), None
    singular = np.linalg.svd(design, compute_uv=False)
    if len(singular) < 3 or singular[-1] < singular[0] * 1e-3:
        raise ValueError("insufficient_data: longitudinal harmonic is not identifiable")

    def objective(params):
        diff = design @ params - observed
        loss = np.mean(diff**2) + ridge * (params[1:] @ params[1:])
        gradient = 2 * design.T @ diff / len(diff)
        gradient[1:] += 2 * ridge * params[1:]
        return loss, gradient

    def bounds(params):
        constant = params[0]
        amplitude_squared = params[1:] @ params[1:]
        return np.array([constant**2 - amplitude_squared, (1 - constant)**2 - amplitude_squared])

    result = minimize(
        objective, [baseline, 0, 0], jac=True, method="SLSQP",
        bounds=[(0, 1), (-0.5, 0.5), (-0.5, 0.5)],
        constraints={"type": "ineq", "fun": bounds},
        options={"ftol": 1e-14, "maxiter": 500},
    )
    amplitude = np.hypot(*result.x[1:])
    if not result.success or amplitude > min(result.x[0], 1 - result.x[0]) + 1e-8:
        raise ValueError("the constrained longitudinal fit did not converge to a feasible profile")
    return result.x, singular


def fit_rows(rows, ridge, harmonic=True):
    return fit([row["q"] for row in rows], [row["y"] for row in rows], ridge, harmonic)


def predict(rows, params):
    return np.asarray([row["q"] for row in rows]) @ params


def profile(params):
    mean, cosine, sine = params
    amplitude = float(np.hypot(cosine, sine))
    return {
        "coefficients": params.tolist(),
        "amplitude": amplitude,
        "phase_east_deg": float(np.rad2deg(np.arctan2(sine, cosine))) if amplitude > 1e-10 else None,
    }


def train(rows):
    folds = []
    for day in (1, 2):
        earlier = [row for row in rows if row["day"] < day]
        held = [row for row in rows if row["day"] == day]
        constant, _ = fit_rows(earlier, 0, False)
        folds.append((earlier, held, constant))

    scores = {}
    attempts = {}
    for ridge in RIDGES:
        scores[ridge] = []
        attempts[ridge] = []
        for earlier, held, constant in folds:
            harmonic, _ = fit_rows(earlier, ridge)
            observations = np.asarray([row["y"] for row in held])
            baseline_errors = observations - predict(held, constant)
            harmonic_errors = observations - predict(held, harmonic)
            error = rmse(observations, predict(held, harmonic))
            scores[ridge].append(error)
            attempts[ridge].append({
                "profile": profile(harmonic),
                "delta_rmse": error - rmse(observations, predict(held, constant)),
                "timestamps": [row["t"] for row in held],
                "baseline_residuals": baseline_errors.tolist(),
                "harmonic_residuals": harmonic_errors.tolist(),
            })
    means = {ridge: float(np.mean(values)) for ridge, values in scores.items()}
    chosen = max(ridge for ridge in RIDGES if means[ridge] <= min(means.values()) + 1e-12)
    baseline, _ = fit_rows(rows, 0, False)
    harmonic, singular = fit_rows(rows, chosen)
    return {
        "baseline": profile(baseline),
        "harmonic": profile(harmonic),
        "singular_values": singular.tolist(),
        "ridge": chosen,
        "development_rmse": {str(ridge): means[ridge] for ridge in RIDGES},
        "development": attempts[chosen],
    }
