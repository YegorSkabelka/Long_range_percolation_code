import numpy as np
import matplotlib.pyplot as plt


def lower_bound(d, alpha):
    alpha = np.asarray(alpha, dtype=float)
    y = np.full_like(alpha, np.nan, dtype=float)

    if d == 1:
        mask = (1 < alpha) & (alpha < 2)
    elif d >= 2:
        mask = alpha > 1
    else:
        return y

    s = np.minimum(d * (alpha[mask] - 1), 1.0)
    y[mask] = (d + s) / (d - s)

    return y


def upper_bound(d, alpha):
    alpha = np.asarray(alpha, dtype=float)
    y = np.full_like(alpha, np.nan, dtype=float)

    mask = (1 < alpha) & (alpha < 2)
    y[mask] = (alpha[mask] + 1) / (2 - alpha[mask])

    return y


def exact_delta(d, alpha):
    alpha = np.asarray(alpha, dtype=float)
    y = np.full_like(alpha, np.nan, dtype=float)

    if d in (1, 2):
        mask = (4 / 3 < alpha) & (alpha < 1 + 1 / d)
        y[mask] = alpha[mask] / (2 - alpha[mask])
        # If you want to use your theorem literally, replace this line by:
        # y[mask] = (alpha[mask] + 1) / (2 - alpha[mask])

    return y


fig, axs = plt.subplots(1, 2, figsize=(12, 4))

for ax, d in zip(axs, [1, 2]):
    alphas = np.linspace(1.001, 1.999, 1000)

    lb = lower_bound(d, alphas)
    ub = upper_bound(d, alphas)
    ex = exact_delta(d, alphas)

    ax.plot(alphas, lb, label=r"Lower bound", color="orange")
    ax.plot(alphas, ub, label=r"Upper bound")
    ax.plot(alphas, ex, linewidth=3, label=r"Exact value", color="red")

    valid = np.isfinite(lb) & np.isfinite(ub)
    ax.fill_between(alphas, lb, ub, where=valid, alpha=0.15)

    ax.axvline(4 / 3, linestyle=":", linewidth=2, label=r"$4/3$", color="black")
    ax.axvline(1 + 1 / d, linestyle="--", linewidth=2, label=r"$1+1/d$", color="black")

    ax.set_title(fr"$d={d}$")
    ax.set_xlabel(r"$\alpha$")
    ax.set_ylabel(r"$\delta$")
    ax.set_ylim(0, 20)
    ax.legend()

plt.tight_layout()
plt.show()

import numpy as np
import matplotlib.pyplot as plt


def lower_bound(d, alpha):
    alpha = np.asarray(alpha, dtype=float)
    y = np.full_like(alpha, np.nan, dtype=float)

    if d == 1:
        mask = (1 <= alpha) & (alpha < 2)
    elif d >= 2:
        mask = alpha >= 1
    else:
        return y

    s = np.minimum(d * (alpha[mask] - 1), 1.0)
    y[mask] = (d + s) / (d - s)

    return y


def upper_bound(d, alpha):
    alpha = np.asarray(alpha, dtype=float)
    y = np.full_like(alpha, np.nan, dtype=float)

    mask = (1 <= alpha) & (alpha < 2)
    y[mask] = (alpha[mask] + 1) / (2 - alpha[mask])

    return y


def exact_delta(d, alpha):
    alpha = np.asarray(alpha, dtype=float)
    y = np.full_like(alpha, np.nan, dtype=float)

    if d in (1, 2):
        mask = (4 / 3 <= alpha) & (alpha <= 1 + 1 / d)
        y[mask] = alpha[mask] / (2 - alpha[mask])
        # If you want to use your theorem literally, replace this line by:
        # y[mask] = (alpha[mask] + 1) / (2 - alpha[mask])

    return y


fig, axs = plt.subplots(1, 2, figsize=(12, 4))

for ax, d in zip(axs, [1, 2]):
    # Starts exactly at alpha = 1.
    # endpoint=False avoids division problems at alpha = 2.
    alphas = np.linspace(1, 2, 1000, endpoint=False)

    lb = lower_bound(d, alphas)
    ub = upper_bound(d, alphas)
    ex = exact_delta(d, alphas)

    ax.plot(alphas, lb, label=r"Lower bound", color="green")
    ax.plot(alphas, ub, label=r"Upper bound")
    ax.plot(alphas, ex, linewidth=3, label=r"Exact value", color="red")

    valid = np.isfinite(lb) & np.isfinite(ub)
    ax.fill_between(alphas, lb, ub, where=valid, alpha=0.15)

    ax.axvline(4 / 3, linestyle=":", linewidth=2, label=r"$4/3$", color="black")
    if d == 2:
        ax.axvline(1 + 1 / d, linestyle="--", linewidth=2, label=r"$1+1/d$", color="black")

    ax.set_title(fr"$d={d}$")
    ax.set_xlabel(r"$\alpha$")
    ax.set_ylabel(r"$\delta$")

    # Exact plot window: no whitespace left of alpha = 1 or right of alpha = 2.
    ax.set_xlim(1, 2)
    ax.set_ylim(0, 20)
    ax.margins(x=0)

    ax.grid(True, alpha=0.4)
    ax.legend()

plt.tight_layout()
plt.show()

