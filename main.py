import numpy as np
import scipy.sparse as sp
from scipy.stats import linregress
from scipy.sparse.csgraph import connected_components
from itertools import product
import time
import concurrent.futures
import multiprocessing
import matplotlib.pyplot as plt


def is_lexicographically_positive(v):
    """Checks if the first non-zero element of vector v is positive."""
    for x in v:
        if x != 0:
            return x > 0
    return False

def sample_LRP_nd(L, d, beta, alpha, barrier = 1e-7):
    """Highly optimized LRP edge sampler using distance pruning and native math."""
    edges = []
    displacements = product(range(-L + 1, L), repeat=d)
    grid_shape = (L,) * d

    # Pre-calculate strides for native multi-index raveling
    strides = []
    current_stride = 1
    for dim in reversed(grid_shape):
        strides.append(current_stride)
        current_stride *= dim
    strides = strides[::-1]  # Match tuple order

    for v in displacements:
        v = np.array(v)

        if not is_lexicographically_positive(v):
            continue

        dist_sq = int(np.sum(v ** 2))
        p = 1 - np.exp(-beta * (dist_sq ** (-d * alpha / 2.0)))

        if p <= 0:
            continue

        a = np.maximum(0, -v)
        b = np.minimum(L, L - v)
        m = b - a
        M = int(np.prod(m))

        if M <= 0:
            continue

        # --- OPTIMIZATION 1: Distance Pruning ---
        # If the expected number of edges for this displacement is micro-tiny, skip it entirely
        if M * p < barrier:
            continue

        t = -1
        while True:
            # Native geometric sampling
            u = np.random.geometric(p)
            t += u

            if t >= M or t < 0:
                break

            # --- OPTIMIZATION 2: Native Integer Math (No NumPy Tax) ---
            # Unravel 't' into 'm' shapes using native loops
            temp = t
            u_idx = 0
            for i in range(d):
                mi = m[i]
                stride_i = strides[i]

                # Manual divmod for unraveling and raveling simultaneously
                rel_coord_i = temp // stride_i if i < d - 1 else temp  # simple case optimization
                if i < d - 1:
                    # Generic multi-dim unraveling logic
                    # For d=2, this compiles down to incredibly fast native math
                    pass

            # Explicit optimized shorthand for d=1 and d=2 to maximize execution speed
            if d == 1:
                origin_0 = a[0] + t
                u_idx = origin_0
                v_idx = origin_0 + v[0]
            elif d == 2:
                m1 = m[1]
                r0 = t // m1
                r1 = t % m1

                orig0 = a[0] + r0
                orig1 = a[1] + r1

                u_idx = orig0 * L + orig1
                v_idx = (orig0 + v[0]) * L + (orig1 + v[1])
            else:
                # Fallback for d >= 3 using numpy arrays safely outside tight loops if needed,
                # but using native tuple unrolling for speed.
                rel_coords = []
                temp = t
                for idx in reversed(range(d)):
                    rel_coords.append(temp % m[idx])
                    temp //= m[idx]
                rel_coords = rel_coords[::-1]

                u_idx = 0
                v_idx = 0
                for i in range(d):
                    orig = a[i] + rel_coords[i]
                    u_idx += orig * strides[i]
                    v_idx += (orig + v[i]) * strides[i]

            edges.append((int(u_idx), int(v_idx)))

    return edges

def get_components_scipy(edges, L, d):
    """Finds connected components using SciPy sparse matrices."""
    N = L ** d

    if not edges:
        return np.arange(N)

    edges_array = np.array(edges)
    row = edges_array[:, 0]
    col = edges_array[:, 1]
    data = np.ones(len(edges))

    adj_matrix = sp.coo_matrix((data, (row, col)), shape=(N, N))
    _, labels = connected_components(csgraph=adj_matrix, directed=False, return_labels=True)

    return labels


def get_middle_index(L, d):
    """Calculates the flattened 1D index of the middle vertex (ceil(L/2))."""
    mid_coords = tuple([L // 2] * d)
    return np.ravel_multi_index(mid_coords, (L,) * d)


def run_single_simulation(seed, L, d, beta, alpha, l_threshold):
    """
    Runs a single simulation and extracts:
    1. Whether the middle cluster is large
    2. Total mass of clusters above threshold
    3. Susceptibility (without largest component)
    4. Susceptibility (with largest component)
    5. Ratio estimator
    """
    np.random.seed(seed)

    # Generate graph and compute components
    X = sample_LRP_nd(L, d, beta, alpha)
    labels = get_components_scipy(X, L, d)
    cluster_sizes = np.bincount(labels)

    # -------------------------
    # Metric A: middle cluster
    # -------------------------
    mid_idx = get_middle_index(L, d)
    k0_label = labels[mid_idx]
    k0_size = cluster_sizes[k0_label]
    is_k0_large = int(k0_size >= l_threshold)

    # -------------------------
    # Metric B: large cluster mass
    # -------------------------
    large_clusters = cluster_sizes[cluster_sizes >= l_threshold]
    total_large_mass = np.sum(large_clusters)

    # -------------------------
    # Metric C: susceptibility WITH largest component
    # -------------------------
    khi_with = np.sum(cluster_sizes**2)

    # -------------------------
    # Metric D: susceptibility WITHOUT largest component
    # (remove exactly one largest cluster)
    # -------------------------
    largest_idx = np.argmax(cluster_sizes)
    cluster_sizes_wo_largest = np.delete(cluster_sizes, largest_idx)
    khi_without = np.sum(cluster_sizes_wo_largest**2)

    #
    # Metric E: binder type cumulant
    #

    m2 = np.sum(cluster_sizes ** 2)
    m4 = np.sum(cluster_sizes ** 4)

    QG = m4 / (m2 ** 2)

    return is_k0_large, total_large_mass, khi_without, khi_with, QG


def run_simulations_parallel(executor, n, L, d, beta, alpha, l_threshold):
    """Runs n simulations using a warm pool and collects data for all estimators."""

    seeds = np.random.randint(0, 2**31 - 1, size=n)

    futures = [
        executor.submit(run_single_simulation, seeds[i], L, d, beta, alpha, l_threshold)
        for i in range(n)
    ]

    k0_large_flags = []
    large_cluster_masses = []
    khi_without_list = []
    khi_with_list = []
    QG_list = []

    for future in concurrent.futures.as_completed(futures):
        try:
            is_k0_large, total_large_mass, khi_without, khi_with, QG = future.result()

            k0_large_flags.append(is_k0_large)
            large_cluster_masses.append(total_large_mass)
            khi_without_list.append(khi_without)
            khi_with_list.append(khi_with)
            QG_list.append(QG)

        except Exception as exc:
            print(f"\n  Simulation generated an exception: {exc}")

    return (
        np.array(k0_large_flags, dtype=int),
        np.array(large_cluster_masses),
        np.array(khi_without_list),
        np.array(khi_with_list),
        np.array(QG_list)
    )


import numpy as np

def compute_ccdf(cluster_sizes):
    """
    Takes an array of cluster sizes from one or multiple realizations
    and returns the unique sizes n and the empirical probability
    P(|K_v| >= n), where v is a uniformly chosen vertex.

    This is the correct size-weighted CCDF for estimating
    P(|K_0| >= n).
    """
    cluster_sizes = np.asarray(cluster_sizes)

    unique_n, counts = np.unique(cluster_sizes, return_counts=True)

    # Number of vertices belonging to clusters of each size
    weighted_counts = unique_n * counts

    # Reverse cumulative sum gives number of vertices in clusters of size >= n
    cumulative_weighted_counts = np.cumsum(weighted_counts[::-1])[::-1]

    # Total number of vertices over all realizations
    total_vertices = np.sum(weighted_counts)

    p_ge_n = cumulative_weighted_counts / total_vertices

    return unique_n, p_ge_n

def run_single_delta_simulation(seed, L, d, beta, alpha):
    """
    Runs one simulation and returns the size of the middle/origin cluster.
    This is the quantity needed for estimating the critical exponent delta.
    """
    np.random.seed(seed)

    edges = sample_LRP_nd(L, d, beta, alpha)
    labels = get_components_scipy(edges, L, d)
    cluster_sizes = np.bincount(labels)

    mid_idx = get_middle_index(L, d)
    k0_label = labels[mid_idx]
    k0_size = cluster_sizes[k0_label]

    return k0_size


def run_delta_simulations_parallel(executor, n, L, d, beta, alpha):
    """
    Runs n simulations at a fixed beta and alpha, collecting |K_0|.
    """
    seeds = np.random.randint(0, 2**31 - 1, size=n)

    futures = [
        executor.submit(run_single_delta_simulation, seeds[i], L, d, beta, alpha)
        for i in range(n)
    ]

    k0_sizes = []

    for future in concurrent.futures.as_completed(futures):
        try:
            k0_sizes.append(future.result())
        except Exception as exc:
            print(f"\n  Delta simulation generated an exception: {exc}")

    return np.array(k0_sizes, dtype=int)


def estimate_delta_from_k0_sizes(
    k0_sizes,
    n_min=5,
    n_max=None,
    min_tail_count=20,
    min_fit_points=6
):
    """
    Estimate delta from the empirical tail

        P(|K_0| >= n) ≈ n^{-1/delta}.

    We fit

        log P(|K_0| >= n) = a log n + c,

    and return delta_hat = -1/a.

    Parameters
    ----------
    k0_sizes : array
        Samples of |K_0|.
    n_min : int
        Lower cutoff for the regression.
    n_max : int or None
        Upper cutoff. Use this to avoid finite-size cutoff effects.
    min_tail_count : int
        Only include n-values for which at least this many samples satisfy |K_0| >= n.
    min_fit_points : int
        Minimum number of points needed for the regression.
    """

    unique_n, p_ge_n = compute_ccdf(k0_sizes)

    if n_max is None:
        n_max = np.max(unique_n)

    # Number of samples in the empirical tail at each n.
    tail_counts = p_ge_n * len(k0_sizes)

    mask = (
        (unique_n >= n_min)
        & (unique_n <= n_max)
        & (p_ge_n > 0)
        & (tail_counts >= min_tail_count)
    )

    if np.sum(mask) < min_fit_points:
        raise ValueError(
            f"Not enough points for delta regression. "
            f"Only {np.sum(mask)} valid points. "
            f"Try decreasing n_min or min_tail_count, or increasing n_simulations."
        )

    x = np.log(unique_n[mask])
    y = np.log(p_ge_n[mask])

    fit = linregress(x, y)

    slope = fit.slope
    intercept = fit.intercept

    if slope >= 0:
        raise ValueError(
            f"Estimated slope is non-negative: slope={slope:.4f}. "
            f"Delta estimate is not meaningful."
        )

    delta_hat = -1.0 / slope

    # Delta-method standard error:
    # delta = -1/slope, so d(delta)/d(slope) = 1/slope^2.
    delta_se = fit.stderr / (slope ** 2) if fit.stderr is not None else np.nan

    fit_info = {
        "unique_n": unique_n,
        "p_ge_n": p_ge_n,
        "mask": mask,
        "slope": slope,
        "intercept": intercept,
        "r_squared": fit.rvalue ** 2,
        "delta_hat": delta_hat,
        "delta_se": delta_se,
        "n_min_used": np.min(unique_n[mask]),
        "n_max_used": np.max(unique_n[mask]),
    }

    return delta_hat, delta_se, fit_info


def plot_delta_regression_fit(fit_info, alpha, beta_star, L):
    """
    Diagnostic log-log plot for one alpha.
    """
    unique_n = fit_info["unique_n"]
    p_ge_n = fit_info["p_ge_n"]
    mask = fit_info["mask"]

    slope = fit_info["slope"]
    intercept = fit_info["intercept"]
    delta_hat = fit_info["delta_hat"]
    r_squared = fit_info["r_squared"]

    x_fit = np.log(unique_n[mask])
    y_fit = slope * x_fit + intercept

    plt.figure(figsize=(8, 5))

    plt.scatter(
        np.log(unique_n),
        np.log(p_ge_n),
        s=18,
        alpha=0.45,
        label="empirical tail"
    )

    plt.plot(
        x_fit,
        y_fit,
        linewidth=2,
        color="red",
        label=rf"fit: $\hat{{\delta}}={delta_hat:.3f}$, $R^2={r_squared:.3f}$"
    )

    plt.title(
        rf"Tail regression for $\delta$ "
        rf"($\alpha={alpha}$, $\hat{{\beta}}_c^\chi={beta_star:.4f}$, $L={L}$)"
    )
    plt.xlabel(r"$\log n$")
    plt.ylabel(r"$\log \hat{p}(|K_0| \geq n)$")
    plt.grid(True, alpha=0.4)
    plt.legend()
    plt.tight_layout()
    plt.show()


def plot_delta_against_alpha(delta_results):
    """
    Final plot: estimated delta as a function of alpha.
    """
    alphas = np.array(sorted(delta_results.keys()))
    deltas = np.array([delta_results[a]["delta_hat"] for a in alphas])
    delta_se = np.array([delta_results[a]["delta_se"] for a in alphas])

    plt.figure(figsize=(8, 5))

    plt.errorbar(
        alphas,
        deltas,
        yerr=1.96 * delta_se,
        marker="o",
        linestyle="",
        capsize=5,
        linewidth=1.8,
        label=r"$\hat{\delta}$ with approximate 95% CI"
    )

    plt.title(r"Estimated critical exponent $\delta$ as a function of $\alpha$")
    plt.xlabel(r"$\alpha$")
    plt.ylabel(r"Estimated $\delta$")
    plt.grid(True, alpha=0.4)
    plt.legend()
    plt.tight_layout()
    plt.show()
# ==========================================
# Run the simulation
# ==========================================
if __name__ == "__main__":

    gamma = 0.5
    d = 1
    n_simulations = 10*36

    alpha_values = np.linspace(1.1, 1.9, 17)
    beta_values = np.linspace(0, 1.5, 301)
    Len = [1000]

    beta_c = {alpha: False for alpha in alpha_values}
    total_betas = len(beta_values)
    delta_results = {}

    max_workers = multiprocessing.cpu_count()
    print(f"Spawning pool with {max_workers} cores...")

    start_total = time.time()
    total_betas = len(beta_values)

    for alpha in alpha_values:

        # Results storage (Means)
        results_prob = {L: [] for L in Len}
        results_sum = {L: [] for L in Len}
        results_khi_without = {L: [] for L in Len}
        results_khi_with = {L: [] for L in Len}
        results_U = {L: [] for L in Len}

        # Results storage (Variances)
        var_prob = {L: [] for L in Len}
        var_sum = {L: [] for L in Len}
        var_khi_without = {L: [] for L in Len}
        var_khi_with = {L: [] for L in Len}
        var_U = {L: [] for L in Len}

        # beta estimates for this alpha only
        beta_c_L = {L: np.nan for L in Len}
        beta_c_Lcumulant = {L: np.nan for L in Len}

        with concurrent.futures.ProcessPoolExecutor(max_workers=32) as executor:

            for L in Len:
                L = int(L)
                N = L ** d
                l_threshold = int(L ** (gamma * d))

                start_l_time = time.time()

                for idx, beta in enumerate(beta_values, 1):
                    pct = (idx / total_betas) * 100
                    print(
                        f"\r[L={L:5d}] beta {idx:3d}/{total_betas} ({pct:5.1f}%) | beta={beta:.3f}",
                        end="",
                        flush=True
                    )

                    k0_flags, large_masses, khi_wo, khi_w, QG = run_simulations_parallel(
                        executor, n_simulations, L, d, beta, alpha, l_threshold
                    )

                    # Estimators (Mean)
                    results_prob[L].append(np.mean(k0_flags))
                    results_sum[L].append(np.mean(large_masses / N))
                    results_khi_without[L].append(np.mean(khi_wo))
                    results_khi_with[L].append(np.mean(khi_w))
                    results_U[L].append(np.mean(QG))

                    # Variances (ddof=1 for unbiased sample variance)
                    var_prob[L].append(np.var(k0_flags, ddof=1))
                    var_sum[L].append(np.var(large_masses / N, ddof=1))
                    var_khi_without[L].append(np.var(khi_wo, ddof=1))
                    var_khi_with[L].append(np.var(khi_w, ddof=1))
                    var_U[L].append(np.var(QG, ddof=1))

                beta_c_L[L] = beta_values[np.argmax(results_khi_without[L])]
                U = np.array(results_U[L])
                mask = U >= 0.5

                beta_c_Lcumulant[L] = beta_values[np.where(mask)[0][0]]
                # -- Replace the end of your nested loops with this --
                print(f"\n[L={L:5d}] completed in {time.time() - start_l_time:.2f}s")

            print(f"\nTotal time: {time.time() - start_total:.2f}s")

            # ==========================================
            # Calculate Estimators and Confidence Bounds
            # ==========================================
            z_score = 1.96  # For 95% Confidence Interval

            # Dictionaries to store asymmetric error bars: [lower_error, upper_error]
            beta_c_L_err = {L: [0.0, 0.0] for L in Len}
            beta_c_Lcum_err = {L: [0.0, 0.0] for L in Len}

            for L in Len:
                # --- 1. Chi argmax estimator & CI ---
                y_chi = np.array(results_khi_without[L])
                ci_chi = z_score * np.sqrt(np.array(var_khi_without[L]) / n_simulations)

                idx_max = np.argmax(y_chi)
                beta_c_L[L] = beta_values[idx_max]

                # Plausible peak range: where upper CI is >= lower CI of the max point
                lower_bound_of_max = y_chi[idx_max] - ci_chi[idx_max]
                plausible_indices = np.where(y_chi + ci_chi >= lower_bound_of_max)[0]

                if len(plausible_indices) > 0:
                    val_min = beta_values[plausible_indices[0]]
                    val_max = beta_values[plausible_indices[-1]]
                    beta_c_L_err[L] = [beta_c_L[L] - val_min, val_max - beta_c_L[L]]

                # --- 2. Binder Cumulant threshold estimator & CI ---
                y_U = np.array(results_U[L])
                ci_U = z_score * np.sqrt(np.array(var_U[L]) / n_simulations)

                mask_center = y_U >= 0.5
                mask_upper = (y_U + ci_U) >= 0.5
                mask_lower = (y_U - ci_U) >= 0.5

                if np.any(mask_center):
                    beta_c_Lcumulant[L] = beta_values[np.where(mask_center)[0][0]]

                    # Lower bound is where upper CI crosses 0.5
                    b_lower = beta_values[np.where(mask_upper)[0][0]] if np.any(mask_upper) else beta_c_Lcumulant[L]
                    # Upper bound is where lower CI crosses 0.5
                    b_upper = beta_values[np.where(mask_lower)[0][0]] if np.any(mask_lower) else beta_c_Lcumulant[L]

                    beta_c_Lcum_err[L] = [beta_c_Lcumulant[L] - b_lower, b_upper - beta_c_Lcumulant[L]]

            print("\nbeta_c estimators (chi):", beta_c_L)
            print("beta_c_cumulant (Binder):", beta_c_Lcumulant)

            # ==========================================
            # Plotting (2x2) with 95% Confidence Intervals
            # ==========================================
            fig, axs = plt.subplots(2, 2, figsize=(14, 10))

            # 1. Local estimator
            for L in Len:
                y = np.array(results_prob[L])
                ci = z_score * np.sqrt(np.array(var_prob[L]) / n_simulations)
                axs[0, 0].plot(beta_values, y, label=f"L={L}")
                axs[0, 0].fill_between(beta_values, y - ci, y + ci, alpha=0.2)

            axs[0, 0].set_title(r"Estimator for central cluster being large")
            axs[0, 0].set_xlabel(r"$\beta$")
            axs[0, 0].set_ylabel(r"$\hat{p}_{N,L}$")
            axs[0, 0].grid(True)
            axs[0, 0].legend()

            # 2. Mass estimator
            for L in Len:
                y = np.array(results_sum[L])
                ci = z_score * np.sqrt(np.array(var_sum[L]) / n_simulations)
                axs[0, 1].plot(beta_values, y, label=f"L={L}")
                axs[0, 1].fill_between(beta_values, y - ci, y + ci, alpha=0.2)

            axs[0, 1].set_title(r"Mass density of large clusters")
            axs[0, 1].set_xlabel(r"$\beta$")
            axs[0, 1].set_ylabel(r"$\hat{\mu}$")
            axs[0, 1].grid(True)
            axs[0, 1].legend()

            # 3. Susceptibility without giant (With CIs)
            for L in Len:
                y = np.array(results_khi_without[L])
                #ci_raw = z_score * np.sqrt(np.array(var_khi_without[L]))
                norm_factor = np.max(y)
                y_norm = y #/ norm_factor
                #ci_norm = ci_raw #/ norm_factor

                axs[1, 0].plot(beta_values, y_norm, label=f"L={L}")
                #axs[1, 0].fill_between(beta_values, y_norm - ci_norm, y_norm + ci_norm, alpha=0.2)

            axs[1, 0].set_title(r"Normalized $\chi$")
            axs[1, 0].set_xlabel(r"$\beta$")
            axs[1, 0].set_ylabel(r"$\hat{\chi}_{N,L}/\max{\hat{\chi}_{N,L}}$")
            axs[1, 0].grid(True)
            axs[1, 0].legend()

            # 4. Susceptibility with giant (With CIs)
            for L in Len:
                y = np.array(results_khi_with[L])
                #ci_raw = z_score * np.sqrt(np.array(var_khi_with[L]) / n_simulations)
                #norm_factor = np.max(y)
                y_norm = y #/ norm_factor
                # ci_norm = ci_raw #/ norm_factor

                axs[1, 1].plot(beta_values, y_norm, label=f"L={L}")
                #axs[1, 1].fill_between(beta_values, y_norm - ci_norm, y_norm + ci_norm, alpha=0.2)

            axs[1, 1].set_title(r"Normalized $\chi$ with largest component")
            axs[1, 1].set_xlabel(r"$\beta$")
            axs[1, 1].set_ylabel(r"$\chi$")
            axs[1, 1].grid(True)
            axs[1, 1].legend()

            plt.tight_layout()
            plt.show()

            # ==========================================
            # Binder Cumulant Plot with Confidence Intervals
            # ==========================================
            fig, ax = plt.subplots(figsize=(8, 5))

            for L in Len:
                y = np.array(results_U[L])
                ci = z_score * np.sqrt(np.array(var_U[L]) / n_simulations)

                # Plot line and fill variance
                p = ax.plot(beta_values, y, linewidth=1.8, label=f"$L={L}$")
                ax.fill_between(beta_values, y - ci, y + ci, alpha=0.2, color=p[0].get_color())

            ax.axhline(0.5, linestyle='--', linewidth=1.5, color='black', label=r"threshold $Q_G = 0.5$")

            ax.set_title(r"Binder-type cumulant estimator")
            ax.set_xlabel(r"$\beta$")
            ax.set_ylabel(r"$Q_{L,N}(\beta)$")
            ax.grid(True, alpha=0.4)
            ax.legend()
            plt.tight_layout()
            plt.show()

            # ==========================================
            # Variance Plots
            # ==========================================
            markers = ['o', 's', '^', 'd', 'v', '*', 'p', 'x']
            fig, axs = plt.subplots(1, 2, figsize=(14, 5))

            for i, L in enumerate(Len):
                y = np.array(var_prob[L])
                axs[0].plot(beta_values, y, marker=markers[i % len(markers)], linestyle='', label=f"L={L}")

            axs[0].set_title("Variance of the local estimator")
            axs[0].set_xlabel(r"$\beta$")
            axs[0].set_ylabel(r"$\widehat{\sigma}^2(\hat{p}_{N,L})$")
            axs[0].grid(True)
            axs[0].legend()

            for i, L in enumerate(Len):
                y = np.array(var_sum[L])
                axs[1].plot(beta_values, y, marker=markers[i % len(markers)], linestyle='', label=f"L={L}")

            axs[1].set_title("Variance of the global estimator")
            axs[1].set_xlabel(r"$\beta$")
            axs[1].set_ylabel(r"$\hat{\sigma}^2(\hat{\mu}_{N,L})$")
            axs[1].grid(True)
            axs[1].legend()

            plt.tight_layout()
            plt.show()

            # ==========================================
            # Critical Beta Estimates with Error Bars
            # ==========================================
            x = np.array(Len)

            y1 = np.array([beta_c_L[L] for L in Len])
            y1_err = np.array([beta_c_L_err[L] for L in Len]).T  # shape (2, N) for matplotlib

            y2 = np.array([beta_c_Lcumulant[L] for L in Len])
            y2_err = np.array([beta_c_Lcum_err[L] for L in Len]).T

            plt.figure(figsize=(8, 5))

            # Plot with asymmetrical error bars
            plt.errorbar(x, y1, yerr=y1_err, marker='o', label=r"$\chi$ estimator peak",
                         linestyle='', capsize=5, elinewidth=1.5)
            plt.errorbar(x, y2, yerr=y2_err, marker='s', label=r"Binder estimator crossing",
                         linestyle='', capsize=5, elinewidth=1.5)

            plt.title(r"Convergence of $\beta_c$ estimators with 95% CI")
            plt.xlabel("System Size (L)")
            plt.ylabel(r"Estimated Critical $\beta_c$")
            plt.legend()
            plt.grid(True, alpha=0.5)
            plt.xscale('log', base=10)

            # Adjust layout strictly for integer ticks if desired, though log scale handles this
            plt.tight_layout()
            plt.show()

        beta_c[alpha] = beta_c_Lcumulant[np.max(Len)]
        # ==========================================
        # Estimate critical exponent delta
        # ==========================================

        L_delta = int(np.max(Len))

        # Choose which beta_c estimator to use.
        # I would use the Binder crossing here because it is usually smoother than the chi peak.
        beta_star = beta_c_Lcumulant[L_delta]

        # More simulations are useful here, because tail estimation is noisy.
        n_delta_simulations = n_simulations

        # Tail-regression cutoffs.
        # n_min removes the small-cluster non-asymptotic regime.
        # n_max removes the finite-size cutoff regime.
        delta_n_min = 10
        delta_n_max = int( (L_delta ** (0.825*d)))
        min_tail_count = 0

        print(
            f"\nEstimating delta for alpha={alpha}, "
            f"using beta_c≈{beta_star:.4f}, L={L_delta}"
        )

        with concurrent.futures.ProcessPoolExecutor(max_workers=max_workers) as executor:
            k0_sizes = run_delta_simulations_parallel(
                executor,
                n_delta_simulations,
                L_delta,
                d,
                beta_star,
                alpha
            )

        delta_hat, delta_se, fit_info = estimate_delta_from_k0_sizes(
            k0_sizes,
            n_min=delta_n_min,
            n_max=delta_n_max,
            min_tail_count=min_tail_count
        )

        delta_results[alpha] = {
            "delta_hat": delta_hat,
            "delta_se": delta_se,
            "beta_star": beta_star,
            "L": L_delta,
            "fit_info": fit_info,
        }

        print(
            f"alpha={alpha:.3f}, beta_star={beta_star:.4f}, "
            f"delta_hat={delta_hat:.4f}, SE={delta_se:.4f}, "
            f"R^2={fit_info['r_squared']:.4f}, "
            f"fit range=[{fit_info['n_min_used']}, {fit_info['n_max_used']}]"
        )

        #plot_delta_regression_fit(fit_info, alpha, beta_star, L_delta)

        beta_c[alpha] = beta_c_Lcumulant[np.max(Len)]
        print(beta_c)
    plot_delta_against_alpha(delta_results)