import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle   # [added] needed by plot_solution

print("Name:N.SREEKAR REDDY| USN: 1BF24CS187")


class SolarPlacementProblem:
    def __init__(
        self,
        site_w=30.0,              # site width (x direction, metres)
        site_h=20.0,              # site height (y direction, metres, +y = North)
        panel_w=1.7,              # panel width (m)
        # ---- [added] the rest of the signature and the attribute set-up below were
        # ---- cut off in the report; reconstructed so the program runs ----
        panel_h=1.0,              # panel depth (m)
        n_panels=12,              # number of panels to place
        gap=0.15,                 # minimum spacing between panels (m)
        obstacles=None,           # list of (x, y, width, depth, height)
        cell=0.25,                # grid resolution (m)
        n_sun_samples=24,         # sun positions sampled over the day
        max_sun_elevation=70.0,   # noon sun elevation (degrees)
        penalty=50.0,             # penalty weight for overlaps
    ):
        self.site_w, self.site_h = site_w, site_h
        self.pw, self.ph = panel_w, panel_h
        self.n = n_panels
        self.gap = gap
        self.obstacles = obstacles if obstacles is not None else []
        self.cell = cell
        self.penalty = penalty
        # ---- end of reconstructed part ----

        self.nx = int(round(site_w / cell))
        self.ny = int(round(site_h / cell))
        xs = (np.arange(self.nx) + 0.5) * cell
        ys = (np.arange(self.ny) + 0.5) * cell
        self.GX, self.GY = np.meshgrid(xs, ys, indexing="ij")  # shape (nx, ny)

        # Sun samples (northern hemisphere: sun travels E -> S -> W)
        az = np.linspace(95, 265, n_sun_samples)          # degrees from North
        frac = (az - 90.0) / 180.0
        elev = max_sun_elevation * np.sin(np.pi * frac)   # simple day arc
        self.sun_az = np.radians(az)
        self.sun_el = np.radians(np.clip(elev, 3.0, 90.0))

        self._build_energy_map()
        self._build_obstacle_mask()

        # Decision variable bounds: lower-left corner of each panel
        self.dim = 2 * self.n
        self.lb = np.tile([0.0, 0.0], self.n)
        self.ub = np.tile([site_w - panel_w, site_h - panel_h], self.n)

    def _shadowed(self, az, el):
        """Boolean grid: True where ground point is in the shadow of any obstacle."""
        # Unit horizontal vector pointing TOWARDS the sun (az measured from North, clockwise)
        dx, dy = np.sin(az), np.cos(az)
        tan_el = np.tan(el)
        shadow = np.zeros_like(self.GX, dtype=bool)

        for (ox, oy, ow, od, oh) in self.obstacles:
            # Ray-box slab test for the ray p + t*(dx, dy), t >= 0
            with np.errstate(divide="ignore", invalid="ignore"):
                if abs(dx) < 1e-12:
                    tx1 = np.where((self.GX >= ox) & (self.GX <= ox + ow), -np.inf, np.inf)
                    tx2 = np.where((self.GX >= ox) & (self.GX <= ox + ow), np.inf, -np.inf)
                else:
                    t1, t2 = (ox - self.GX) / dx, (ox + ow - self.GX) / dx
                    tx1, tx2 = np.minimum(t1, t2), np.maximum(t1, t2)
                if abs(dy) < 1e-12:
                    ty1 = np.where((self.GY >= oy) & (self.GY <= oy + od), -np.inf, np.inf)
                    ty2 = np.where((self.GY >= oy) & (self.GY <= oy + od), np.inf, -np.inf)
                else:
                    t1, t2 = (oy - self.GY) / dy, (oy + od - self.GY) / dy
                    ty1, ty2 = np.minimum(t1, t2), np.maximum(t1, t2)

            t_in = np.maximum(np.maximum(tx1, ty1), 0.0)
            t_out = np.minimum(tx2, ty2)
            hit = t_out > t_in
            # Ray height at entry point must be below obstacle top -> blocked
            blocked = hit & (t_in * tan_el <= oh)
            shadow |= blocked
        return shadow

    def _build_energy_map(self):
        energy = np.zeros_like(self.GX)
        for az, el in zip(self.sun_az, self.sun_el):
            lit = ~self._shadowed(az, el)
            energy += lit * np.sin(el)
        self.energy_map = energy * (self.cell ** 2)  # energy per cell
        # Summed-area table with a zero border for O(1) rectangle sums
        self.sat = np.zeros((self.nx + 1, self.ny + 1))
        self.sat[1:, 1:] = self.energy_map.cumsum(0).cumsum(1)

    def _build_obstacle_mask(self):
        mask = np.zeros_like(self.GX)
        for (ox, oy, ow, od, _) in self.obstacles:
            mask += ((self.GX >= ox) & (self.GX <= ox + ow) &
                     (self.GY >= oy) & (self.GY <= oy + od))
        mask = (mask > 0).astype(float) * (self.cell ** 2)  # area per cell
        self.obs_sat = np.zeros((self.nx + 1, self.ny + 1))
        self.obs_sat[1:, 1:] = mask.cumsum(0).cumsum(1)

    # -- helpers -------------------------------------------------------------
    def _rect_sum(self, sat, x, y):
        """Sum of a map over each panel footprint (vectorised), via integral image."""
        i0 = np.clip(np.round(x / self.cell).astype(int), 0, self.nx)
        j0 = np.clip(np.round(y / self.cell).astype(int), 0, self.ny)
        i1 = np.clip(np.round((x + self.pw) / self.cell).astype(int), 0, self.nx)
        j1 = np.clip(np.round((y + self.ph) / self.cell).astype(int), 0, self.ny)
        return sat[i1, j1] - sat[i0, j1] - sat[i1, j0] + sat[i0, j0]

    def decode(self, vec):
        v = np.asarray(vec).reshape(self.n, 2)
        return v[:, 0], v[:, 1]

    def pairwise_overlap(self, x, y):
        """Total overlap area between all panel pairs, using gap-inflated rectangles."""
        g = self.gap
        # Using symmetric inflation: overlap exists when |dx| < pw+g and |dy| < ph+g
        dx = np.abs(x[:, None] - x[None, :])
        dy = np.abs(y[:, None] - y[None, :])
        ox = np.clip(self.pw + g - dx, 0, None)
        oy = np.clip(self.ph + g - dy, 0, None)
        area = ox * oy
        np.fill_diagonal(area, 0.0)
        return area.sum() / 2.0

    # -- objective -----------------------------------------------------------
    def evaluate(self, vec):
        x, y = self.decode(vec)
        energy = self._rect_sum(self.sat, x, y).sum()
        overlap = self.pairwise_overlap(x, y)
        obs_overlap = self._rect_sum(self.obs_sat, x, y).sum()
        cost = -energy + self.penalty * (overlap + obs_overlap)
        return cost

    def report(self, vec):
        x, y = self.decode(vec)
        return {
            "energy": self._rect_sum(self.sat, x, y).sum(),
            "panel_overlap_m2": self.pairwise_overlap(x, y),
            "obstacle_overlap_m2": self._rect_sum(self.obs_sat, x, y).sum(),
        }


def grey_wolf_optimizer(fitness, lb, ub, n_wolves=40, max_iter=300, seed=None, verbose=True):
    rng = np.random.default_rng(seed)
    dim = len(lb)

    # Initialise pack uniformly inside the bounds
    X = lb + rng.random((n_wolves, dim)) * (ub - lb)
    f = np.array([fitness(w) for w in X])

    order = np.argsort(f)
    alpha, beta, delta = X[order[0]].copy(), X[order[1]].copy(), X[order[2]].copy()
    f_alpha, f_beta, f_delta = f[order[0]], f[order[1]], f[order[2]]

    history = [f_alpha]
    for t in range(max_iter):
        a = 2.0 * (1.0 - t / max_iter)  # linearly 2 -> 0
        for i in range(n_wolves):
            X_new = np.zeros(dim)
            for leader in (alpha, beta, delta):
                r1, r2 = rng.random(dim), rng.random(dim)
                A = 2.0 * a * r1 - a
                C = 2.0 * r2
                D = np.abs(C * leader - X[i])
                X_new += leader - A * D
            X[i] = np.clip(X_new / 3.0, lb, ub)
            fi = fitness(X[i])
            f[i] = fi

            # Update the three leaders
            if fi < f_alpha:
                delta, f_delta = beta.copy(), f_beta
                beta, f_beta = alpha.copy(), f_alpha
                alpha, f_alpha = X[i].copy(), fi
            elif fi < f_beta:
                delta, f_delta = beta.copy(), f_beta
                beta, f_beta = X[i].copy(), fi
            elif fi < f_delta:
                delta, f_delta = X[i].copy(), fi

        history.append(f_alpha)
        if verbose and (t % 25 == 0 or t == max_iter - 1):
            print(f"Iter {t + 1:4d}/{max_iter}  best cost = {f_alpha:10.4f}")

    return alpha, f_alpha, np.array(history)


def plot_solution(problem, best_vec, history, save_path="gwo_solar_layout.png", show=True):
    fig, axes = plt.subplots(1, 2, figsize=(15, 6), gridspec_kw={"width_ratios": [2, 1]})

    # Layout over energy heat-map
    ax = axes[0]
    im = ax.imshow(
        problem.energy_map.T, origin="lower", cmap="YlOrRd",
        extent=[0, problem.site_w, 0, problem.site_h], aspect="equal",
    )
    plt.colorbar(im, ax=ax, label="Energy per grid cell (relative)")

    for (ox, oy, ow, od, oh) in problem.obstacles:
        ax.add_patch(Rectangle((ox, oy), ow, od, facecolor="dimgray", edgecolor="black", lw=1.5))
        ax.text(ox + ow / 2, oy + od / 2, f"{oh:.0f} m", color="white",
                ha="center", va="center", fontsize=8)

    x, y = problem.decode(best_vec)
    for k, (xi, yi) in enumerate(zip(x, y)):
        ax.add_patch(Rectangle((xi, yi), problem.pw, problem.ph,
                               facecolor="royalblue", edgecolor="white", lw=1.2, alpha=0.9))
        ax.text(xi + problem.pw / 2, yi + problem.ph / 2, str(k + 1),
                color="white", ha="center", va="center", fontsize=8)

    ax.set_xlim(0, problem.site_w)
    ax.set_ylim(0, problem.site_h)
    ax.set_xlabel("x (m) — West → East")
    ax.set_ylabel("y (m) — South → North")
    ax.set_title("GWO-optimised solar panel layout (blue) over annual shading map")

    # Convergence
    axes[1].plot(-history, lw=2)
    axes[1].set_xlabel("Iteration")
    axes[1].set_ylabel("Best (energy - penalties)")
    axes[1].set_title("GWO convergence")
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    print(f"Figure saved to {save_path}")
    if show:
        plt.show()


if __name__ == "__main__":
    problem = SolarPlacementProblem(
        site_w=30.0,
        site_h=20.0,
        panel_w=1.7,
        panel_h=1.0,
        n_panels=12,
        gap=0.15,
        obstacles=[
            (8.0, 8.0, 2.0, 2.0, 4.0),     # x, y, width, depth, height
            (22.0, 12.0, 3.0, 3.0, 6.0),
        ],
    )

    best_vec, best_cost, history = grey_wolf_optimizer(
        fitness=problem.evaluate,
        lb=problem.lb,
        ub=problem.ub,
        n_wolves=40,
        max_iter=300,
        seed=42,
    )

    info = problem.report(best_vec)
    print("\n=== Result ===")
    print(f"Best cost               : {best_cost:.4f}")
    print(f"Total energy (relative) : {info['energy']:.4f}")
    print(f"Panel-panel overlap (m²) : {info['panel_overlap_m2']:.4f}")
    print(f"Panel-obstacle overlap  : {info['obstacle_overlap_m2']:.4f}")

    xs, ys = problem.decode(best_vec)
    print("\nPanel lower-left corners (x, y) in metres:")
    for k, (xi, yi) in enumerate(zip(xs, ys), 1):
        print(f"  Panel {k:2d}: ({xi:6.2f}, {yi:6.2f})")

    plot_solution(problem, best_vec, history, show=False)
