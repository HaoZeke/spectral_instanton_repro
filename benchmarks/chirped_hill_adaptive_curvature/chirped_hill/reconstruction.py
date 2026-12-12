"""Adaptive local 5-point dyadic curvature reconstruction with entrywise Gershgorin-Loewner bounds."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .oracle import NodalCurvatureEvaluator, NodalCurvatureSample, RefusalError, RefusalReason

_OMEGA5_MAX = 0.03628873593112708


def _gershgorin_loewner_diag(bound_mat: np.ndarray) -> np.ndarray:
    """For symmetric |E_{ab}| <= B_{ab}, diag_a(sum_b B_{ab}) >= +-E in the Loewner PSD cone."""
    b_sym = 0.5 * (bound_mat + np.swapaxes(bound_mat, -1, -2))
    row_sums = np.sum(b_sym, axis=-1)
    d = b_sym.shape[-1]
    out = np.zeros_like(b_sym)
    idx = np.arange(d)
    out[..., idx, idx] = row_sums
    return out


@dataclass
class DyadicPanel:
    a: float
    b: float
    samples: tuple[NodalCurvatureSample, ...]
    depth: int = 0
    stagnant_jump_steps: int = 0
    parent_max_subjump: float = 0.0
    mono_coeffs: np.ndarray = field(init=False, repr=False)
    cheb_abs_entry: np.ndarray = field(init=False, repr=False)  # (5, d, d)
    subjump_entry: np.ndarray = field(init=False, repr=False)  # (4, d, d)
    kink_mask: np.ndarray = field(init=False, repr=False)  # (d, d) symmetric bool
    is_kink: bool = False
    max_subjump: float = field(init=False)
    max_secant_slope: float = field(init=False)
    smooth_err_entry: np.ndarray = field(init=False, repr=False)  # (d, d)
    inherited_smooth_entry: np.ndarray = field(init=False, repr=False)  # (d, d)
    slope_jump_entry: np.ndarray = field(init=False, repr=False)  # (d, d)
    adj_lip_entry: np.ndarray = field(init=False, repr=False)  # (d, d)

    def __post_init__(self) -> None:
        h_vals = [0.5 * (s.hessian + s.hessian.T) for s in self.samples]
        d = h_vals[0].shape[0]
        h0, h1, h2, h3, h4 = h_vals
        a0 = h2
        a1 = (-(h4 - h0) + 8.0 * (h3 - h1)) / 6.0
        a2 = (-(h0 + h4) + 16.0 * (h1 + h3) - 30.0 * h2) / 6.0
        a3 = (2.0 * (h4 - h0) - 4.0 * (h3 - h1)) / 3.0
        a4 = (2.0 * (h0 + h4) - 8.0 * (h1 + h3) + 12.0 * h2) / 3.0
        self.mono_coeffs = np.stack([a0, a1, a2, a3, a4], axis=0)

        c0 = a0 + 0.5 * a2 + 0.375 * a4
        c1 = a1 + 0.75 * a3
        c2 = 0.5 * a2 + 0.5 * a4
        c3 = 0.25 * a3
        c4 = 0.125 * a4
        self.cheb_abs_entry = np.abs(np.stack([c0, c1, c2, c3, c4], axis=0))

        sub_h = 0.25 * (self.b - self.a)
        self.subjump_entry = np.stack([np.abs(h_vals[j + 1] - h_vals[j]) for j in range(4)], axis=0)
        jumps = [float(np.linalg.norm(h_vals[j + 1] - h_vals[j], ord=2)) for j in range(4)]
        self.max_subjump = float(max(jumps))
        self.max_secant_slope = self.max_subjump / sub_h

        fd_floor = max(s.fd_error_bound for s in self.samples)
        e_low = self.cheb_abs_entry[1] + self.cheb_abs_entry[2]
        e_high = self.cheb_abs_entry[3] + self.cheb_abs_entry[4]

        # Symmetric entrywise kink classification: smooth coordinates remain quartic O(h^5)
        # even when an orthogonal mode exhibits a sharp localized kink on the same panel!
        self.kink_mask = (e_high > 25.0 * fd_floor) & (e_high > 0.30 * np.maximum(e_low, fd_floor))
        self.kink_mask = self.kink_mask | self.kink_mask.T
        self.is_kink = bool(np.any(self.kink_mask))

        denom_low = np.maximum(e_low, 10.0 * fd_floor)
        r_two_step = np.where(e_low > 10.0 * fd_floor, e_high / denom_low, 0.0)
        r_sym = 0.5 * (r_two_step + r_two_step.T)
        # Calibrated against Chebyshev-Bessel decay C_r ~ a^r / (2^{r-1} r!): C_3/C_1 = a^2/24, C_4/C_2 = a^2/48,
        # C_5 = (a/10) C_4 = (a^2/80) C_3, max|T_5 - P_4[T_5]| = 16 * _OMEGA5_MAX = 0.5806, with 3x safety factor.
        a_est = np.clip(np.sqrt(36.0 * r_sym), 0.02, 4.5)
        self.smooth_err_entry = 1.75 * (0.10 * a_est * self.cheb_abs_entry[4] + 0.0125 * (a_est**2) * self.cheb_abs_entry[3])
        self.inherited_smooth_entry = np.zeros((d, d), dtype=np.float64)
        self.slope_jump_entry = np.zeros((d, d), dtype=np.float64)
        self.adj_lip_entry = np.zeros((d, d), dtype=np.float64)

    @property
    def width(self) -> float:
        return self.b - self.a

    @property
    def fd_bound(self) -> float:
        return float(max(s.fd_error_bound for s in self.samples))

    def boundary_derivative_phys(self, side: int) -> np.ndarray:
        _, a1, a2, a3, a4 = self.mono_coeffs
        if side < 0:
            d_xi = a1 - 2.0 * a2 + 3.0 * a3 - 4.0 * a4
        else:
            d_xi = a1 + 2.0 * a2 + 3.0 * a3 + 4.0 * a4
        return (2.0 / self.width) * d_xi

    def evaluate(self, u: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return reconstructed H_hat(u) [(M, d, d)] and Loewner PSD majorant E_maj(u) [(M, d, d)]."""
        u_arr = np.asarray(u, dtype=np.float64)
        xi = np.clip(2.0 * (u_arr - self.a) / self.width - 1.0, -1.0, 1.0)
        d = self.samples[0].hessian.shape[0]
        m = u_arr.shape[0]
        eye_d = np.eye(d, dtype=np.float64)

        a0, a1, a2, a3, a4 = self.mono_coeffs
        h_poly = (
            a0[None, :, :]
            + xi[:, None, None]
            * (
                a1[None, :, :]
                + xi[:, None, None]
                * (a2[None, :, :] + xi[:, None, None] * (a3[None, :, :] + xi[:, None, None] * a4[None, :, :]))
            )
        )
        omega = np.abs(xi * (xi * xi - 0.25) * (xi * xi - 1.0)) / _OMEGA5_MAX
        amp_smooth = np.maximum.reduce(
            [self.smooth_err_entry, self.inherited_smooth_entry, self.slope_jump_entry]
        )
        b_smooth = omega[:, None, None] * amp_smooth[None, :, :]

        if not self.is_kink:
            e_maj = _gershgorin_loewner_diag(b_smooth) + self.fd_bound * eye_d[None, :, :]
            return 0.5 * (h_poly + np.swapaxes(h_poly, 1, 2)), e_maj

        pos = 2.0 * (xi + 1.0)
        idx = np.clip(np.floor(pos).astype(int), 0, 3)
        t = np.clip(pos - idx, 0.0, 1.0)
        h_stack = np.stack([s.hessian for s in self.samples], axis=0)
        h_lin = (1.0 - t[:, None, None]) * h_stack[idx] + t[:, None, None] * h_stack[idx + 1]
        if h_lin.shape != (m, d, d):
            h_lin = h_lin.reshape(m, d, d)

        sub_h = 0.25 * self.width
        max_j_entry = np.max(self.subjump_entry, axis=0) / sub_h
        lip_entry = 1.5 * np.maximum(max_j_entry, self.adj_lip_entry)
        b_kink = (2.0 * t * (1.0 - t) * sub_h)[:, None, None] * lip_entry[None, :, :]

        mask3 = self.kink_mask[None, :, :]
        h_hat = np.where(mask3, h_lin, h_poly)
        b_entry = np.where(mask3, b_kink, b_smooth)
        e_maj = _gershgorin_loewner_diag(b_entry) + self.fd_bound * eye_d[None, :, :]
        return 0.5 * (h_hat + np.swapaxes(h_hat, 1, 2)), e_maj


class AdaptiveLocalReconstructor:
    """Maintains a nested dyadic partition of [0, u_max] with zero orphaned curvature calls."""

    def __init__(
        self,
        evaluator: NodalCurvatureEvaluator,
        u_max: float,
        domain: str = "half_period",
        initial_panels: int = 2,
        min_panel_width: float = 1.0e-7,
    ):
        self.evaluator = evaluator
        self.u_max = float(u_max)
        self.domain = domain
        self.min_panel_width = float(min_panel_width)
        self.panels: list[DyadicPanel] = []

        edges = np.linspace(0.0, self.u_max, initial_panels + 1)
        for p_idx in range(initial_panels):
            self.panels.append(self._make_panel(float(edges[p_idx]), float(edges[p_idx + 1]), depth=0))
        self._update_cross_panel_couplings()

    def _make_panel(
        self,
        a: float,
        b: float,
        depth: int,
        parent: DyadicPanel | None = None,
    ) -> DyadicPanel:
        nodes = np.linspace(a, b, 5)
        samples = tuple(self.evaluator.evaluate(float(u)) for u in nodes)
        panel = DyadicPanel(a=a, b=b, samples=samples, depth=depth)

        if parent is not None:
            panel.parent_max_subjump = parent.max_subjump
            u_interior = np.array([panel.samples[1].u, panel.samples[3].u], dtype=np.float64)
            h_pred_parent, _ = parent.evaluate(u_interior)
            err_entry_parent = np.maximum(
                np.abs(panel.samples[1].hessian - h_pred_parent[0]),
                np.abs(panel.samples[3].hessian - h_pred_parent[1]),
            )
            err_entry_parent = 0.5 * (err_entry_parent + err_entry_parent.T)
            panel.inherited_smooth_entry = np.where(
                parent.kink_mask, 0.15 * err_entry_parent, err_entry_parent / 24.0
            )

            global_scale = max(
                1.0,
                max(float(np.linalg.norm(s.hessian, ord=2)) for s in samples),
            )
            significant_jump = panel.max_subjump > max(1.0e-3, 0.025 * global_scale, 50.0 * panel.fd_bound)
            if significant_jump and parent.max_subjump > 0.0 and panel.max_subjump > 0.88 * parent.max_subjump:
                panel.stagnant_jump_steps = parent.stagnant_jump_steps + 1
            else:
                panel.stagnant_jump_steps = 0

            if panel.depth >= 7 and panel.stagnant_jump_steps >= 5:
                raise RefusalError(
                    RefusalReason.DISCONTINUOUS_CURVATURE_JUMP,
                    (
                        f"Curvature jump {panel.max_subjump:.3e} on [{a:.6f}, {b:.6f}] failed to decay over "
                        f"{panel.stagnant_jump_steps} consecutive bisections; violates C^0 regularity assumption."
                    ),
                    diagnostics={
                        "interval": (a, b),
                        "max_subjump": panel.max_subjump,
                        "parent_max_subjump": parent.max_subjump,
                        "depth": panel.depth,
                    },
                )
        return panel

    def _update_cross_panel_couplings(self) -> None:
        n_p = len(self.panels)
        if n_p == 0:
            return

        for idx, panel in enumerate(self.panels):
            w4 = panel.width**4
            if idx > 0:
                left_p = self.panels[idx - 1]
                d_left = np.abs(panel.boundary_derivative_phys(-1) - left_p.boundary_derivative_phys(+1)) * (
                    w4 / (w4 + left_p.width**4)
                )
                adj_l = left_p.subjump_entry[3] / (0.25 * left_p.width)
            elif self.domain == "half_period":
                d_left = np.abs(panel.boundary_derivative_phys(-1))
                adj_l = panel.subjump_entry[0] / (0.25 * panel.width)
            else:
                left_p = self.panels[-1]
                d_left = np.abs(panel.boundary_derivative_phys(-1) - left_p.boundary_derivative_phys(+1)) * (
                    w4 / (w4 + left_p.width**4)
                )
                adj_l = left_p.subjump_entry[3] / (0.25 * left_p.width)

            if idx < n_p - 1:
                right_p = self.panels[idx + 1]
                d_right = np.abs(panel.boundary_derivative_phys(+1) - right_p.boundary_derivative_phys(-1)) * (
                    w4 / (w4 + right_p.width**4)
                )
                adj_r = right_p.subjump_entry[0] / (0.25 * right_p.width)
            elif self.domain == "half_period":
                d_right = np.abs(panel.boundary_derivative_phys(+1))
                adj_r = panel.subjump_entry[3] / (0.25 * panel.width)
            else:
                right_p = self.panels[0]
                d_right = np.abs(panel.boundary_derivative_phys(+1) - right_p.boundary_derivative_phys(-1)) * (
                    w4 / (w4 + right_p.width**4)
                )
                adj_r = right_p.subjump_entry[0] / (0.25 * right_p.width)

            s_entry = 0.012 * panel.width * np.maximum(d_left, d_right)
            panel.slope_jump_entry = 0.5 * (s_entry + s_entry.T)
            a_entry = np.maximum(adj_l, adj_r)
            panel.adj_lip_entry = 0.5 * (a_entry + a_entry.T)

    def bisect_panel(self, index: int) -> bool:
        panel = self.panels[index]
        if 0.5 * panel.width < self.min_panel_width:
            return False
        mid = 0.5 * (panel.a + panel.b)
        left_child = self._make_panel(panel.a, mid, depth=panel.depth + 1, parent=panel)
        right_child = self._make_panel(mid, panel.b, depth=panel.depth + 1, parent=panel)
        self.panels[index : index + 1] = [left_child, right_child]
        self._update_cross_panel_couplings()
        return True

    def evaluate_grid(self, u_grid: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        u_arr = np.asarray(u_grid, dtype=np.float64)
        edges = np.array([p.a for p in self.panels] + [self.panels[-1].b], dtype=np.float64)
        panel_ids = np.clip(np.searchsorted(edges, u_arr, side="right") - 1, 0, len(self.panels) - 1)
        d = self.panels[0].samples[0].hessian.shape[0]
        h_out = np.empty((u_arr.shape[0], d, d), dtype=np.float64)
        emaj_out = np.empty((u_arr.shape[0], d, d), dtype=np.float64)
        for p_idx, panel in enumerate(self.panels):
            mask = panel_ids == p_idx
            if np.any(mask):
                h_p, e_p = panel.evaluate(u_arr[mask])
                h_out[mask] = h_p
                emaj_out[mask] = e_p
        return h_out, emaj_out
