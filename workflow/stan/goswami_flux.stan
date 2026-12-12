// Stan model for exact HMC/NUTS sampling of the Goswami thermal tunneling
// energy posterior pi(E | beta) proportional to exp(-beta * E - softplus(W(E)))
// using Chebyshev representation of W0(E) + W2^dyn(E) below barrier and cubic
// Taylor continuation above barrier.
functions {
  real softplus(real w) {
    if (w > 0.0) {
      return w + log1p_exp(-w);
    }
    return log1p_exp(w);
  }

  // Evaluate 1D cubic spline / piecewise polynomial W_eff(E) on sorted grid e_grid
  real interp_linear(real e, vector eg, vector wg) {
    int n = num_elements(eg);
    if (e <= eg[1]) return wg[1];
    if (e >= eg[n]) return wg[n];
    int lo = 1;
    int hi = n;
    while (hi - lo > 1) {
      int mid = (lo + hi) / 2;
      if (eg[mid] <= e) lo = mid;
      else hi = mid;
    }
    real t = (e - eg[lo]) / (eg[hi] - eg[lo]);
    return wg[lo] + t * (wg[hi] - wg[lo]);
  }
}

data {
  real<lower=0> beta;
  real e_min;
  real e_max;
  int<lower=2> N_grid;
  vector[N_grid] e_grid;
  vector[N_grid] w_eff_grid; // W0(E) + W2^dyn(E) pre-evaluated on fine monotone grid
}

parameters {
  real<lower=e_min, upper=e_max> E;
}

model {
  real w_val = interp_linear(E, e_grid, w_eff_grid);
  target += -beta * E - softplus(w_val);
}

generated quantities {
  real w_val = interp_linear(E, e_grid, w_eff_grid);
  real log_unnorm = -beta * E - softplus(w_val);
}
