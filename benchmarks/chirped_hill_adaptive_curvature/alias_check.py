"""An analytic curvature perturbation invisible to the initial samples."""
import numpy as np
from chirped_hill.oracle import EnergyGradientOracle
from chirped_hill.solver import AdaptiveCertifiedHillSolver, HillConfig, gelfand_yaglom_reference
from chirped_hill.time_mapping import TimeMapping

beta = 6.5
spacing = beta / 16.0
amplitude = 0.1
omega = 2.7
omega_ref = 1.4
h_ref = np.eye(2)*omega_ref**2
k = omega**2

def eg(xy):
    x, y = xy
    bump = amplitude * np.sin(np.pi * x / spacing)**2
    d_bump = amplitude * np.pi / spacing * np.sin(2 * np.pi * x / spacing)
    return (k*x*x + (k+bump)*y*y)/2, np.array([k*x + 0.5*d_bump*y*y, (k+bump)*y])

def exact_h(tau):
    return np.diag([k, k + amplitude * np.sin(np.pi*tau/spacing)**2])

cfg = HillConfig(mode='full_bounce', n_modes=64, ln_det_tol=1e-4,
                 expected_negative_modes=0, cosine_zero_modes=0, sine_zero_modes=0,
                 max_nodal_evals=25, initial_panels=2)
mapping = TimeMapping.uniform(beta=beta, domain='half_period')
result = AdaptiveCertifiedHillSolver(cfg).solve(EnergyGradientOracle(eg,2),lambda tau: np.array([tau,0.0]),mapping,h_ref)
true = gelfand_yaglom_reference(exact_h,beta=beta,h_ref=h_ref,mode='full_bounce',cosine_zero_modes=0,sine_zero_modes=0)
truth = float(true['ln_abs_det_ratio'])
base = 4*(np.log(np.sinh(beta*omega/2))-np.log(np.sinh(beta*omega_ref/2)))
trace = (0.5/omega/np.tanh(beta*omega/2)) * amplitude*beta/2
lower = base + np.log1p(trace)
error = abs(result.ln_abs_det_ratio - truth)
print(f'initial nodal count {result.nodal_curvatures_evaluated}; oracle force calls {result.force_evaluations}')
print(f'claimed certified={result.certified} log det={result.ln_abs_det_ratio:.12g}; bound={result.error_bound:.12g}')
print(f'analytic lower bound = {lower:.12g}; independent log det={truth:.12g}; deviation={error:.12g}')
assert result.certified and truth>=lower and error>result.error_bound
print('Alias counterexample: the sampled cone estimate is not an unconditional enclosure.')
