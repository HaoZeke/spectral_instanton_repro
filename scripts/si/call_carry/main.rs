//! Call counts of the compiled solver on H + CH4 with its optional call-saving
//! switches, at the release ln kappa target.
//!
//! Usage: call_switches LIBCBE SADDLE TEMPS SWITCHES
//!   TEMPS     comma-separated kelvin (300 and 150 carry a reference)
//!   SWITCHES  comma-separated; each names the switches turned on:
//!             `t` none, `i` Hill interpolation, `r` root predictor,
//!             `s` secant orbit Jacobian, `c` chord Hessian carry
//!
//! The solver source is not modified: the driver only calls its public
//! `set_hill_interpolation`, `set_root_predictor`, `set_orbit_secant_jacobian`
//! and `set_chord_hessian_carry` before `cbe_ln_kappa`.

use std::path::Path;
use std::time::Instant;

use spectral_instanton::{
    cbe_ln_kappa, set_chord_hessian_carry, set_hill_interpolation, set_orbit_secant_jacobian,
    set_root_predictor, CbePes, Pes, KB_DEFAULT,
};

/// Boltzmann constant of the bead references, in hartree per kelvin.
const KB_REFERENCE: f64 = 3.1668152e-06;

/// 16384-bead jet-Hessian references at the reference inverse temperature.
fn reference(temperature: f64) -> f64 {
    if temperature == 300.0 {
        2.2734060879806015
    } else if temperature == 150.0 {
        11.450226201786528
    } else {
        f64::NAN
    }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    assert_eq!(args.len(), 4, "LIBCBE SADDLE TEMPS SWITCHES");
    let bytes = std::fs::read(&args[1]).expect("read saddle");
    assert_eq!(bytes.len() % 8, 0, "saddle is not whole f64 words");
    let x_ts: Vec<f64> = bytes
        .chunks_exact(8)
        .map(|word| f64::from_le_bytes(word.try_into().expect("f64 word")))
        .collect();
    let mut pes = CbePes::open(Path::new(&args[0])).expect("libcbe");
    let e_ts = pes.evaluate(&x_ts, 1, x_ts.len(), 0).energy[0];
    let temps: Vec<f64> = args[2]
        .split(',')
        .map(|t| t.parse().expect("temperature"))
        .collect();
    let kb_ratio = KB_REFERENCE / KB_DEFAULT;
    for switch in args[3].split(',') {
        let interp = switch.contains('i');
        let root = switch.contains('r');
        let secant = switch.contains('s');
        let carry = switch.contains('c');
        set_hill_interpolation(interp);
        set_root_predictor(root);
        set_orbit_secant_jacobian(secant);
        set_chord_hessian_carry(carry);
        for &t in &temps {
            let start = Instant::now();
            let got = cbe_ln_kappa(&mut pes, &x_ts, e_ts, t * kb_ratio);
            let wall = start.elapsed().as_secs_f64();
            match got {
                Ok(row) => println!(
                    "CALL_SWITCHES interp={interp} root={root} secant={secant} carry={carry} T={t} k={} ln_kappa={:.12} gap={:+.3e} bar={:.2e} forces={} hvps={} equivalents={} wall={wall:.3}",
                    row.k_count,
                    row.log_kappa,
                    row.log_kappa - reference(t),
                    row.bar,
                    row.forces,
                    row.hvps,
                    row.forces + 2 * row.hvps,
                ),
                Err(error) => {
                    println!(
                        "CALL_SWITCHES interp={interp} root={root} secant={secant} carry={carry} T={t} error={error}"
                    )
                }
            }
        }
    }
}
