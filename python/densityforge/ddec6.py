"""DDEC6 charge partitioning with every shell average taken on the atom's own spheres.

Equation numbers refer to Manz & Gabaldon Limas, RSC Adv. 2016, 6, 47771.
"""
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from .radial import cap_decay, cap_deficit, floor_decay, interp_log, safe_log
from .reference import ion_density, outside_scale

KAPPA_TRIGGER = 1e-5   # electrons, Part 1 step 4
KAPPA_NO_OVERLAP = 1e-7  # electrons, text below Eq. 95
MAX_CYCLES = 500
# Upper limit counted as inactive below this many electrons (compat mode only).  Chargemol
# tests 1e-10, which is below the quadrature error; 1e-5 is DDEC6's own charge tolerance.
COMPAT_DEFICIT = 1e-5


class Params(NamedTuple):
    localized_fraction: float = 2.0 / 3.0   # Eq. 49
    localizing_power: float = 4.0           # Eq. 55
    spherical_weight: float = 1.0 / 5.0     # Eq. 73
    diffuse_exponent: float = 1.75          # Eq. 81, 1/bohr
    contracted_exponent: float = 2.5        # Eq. 86, 1/bohr


DEFAULT = Params()


class Result(NamedTuple):
    charges: jnp.ndarray
    hirshfeld: jnp.ndarray
    qref1: jnp.ndarray
    qref2: jnp.ndarray
    log_weight: jnp.ndarray       # log w_A at the radial nodes, final cycle
    radial_density: jnp.ndarray   # <rho_A>, final cycle
    normalization: jnp.ndarray    # target / integrated valence population, final cycle


class _Stats(NamedTuple):
    rho_a: jnp.ndarray     # <p rho>
    p_rho_a: jnp.ndarray   # <p^2 rho>
    p: jnp.ndarray         # <p>
    root_w: jnp.ndarray    # <sqrt W>
    inv_root_w: jnp.ndarray  # <1/sqrt W>


def noble_gas_core(Z):
    Z = np.asarray(Z)
    core = np.zeros(Z.shape)
    for n in (2, 10, 18, 36, 54, 86):
        core = np.where(Z > n, n, core)
    return core


def _sphere_stats(log_w, R, rho, grid):
    """Averages over each atom's spheres for weights given at the radial nodes."""
    n_atoms = R.shape[0]
    index = jnp.arange(n_atoms)

    @jax.checkpoint
    def one(b):
        points = R[b] + grid.r[:, None, None] * grid.omega
        own = jnp.broadcast_to(log_w[b][:, None], points.shape[:2])

        def contribution(a):
            delta = points - R[a]
            d2 = jnp.sum(delta * delta, axis=-1)
            # The atom's own distance is a node, and sqrt has no derivative at 0.
            d = jnp.sqrt(jnp.where(a == b, 1.0, jnp.maximum(d2, 1e-24)))
            return jnp.where(a == b, own, interp_log(log_w[a], d, grid.rcut))

        log_total = jax.scipy.special.logsumexp(jax.vmap(contribution)(index), axis=0)
        p = jnp.exp(own - log_total)
        rho_a = p * rho[b]
        root = jnp.exp(0.5 * log_total)
        return _Stats(*(field @ grid.w_ang for field in
                        (rho_a, p * rho_a, p, root, jnp.exp(-0.5 * log_total))))

    return jax.lax.map(one, index)


class _Setup(NamedTuple):
    R: jnp.ndarray
    rho: jnp.ndarray
    Z: jnp.ndarray
    core: jnp.ndarray
    n_valence: jnp.ndarray


def _charges(stats, s, grid):
    valence = stats.rho_a @ grid.w_rad - s.core
    normalization = s.n_valence / jnp.sum(valence)
    valence = valence * normalization
    return s.Z - s.core - valence, valence, normalization


def _reference_log(table, s, q):
    return safe_log(ion_density(table, q)) + jnp.log(outside_scale(table, s.Z, q))[:, None]


def _interval_integral(h, r):
    """Trapezoidal integral of h(r) from the previous node; zero at the first node.

    Using h at one end of the interval instead makes stages 4-7 converge only
    linearly with the radial spacing.
    """
    inner = 0.5 * (h[..., 1:] + h[..., :-1]) * jnp.diff(r)
    return jnp.concatenate([jnp.zeros_like(h[..., :1]), inner], axis=-1)


def _stages_1_to_3(s, table, grid, params):
    q = jnp.zeros(s.Z.shape)
    history = []
    for _ in range(2):
        log_ref = _reference_log(table, s, q)
        stock, _, _ = _charges(_sphere_stats(log_ref, s.R, s.rho, grid), s, grid)
        local, _, _ = _charges(
            _sphere_stats(params.localizing_power * log_ref, s.R, s.rho, grid), s, grid)
        q = params.localized_fraction * local + (1 - params.localized_fraction) * stock
        history.append((stock, q))

    # Conditioned reference ions (Eqs. 40, 59-64).
    y = _sphere_stats(_reference_log(table, s, q), s.R, s.rho, grid).rho_a
    y = y * ((s.Z - q) / (y @ grid.w_rad))[:, None]
    conditioned = jax.vmap(cap_decay, (0, None, None))(y, jnp.ones_like(grid.r), grid.w_rad)
    log_w = safe_log(conditioned)

    # tau and the decay bounds between neighbouring nodes (Eqs. 66, 81, 86).
    stats = _sphere_stats(log_w, s.R, s.rho, grid)
    tau = conditioned * stats.inv_root_w / stats.root_w
    buried = jnp.maximum(1.0 - tau**2, 1e-12)
    upper = jnp.exp(-_interval_integral(params.diffuse_exponent * buried, grid.r))
    lower = jnp.exp(-_interval_integral(params.contracted_exponent / buried, grid.r))
    return history, log_w, upper, lower


def _tail_update(stats, upper, lower, grid, params, chargemol_compat):
    """New weights from the weighted spherical average (Eqs. 73, 78-92).

    Chargemol 3.5 leaves out the lower limit (Eqs. 85-92) for every atom whose
    upper limit is inactive.  That switch makes charges jump with geometry, so it
    is only reproduced on request.
    """
    c = params.spherical_weight
    wavg = ((stats.rho_a * (1 + c * stats.p) - stats.p_rho_a)
            / (1 - (1 - c) * stats.p))
    capped = jax.vmap(cap_decay, (0, 0, None))(wavg, upper, grid.w_rad)
    raised = jax.vmap(floor_decay, (0, 0, None))(capped, lower, grid.w_rad)
    if chargemol_compat:
        deficit = jax.vmap(cap_deficit, (0, 0, None))(wavg, upper, grid.w_rad)
        raised = jnp.where((deficit < COMPAT_DEFICIT)[:, None], capped, raised)
    return safe_log(raised)


def _kappa_update(kappa, valence, stats, grid):
    u = (stats.rho_a - stats.p_rho_a) @ grid.w_rad                       # Eq. 77
    overlapping = u >= KAPPA_NO_OVERLAP
    step = valence / jnp.where(overlapping, u, 1.0)
    return jnp.where(overlapping, jnp.maximum(0.0, kappa - step), 0.0)   # Eq. 93


_start = jax.jit(_stages_1_to_3)


@jax.jit
def _cycle_stats(log_w, s, grid):
    stats = _sphere_stats(log_w, s.R, s.rho, grid)
    return stats, *_charges(stats, s, grid)


_tail_update_jit = jax.jit(_tail_update, static_argnames="chargemol_compat")


def _setup(Z, R, rho, n_electrons, core):
    core = noble_gas_core(Z) if core is None else core
    core = jnp.asarray(core, float)
    return _Setup(jnp.asarray(R), jnp.asarray(rho), jnp.asarray(Z, float), core,
                  n_electrons - jnp.sum(core))


def find_schedule(Z, R, rho, grid, table, n_electrons, params=DEFAULT, core=None,
                  chargemol_compat=False):
    """Run DDEC6 and record which cycles were kappa updates (True)."""
    s = _setup(Z, R, rho, n_electrons, core)
    history, base, upper, lower = _start(s, table, grid, params)
    kappa = jnp.zeros(s.Z.shape)
    schedule, completed, updating = [], 3, False
    old_charges, old_change = history[1][0], 0.0
    for cycle in range(4, MAX_CYCLES + 1):
        log_w = base + kappa[:, None]
        stats, charges, valence, normalization = _cycle_stats(log_w, s, grid)
        change = float(jnp.max(jnp.abs(charges - old_charges)))
        if cycle > 4:
            updating = updating or bool(jnp.any(valence < -KAPPA_TRIGGER))
            if updating and max(change, old_change) < KAPPA_TRIGGER:
                updating, kappa = False, jnp.zeros_like(kappa)
        schedule.append(updating)
        if updating:
            kappa = _kappa_update(kappa, valence, stats, grid)
        else:
            completed += 1
            if completed == 7:
                result = Result(charges, history[0][0], history[0][1], history[1][1],
                                log_w, stats.rho_a, normalization)
                return result, tuple(schedule)
            base = _tail_update_jit(stats, upper, lower, grid, params,
                                    chargemol_compat=chargemol_compat)
            kappa = jnp.zeros_like(kappa)
        old_charges, old_change = charges, change
    raise RuntimeError(f"DDEC6 did not finish within {MAX_CYCLES} charge cycles")


def partition(Z, R, rho, grid, table, n_electrons, params=DEFAULT, schedule=None, core=None,
              chargemol_compat=False):
    """DDEC6 charges.  With `schedule` fixed the function is jax-differentiable."""
    if schedule is None:
        return find_schedule(Z, R, rho, grid, table, n_electrons, params, core,
                             chargemol_compat)[0]
    s = _setup(Z, R, rho, n_electrons, core)
    history, base, upper, lower = _stages_1_to_3(s, table, grid, params)
    kappa = jnp.zeros(s.Z.shape)
    for is_kappa in schedule:
        log_w = base + kappa[:, None]
        stats = _sphere_stats(log_w, s.R, s.rho, grid)
        charges, valence, normalization = _charges(stats, s, grid)
        if is_kappa:
            kappa = _kappa_update(kappa, valence, stats, grid)
        else:
            final = Result(charges, history[0][0], history[0][1], history[1][1],
                           log_w, stats.rho_a, normalization)
            base = _tail_update(stats, upper, lower, grid, params, chargemol_compat)
            kappa = jnp.zeros_like(kappa)
    return final
