"""Exact-rational laboratory for policy optimization in finite-horizon MDPs.

Implements, with ``fractions.Fraction`` arithmetic wherever the inputs are
rational, the objects of Hu, Yu & Xia, "Policy Optimization in Finite-Horizon
Markov Decision Processes" (arXiv:2612.26733, submitted 16 Dec 2026):

* backward dynamic programming (the classical oracle),
* simultaneous (stage-parallel) policy iteration, Algorithm 1 of the paper,
* projected policy gradient (PPG) under the direct parameterization with the
  exact gradient  dJ/dpi_t(a|s) = rho_t(s) Q_t(s, a)  (eq. (3)),
* the performance-difference identity (Lemma 1, eq. (1)),
* the improvement bound of Lemma 3 (eq. (5)) and the one-step bound of
  Theorem 4 (eq. (6)), the finite-iteration bounds of Theorems 6 and 7,
* a Markov-modulated inventory MDP in the style of Section 5 of the paper.

Only the Python standard library is used.  Functions are numeric-type
agnostic: pass Fractions for exact results, floats for large instances.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from fractions import Fraction

F = Fraction


# --------------------------------------------------------------------------
# MDP container
# --------------------------------------------------------------------------

@dataclass
class MDP:
    """Finite-horizon tabular MDP with T stages, S states, A actions.

    P[t][s][a] is a tuple of next-state probabilities (length S),
    r[t][s][a] the expected immediate reward, rho0 the initial distribution
    and v_terminal the terminal value vector V_T (zero in the paper).
    """

    T: int
    S: int
    A: int
    P: list
    r: list
    rho0: tuple
    v_terminal: tuple = None
    _sparse: list = None

    def __post_init__(self):
        if self.v_terminal is None:
            self.v_terminal = tuple(F(0) for _ in range(self.S))

    def sparse(self):
        """Cached sparse transitions: sparse[t][s][a] = [(s2, p), ...]."""
        if self._sparse is None:
            self._sparse = [
                [[[(s2, p) for s2, p in enumerate(self.P[t][s][a]) if p]
                  for a in range(self.A)] for s in range(self.S)]
                for t in range(self.T)]
        return self._sparse


def to_float(mdp: MDP) -> MDP:
    """Float copy of an exact MDP (for long horizons / many PPG iterations,
    where exact denominators grow multiplicatively across stages)."""
    return MDP(
        T=mdp.T, S=mdp.S, A=mdp.A,
        P=[[[tuple(float(x) for x in mdp.P[t][s][a]) for a in range(mdp.A)]
            for s in range(mdp.S)] for t in range(mdp.T)],
        r=[[[float(mdp.r[t][s][a]) for a in range(mdp.A)]
            for s in range(mdp.S)] for t in range(mdp.T)],
        rho0=tuple(float(x) for x in mdp.rho0),
        v_terminal=tuple(float(x) for x in mdp.v_terminal))


def det_to_stoch(mdp: MDP, det):
    """Deterministic policy det[t][s] -> stochastic pi[t][s][a]."""
    pi = []
    for t in range(mdp.T):
        stage = []
        for s in range(mdp.S):
            row = [F(0)] * mdp.A
            row[det[t][s]] = F(1)
            stage.append(tuple(row))
        pi.append(stage)
    return pi


def uniform_policy(mdp: MDP):
    return [[tuple(F(1, mdp.A) for _ in range(mdp.A)) for _ in range(mdp.S)]
            for _ in range(mdp.T)]


def constant_policy(mdp: MDP, a: int):
    return det_to_stoch(mdp, [[a] * mdp.S for _ in range(mdp.T)])


# --------------------------------------------------------------------------
# Evaluation, occupancy, oracle
# --------------------------------------------------------------------------

def evaluate(mdp: MDP, pi):
    """Return (V, Q, Adv): V[t][s], Q[t][s][a], Adv = Q - V, t = 0..T-1.

    V has T+1 stages (V[T] is the terminal vector).
    """
    T, S, A = mdp.T, mdp.S, mdp.A
    V = [None] * (T + 1)
    V[T] = list(mdp.v_terminal)
    Q = [None] * T
    Adv = [None] * T
    sparse = mdp.sparse()
    for t in range(T - 1, -1, -1):
        Qt = []
        nxt = V[t + 1]
        for s in range(S):
            row = []
            for a in range(A):
                acc = mdp.r[t][s][a]
                for s2, p in sparse[t][s][a]:
                    acc += p * nxt[s2]
                row.append(acc)
            Qt.append(row)
        Vt = [sum(pi[t][s][a] * Qt[s][a] for a in range(A)) for s in range(S)]
        Q[t] = Qt
        V[t] = Vt
        Adv[t] = [[Qt[s][a] - Vt[s] for a in range(A)] for s in range(S)]
    return V, Q, Adv


def occupancy(mdp: MDP, pi):
    """rho[t][s] for t = 0..T (rho[T] is the terminal distribution)."""
    rho = [list(mdp.rho0)]
    for t in range(mdp.T):
        nxt = [F(0)] * mdp.S
        for s in range(mdp.S):
            w = rho[t][s]
            if not w:
                continue
            for a in range(mdp.A):
                pa = pi[t][s][a]
                if not pa:
                    continue
                wa = w * pa
                for s2, p in mdp.sparse()[t][s][a]:
                    nxt[s2] += wa * p
        rho.append(nxt)
    return rho


def objective(mdp: MDP, pi):
    V, _, _ = evaluate(mdp, pi)
    return sum(mdp.rho0[s] * V[0][s] for s in range(mdp.S))


def optimal(mdp: MDP):
    """Backward DP oracle.

    Returns dict with V*, Q*, a deterministic optimal policy (first argmax),
    the optimal action sets, Delta (minimum optimality gap, paper Sec. 4.2),
    nu (max optimal occupancy) and J*.
    """
    T, S, A = mdp.T, mdp.S, mdp.A
    V = [None] * (T + 1)
    V[T] = list(mdp.v_terminal)
    Q = [None] * T
    det = [None] * T
    opt_sets = [None] * T
    for t in range(T - 1, -1, -1):
        Qt = []
        for s in range(S):
            row = []
            for a in range(A):
                acc = mdp.r[t][s][a]
                for s2, p in mdp.sparse()[t][s][a]:
                    acc += p * V[t + 1][s2]
                row.append(acc)
            Qt.append(row)
        Q[t] = Qt
        V[t] = [max(Qt[s]) for s in range(S)]
        det[t] = [Qt[s].index(V[t][s]) for s in range(S)]
        opt_sets[t] = [tuple(a for a in range(A) if Qt[s][a] == V[t][s])
                       for s in range(S)]
    delta = None
    for t in range(T):
        for s in range(S):
            for a in range(A):
                if a not in opt_sets[t][s]:
                    gap = V[t][s] - Q[t][s][a]
                    if delta is None or gap < delta:
                        delta = gap
    rho_star = occupancy(mdp, det_to_stoch(mdp, det))
    nu = max(rho_star[t][s] for t in range(T) for s in range(S))
    return {
        "V": V, "Q": Q, "det": det, "opt_sets": opt_sets,
        "Delta": delta, "nu": nu,
        "J": sum(mdp.rho0[s] * V[0][s] for s in range(S)),
        "rho_star": rho_star,
    }


def performance_difference(mdp: MDP, pi_new, pi_old):
    """Lemma 1, eq. (1): J(pi') - J(pi) via advantages of pi under rho(pi')."""
    _, _, Adv = evaluate(mdp, pi_old)
    rho = occupancy(mdp, pi_new)
    total = F(0)
    for t in range(mdp.T):
        for s in range(mdp.S):
            if rho[t][s]:
                total += rho[t][s] * sum(
                    pi_new[t][s][a] * Adv[t][s][a] for a in range(mdp.A))
    return total


def stationarity_residual(mdp: MDP, pi):
    """max_{pi'} (pi' - pi).grad J(pi) = sum_{t,s} rho_t(s) max_a A_t(s,a).

    Zero iff pi is a first-order stationary point (Definition 1).
    """
    _, _, Adv = evaluate(mdp, pi)
    rho = occupancy(mdp, pi)
    return sum(rho[t][s] * max(Adv[t][s])
               for t in range(mdp.T) for s in range(mdp.S))


# --------------------------------------------------------------------------
# Policy iteration (Algorithm 1: simultaneous improvement across stages)
# --------------------------------------------------------------------------

def _greedy_det(mdp: MDP, Q, incumbent=None, tie="keep"):
    det = []
    for t in range(mdp.T):
        row = []
        for s in range(mdp.S):
            best = max(Q[t][s])
            cands = [a for a in range(mdp.A) if Q[t][s][a] == best]
            if tie == "keep" and incumbent is not None and incumbent[t][s] in cands:
                row.append(incumbent[t][s])
            elif tie == "last":
                row.append(cands[-1])
            elif tie == "switch" and incumbent is not None:
                others = [a for a in cands if a != incumbent[t][s]]
                row.append(others[0] if others else incumbent[t][s])
            else:
                row.append(cands[0])
        det.append(row)
    return det


def policy_iteration(mdp: MDP, det0, tie="keep", max_sweeps=None):
    """Simultaneous PI.  Returns history dict.

    ``sweeps`` counts improvement sweeps that changed the policy; the final
    confirming evaluation is not counted.  Theorem 1: sweeps <= T.
    """
    if max_sweeps is None:
        max_sweeps = 4 * mdp.T + 10
    det = [list(row) for row in det0]
    policies = [[list(row) for row in det]]
    Js = [objective(mdp, det_to_stoch(mdp, det))]
    seen = {tuple(tuple(row) for row in det)}
    cycle = False
    sweeps = 0
    for _ in range(max_sweeps):
        _, Q, _ = evaluate(mdp, det_to_stoch(mdp, det))
        new = _greedy_det(mdp, Q, incumbent=det, tie=tie)
        if new == det:
            break
        sweeps += 1
        det = new
        policies.append([list(row) for row in det])
        Js.append(objective(mdp, det_to_stoch(mdp, det)))
        key = tuple(tuple(row) for row in det)
        if key in seen:
            cycle = True
            break
        seen.add(key)
    return {"policies": policies, "Js": Js, "sweeps": sweeps,
            "det": det, "cycle": cycle}


def forward_sequential_pi(mdp: MDP, det0, max_rounds=None):
    """Improve stages in forward order 0,1,...,T-1, re-evaluating after each
    stage (Gauss-Seidel in the wrong direction).  Returns rounds to optimum
    policy stability and the number of stage improvements."""
    if max_rounds is None:
        max_rounds = 4 * mdp.T + 10
    det = [list(row) for row in det0]
    stage_updates = 0
    for rnd in range(1, max_rounds + 1):
        changed = False
        for t in range(mdp.T):
            _, Q, _ = evaluate(mdp, det_to_stoch(mdp, det))
            for s in range(mdp.S):
                best = max(Q[t][s])
                if Q[t][s][det[t][s]] < best:
                    det[t][s] = Q[t][s].index(best)
                    changed = True
                    stage_updates += 1
        if not changed:
            return {"rounds": rnd - 1, "stage_updates": stage_updates,
                    "det": det}
    return {"rounds": max_rounds, "stage_updates": stage_updates, "det": det}


def backward_sequential_pi(mdp: MDP, det0):
    """Improve stages backward T-1..0 with re-evaluation: one sweep is DP."""
    det = [list(row) for row in det0]
    for t in range(mdp.T - 1, -1, -1):
        _, Q, _ = evaluate(mdp, det_to_stoch(mdp, det))
        for s in range(mdp.S):
            det[t][s] = Q[t][s].index(max(Q[t][s]))
    return det


def stage_optimality_profile(mdp: MDP, det, opt):
    """Per stage: is det[t][s] optimal for every s?  (bool list)"""
    return [all(det[t][s] in opt["opt_sets"][t][s] for s in range(mdp.S))
            for t in range(mdp.T)]


# --------------------------------------------------------------------------
# Projected policy gradient (direct parameterization, exact gradient)
# --------------------------------------------------------------------------

def project_simplex(vec):
    """Euclidean projection onto the probability simplex (exact for Fraction)."""
    u = sorted(vec, reverse=True)
    css = F(0)
    rho_idx = 0
    for i, x in enumerate(u):
        css += x
        if x - (css - 1) / (i + 1) > 0:
            rho_idx = i
    theta = (sum(u[:rho_idx + 1]) - 1) / (rho_idx + 1)
    return tuple(max(x - theta, F(0)) for x in vec)


def ppg_step(mdp: MDP, pi, alpha):
    """One PPG update: pi'_t(.|s) = Proj(pi_t(.|s) + alpha rho_t(s) A_t(s,.)).

    Using advantages instead of Q is exact by shift invariance of the
    projection (paper Sec. 4.2.1).  States with rho_t(s) = 0 never move.
    """
    _, _, Adv = evaluate(mdp, pi)
    rho = occupancy(mdp, pi)
    new = []
    for t in range(mdp.T):
        stage = []
        for s in range(mdp.S):
            step = alpha * rho[t][s]
            stage.append(project_simplex(
                [pi[t][s][a] + step * Adv[t][s][a] for a in range(mdp.A)]))
        new.append(stage)
    return new


def ppg(mdp: MDP, pi0, alpha, iters, opt=None):
    """Run PPG; return Js, gaps (if opt given), policies, monotonicity info."""
    pi = pi0
    Js = [objective(mdp, pi)]
    policies = [pi]
    for _ in range(iters):
        pi = ppg_step(mdp, pi, alpha)
        policies.append(pi)
        Js.append(objective(mdp, pi))
    out = {"Js": Js, "policies": policies, "pi": pi}
    if opt is not None:
        out["gaps"] = [opt["J"] - J for J in Js]
    out["monotone_violations"] = sum(
        1 for i in range(len(Js) - 1) if Js[i + 1] < Js[i])
    return out


def lemma3_bound(mdp: MDP, pi, alpha):
    """Per (t,s): actual sum_a pi'(a) A(s,a) vs Lemma 3 lower bound (5)."""
    _, _, Adv = evaluate(mdp, pi)
    rho = occupancy(mdp, pi)
    pi_new = ppg_step(mdp, pi, alpha)
    rows = []
    for t in range(mdp.T):
        for s in range(mdp.S):
            a_ts = alpha * rho[t][s]
            if a_ts <= 0:
                continue
            mx = max(Adv[t][s])
            actual = sum(pi_new[t][s][a] * Adv[t][s][a]
                         for a in range(mdp.A))
            bound = mx * mx / (mx + (2 + 5 * mdp.A) / a_ts) if mx > 0 else F(0)
            rows.append((t, s, actual, bound))
    return rows


def theorem4_bound(gap, lam, nu, T, A, alpha):
    """Eq. (6): lower bound on one-step PPG improvement (float)."""
    gap, lam, nu, alpha = float(gap), float(lam), float(nu), float(alpha)
    if gap <= 0:
        return 0.0
    c1 = T * (2 + 5 * A) / (lam * alpha)
    return (lam / nu) * gap * gap / (gap + c1)


def theorem6_bound(lam, nu, T, A, alpha, delta):
    """Finite-iteration bound k0 of Theorem 6 (float; may be huge)."""
    lam, nu, alpha, delta = map(float, (lam, nu, alpha, delta))
    if delta <= 0 or lam <= 0:
        return math.inf
    c1 = T * (2 + 5 * A) / (lam * alpha)
    c2 = alpha * lam ** 4 * delta ** 2 / (2 * (lam + alpha * delta))
    q = 1 - (lam / nu) * c2 / (c2 + c1)
    if not (0 < q < 1):
        return math.inf
    num = math.log(alpha * lam ** 4 * delta ** 2) - math.log(2 * T * (lam + alpha * delta))
    return math.ceil(num / math.log(q)) + 1


def theorem7_bound(lam, nu, T, delta):
    """Gap-dependent PI iteration bound of Theorem 7 (float)."""
    lam, nu, delta = map(float, (lam, nu, delta))
    if lam >= nu:
        return 1
    if lam <= 0 or delta <= 0:
        return T
    val = math.ceil(math.log(lam * delta / (2 * T)) / math.log(1 - lam / nu)) + 1
    return min(val, T)


def lemma4_threshold(alpha, lam, delta):
    """||V*_0 - V^pi_0||_inf threshold for one-step PPG optimality (Lemma 4)."""
    alpha, lam, delta = map(float, (alpha, lam, delta))
    return alpha * lam ** 3 * delta ** 2 / (2 * (lam + alpha * delta))


def exponentiated_gradient_step(mdp: MDP, pi, alpha):
    """Mirror-descent / NPG-flavoured update (float): pi' propto pi exp(alpha A).

    Note the absence of the occupancy factor: this is the per-state
    exponentiated advantage update, included as a contrast to PPG.
    """
    _, _, Adv = evaluate(mdp, pi)
    new = []
    for t in range(mdp.T):
        stage = []
        for s in range(mdp.S):
            mx = max(float(Adv[t][s][a]) for a in range(mdp.A))
            w = [float(pi[t][s][a]) * math.exp(alpha * (float(Adv[t][s][a]) - mx))
                 for a in range(mdp.A)]
            tot = sum(w)
            stage.append(tuple(x / tot for x in w))
        new.append(stage)
    return new


def soft_improvement(mdp: MDP, pi, beta):
    """Soft PI: pi'(a|s) propto exp(beta Q(s,a)) (float), all stages at once."""
    _, Q, _ = evaluate(mdp, pi)
    new = []
    for t in range(mdp.T):
        stage = []
        for s in range(mdp.S):
            mx = max(float(Q[t][s][a]) for a in range(mdp.A))
            w = [math.exp(beta * (float(Q[t][s][a]) - mx)) for a in range(mdp.A)]
            tot = sum(w)
            stage.append(tuple(x / tot for x in w))
        new.append(stage)
    return new


# --------------------------------------------------------------------------
# Instance generators
# --------------------------------------------------------------------------

def random_mdp(rng: random.Random, T, S, A, mix=F(0), reward_max=1,
               sparse=0, rho0_uniform=True):
    """Random MDP with rational entries.

    Transition rows are normalized integer weights; ``mix`` blends each row
    with the uniform distribution, which guarantees the coverage bound
    rho_t(s) >= mix / S for t >= 1 (Assumption 1 with lambda = mix / S when
    rho0 is uniform and mix <= 1).  ``sparse`` zeroes that many entries per
    row before normalization (deterministic-ish dynamics when sparse = S-1).
    Rewards are multiples of 1/4 in [0, reward_max].
    """
    P, r = [], []
    for t in range(T):
        Pt, rt = [], []
        for s in range(S):
            Ps, rs = [], []
            for a in range(A):
                w = [rng.randint(1, 5) for _ in range(S)]
                if sparse:
                    idx = list(range(S))
                    rng.shuffle(idx)
                    for j in idx[:sparse]:
                        w[j] = 0
                tot = sum(w)
                row = tuple((1 - mix) * F(x, tot) + mix * F(1, S) for x in w)
                Ps.append(row)
                rs.append(F(rng.randint(0, 4 * reward_max), 4))
            Pt.append(Ps)
            rt.append(rs)
        P.append(Pt)
        r.append(rt)
    if rho0_uniform:
        rho0 = tuple(F(1, S) for _ in range(S))
    else:
        w = [rng.randint(1, 5) for _ in range(S)]
        rho0 = tuple(F(x, sum(w)) for x in w)
    return MDP(T=T, S=S, A=A, P=P, r=r, rho0=rho0)


def chain_mdp(T, eps=F(1, 10)):
    """Worst-case chain: PI needs exactly T sweeps; J stays flat until then.

    States 0..T, actions stay (0) / up (1).  Up costs eps; the only reward
    is 1 for moving T-1 -> T at the last stage.  From the all-stay policy,
    simultaneous PI fixes exactly one more stage per sweep, from the end.
    PPG from the all-stay policy is stuck: rho_t concentrates on state 0
    where stay looks optimal, so the policy is first-order stationary yet
    globally suboptimal (coverage fails, cf. Remark 3).
    """
    S = T + 1
    P, r = [], []
    for t in range(T):
        Pt, rt = [], []
        for s in range(S):
            row_stay = [F(0)] * S
            row_stay[s] = F(1)
            row_up = [F(0)] * S
            row_up[min(s + 1, T)] = F(1)
            Pt.append((tuple(row_stay), tuple(row_up)))
            rew_up = -eps + (F(1) if (t == T - 1 and s == T - 1) else F(0))
            rt.append((F(0), rew_up))
        P.append(Pt)
        r.append(rt)
    rho0 = tuple(F(1) if s == 0 else F(0) for s in range(S))
    return MDP(T=T, S=S, A=2, P=P, r=r, rho0=rho0)


def inventory_mdp(T, e_min=-5, e_max=10, n_demand_states=4, a_max=5,
                  K=8.0, c=1.0, h=0.1, b=1.0, d_max=5, seed=0):
    """Markov-modulated inventory MDP in the style of paper Section 5.

    State (e, i): inventory e in [e_min, e_max] (negative = backlog) and
    demand state i.  Action = order quantity 0..a_max.  Demand given i is
    uniform on a random sub-interval of [1, d_max]; the demand state follows
    a random Markov chain.  Reward = -expected stage cost with fixed cost K,
    unit cost c, holding h, shortage b; next inventory is clipped to the
    grid (the paper's projection Gamma).  Float arithmetic.
    """
    rng = random.Random(seed)
    levels = list(range(e_min, e_max + 1))
    E = len(levels)
    I = n_demand_states
    S = E * I
    A = a_max + 1
    # demand-state chain (Dirichlet(2,...,2)-ish integer weights)
    PI = []
    for i in range(I):
        w = [rng.randint(1, 6) for _ in range(I)]
        PI.append([x / sum(w) for x in w])
    # demand distribution per state: uniform on [lo, hi] subset of [1, d_max]
    demand = []
    for i in range(I):
        lo = rng.randint(1, d_max)
        hi = rng.randint(1, d_max)
        lo, hi = min(lo, hi), max(lo, hi)
        demand.append((lo, hi))

    def sid(e_idx, i):
        return e_idx * I + i

    P1, r1 = [], []
    for e_idx, e in enumerate(levels):
        for i in range(I):
            Ps, rs = [], []
            lo, hi = demand[i]
            nd = hi - lo + 1
            for a in range(A):
                row = [0.0] * S
                cost = (K if a > 0 else 0.0) + c * a
                for d in range(lo, hi + 1):
                    e_raw = e + a - d
                    e_next = min(e_max, max(e_min, e_raw))
                    # stage cost on the true next inventory; only the state
                    # transition is clipped to the grid (Gamma in the paper)
                    cost += (h * max(e_raw, 0) + b * max(-e_raw, 0)) / nd
                    for j in range(I):
                        row[sid(e_next - e_min, j)] += PI[i][j] / nd
                Ps.append(tuple(row))
                rs.append(-cost)
            P1.append(Ps)
            r1.append(rs)
    P = [P1 for _ in range(T)]
    r = [r1 for _ in range(T)]
    # rho0: e = 0, demand state uniform (paper uses stationary distribution)
    rho0 = [0.0] * S
    for i in range(I):
        rho0[sid(0 - e_min, i)] = 1.0 / I
    return MDP(T=T, S=S, A=A, P=P, r=r, rho0=tuple(rho0))


def operation_counts(T, S, A, K):
    """Paper Sec. 3: DP ops vs ideal stage-parallel PI bound and ratio."""
    dp = T * S * S * A
    pi_parallel = K * S * S * (T + A)
    pi_serial = K * (T * S * S + T * S * S * A)
    return {
        "dp": dp,
        "pi_parallel": pi_parallel,
        "pi_serial": pi_serial,
        "ratio_parallel": pi_parallel / dp,
        "threshold_K": T * A / (T + A),
    }
