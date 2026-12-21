import math
import random
import unittest
from fractions import Fraction as F

from fhmdp_lab.core import (
    MDP, backward_sequential_pi, chain_mdp, constant_policy, det_to_stoch,
    evaluate, forward_sequential_pi, inventory_mdp, lemma3_bound, objective,
    occupancy, operation_counts, optimal, performance_difference,
    policy_iteration, ppg, ppg_step, project_simplex, random_mdp,
    soft_improvement, stage_optimality_profile, stationarity_residual,
    theorem7_bound, uniform_policy,
)


def rand_det(rng, mdp):
    return [[rng.randrange(mdp.A) for _ in range(mdp.S)] for _ in range(mdp.T)]


class TestIdentities(unittest.TestCase):
    def setUp(self):
        self.rng = random.Random(42)
        self.mdp = random_mdp(self.rng, T=5, S=4, A=3, mix=F(1, 5))
        self.opt = optimal(self.mdp)

    def test_performance_difference_exact(self):
        pi_old = uniform_policy(self.mdp)
        pi_new = det_to_stoch(self.mdp, rand_det(self.rng, self.mdp))
        lhs = objective(self.mdp, pi_new) - objective(self.mdp, pi_old)
        rhs = performance_difference(self.mdp, pi_new, pi_old)
        self.assertEqual(lhs, rhs)

    def test_gradient_finite_difference(self):
        # dJ/dpi_t(a|s) = rho_t(s) Q_t(s,a): perturb one coordinate and
        # renormalize a second one; compare exact directional derivative
        # limit via small rational steps (J is polynomial, error O(eps)).
        mdp = self.mdp
        pi = uniform_policy(mdp)
        V, Q, _ = evaluate(mdp, pi)
        rho = occupancy(mdp, pi)
        t, s, a, b = 2, 1, 0, 2
        eps = F(1, 10 ** 6)
        pi2 = [[list(row) for row in stage] for stage in pi]
        pi2[t][s][a] += eps
        pi2[t][s][b] -= eps
        pi2 = [[tuple(row) for row in stage] for stage in pi2]
        fd = (objective(mdp, pi2) - objective(mdp, pi)) / eps
        exact = rho[t][s] * (Q[t][s][a] - Q[t][s][b])
        self.assertLess(abs(float(fd - exact)), 1e-4)

    def test_projection_simplex_exact(self):
        for vec in ([F(2), F(-1), F(0)], [F(1, 3)] * 3,
                    [F(5), F(5), F(5), F(-2)], [F(-1), F(-2)]):
            p = project_simplex(vec)
            self.assertEqual(sum(p), F(1))
            self.assertTrue(all(x >= 0 for x in p))
            # projection characterization: (vec - p).(q - p) <= 0 for q vertex
            for j in range(len(vec)):
                q = [F(1) if k == j else F(0) for k in range(len(vec))]
                dot = sum((vec[k] - p[k]) * (q[k] - p[k])
                          for k in range(len(vec)))
                self.assertLessEqual(dot, 0)

    def test_ppg_reward_shift_invariant(self):
        # Adding a per-stage constant to all rewards shifts Q by a constant
        # per (t,s); the projection is shift-invariant, so PPG is unchanged.
        mdp = self.mdp
        shifted = MDP(T=mdp.T, S=mdp.S, A=mdp.A, P=mdp.P,
                      r=[[[mdp.r[t][s][a] + F(t + 1) for a in range(mdp.A)]
                          for s in range(mdp.S)] for t in range(mdp.T)],
                      rho0=mdp.rho0)
        pi = uniform_policy(mdp)
        self.assertEqual(ppg_step(mdp, pi, F(3)), ppg_step(shifted, pi, F(3)))

    def test_ppg_reward_scale_equals_step_scale(self):
        mdp = self.mdp
        beta = F(4)
        scaled = MDP(T=mdp.T, S=mdp.S, A=mdp.A, P=mdp.P,
                     r=[[[beta * mdp.r[t][s][a] for a in range(mdp.A)]
                         for s in range(mdp.S)] for t in range(mdp.T)],
                     rho0=mdp.rho0)
        pi = uniform_policy(mdp)
        self.assertEqual(ppg_step(scaled, pi, F(1)), ppg_step(mdp, pi, beta))

    def test_lemma3_bound_holds(self):
        pi = uniform_policy(self.mdp)
        for alpha in (F(1, 10), F(1), F(10), F(1000)):
            for t, s, actual, bound in lemma3_bound(self.mdp, pi, alpha):
                self.assertGreaterEqual(actual, bound)


class TestPolicyIteration(unittest.TestCase):
    def test_pi_reaches_optimum_within_T(self):
        rng = random.Random(7)
        for T, S, A in [(3, 3, 2), (6, 5, 3), (10, 6, 4), (12, 5, 3)]:
            for _ in range(5):
                mdp = random_mdp(rng, T, S, A, mix=F(1, 10))
                opt = optimal(mdp)
                res = policy_iteration(mdp, rand_det(rng, mdp))
                self.assertLessEqual(res["sweeps"], T)
                self.assertEqual(res["Js"][-1], opt["J"])
                self.assertTrue(all(res["Js"][i + 1] >= res["Js"][i]
                                    for i in range(len(res["Js"]) - 1)))

    def test_chain_needs_exactly_T_sweeps_flat_J(self):
        for T in (1, 2, 3, 5, 8):
            mdp = chain_mdp(T)
            opt = optimal(mdp)
            res = policy_iteration(mdp, [[0] * mdp.S for _ in range(T)])
            self.assertEqual(res["sweeps"], T)
            # J does not move until the final sweep
            self.assertTrue(all(J == 0 for J in res["Js"][:-1]))
            self.assertEqual(res["Js"][-1], opt["J"])
            self.assertEqual(opt["J"], 1 - T * F(1, 10))

    def test_last_k_stages_optimal_after_k_sweeps(self):
        rng = random.Random(11)
        mdp = random_mdp(rng, T=9, S=5, A=3, mix=F(1, 10))
        opt = optimal(mdp)
        res = policy_iteration(mdp, rand_det(rng, mdp))
        for k, det in enumerate(res["policies"]):
            prof = stage_optimality_profile(mdp, det, opt)
            for t in range(mdp.T - k, mdp.T):
                self.assertTrue(prof[t], f"k={k} t={t}")

    def test_backward_sequential_is_dp(self):
        rng = random.Random(13)
        mdp = random_mdp(rng, T=7, S=5, A=3, mix=F(0))
        opt = optimal(mdp)
        det = backward_sequential_pi(mdp, rand_det(rng, mdp))
        self.assertTrue(all(stage_optimality_profile(mdp, det, opt)))
        self.assertEqual(objective(mdp, det_to_stoch(mdp, det)), opt["J"])

    def test_forward_sequential_also_converges(self):
        rng = random.Random(17)
        mdp = random_mdp(rng, T=6, S=4, A=3, mix=F(1, 10))
        opt = optimal(mdp)
        res = forward_sequential_pi(mdp, rand_det(rng, mdp))
        self.assertEqual(objective(mdp, det_to_stoch(mdp, res["det"])),
                         opt["J"])

    def test_tie_switching_can_cycle(self):
        # All rewards zero: every action is greedy; switching on ties cycles,
        # keeping the incumbent stops immediately.
        T, S, A = 3, 2, 2
        P = [[[(F(1, 2), F(1, 2))] * A for _ in range(S)] for _ in range(T)]
        r = [[[F(0)] * A for _ in range(S)] for _ in range(T)]
        mdp = MDP(T=T, S=S, A=A, P=P, r=r, rho0=(F(1, 2), F(1, 2)))
        det0 = [[0] * S for _ in range(T)]
        self.assertEqual(policy_iteration(mdp, det0, tie="keep")["sweeps"], 0)
        self.assertTrue(policy_iteration(mdp, det0, tie="switch")["cycle"])

    def test_theorem7_bound_is_valid_when_applicable(self):
        rng = random.Random(19)
        for _ in range(10):
            T, S, A = 8, 5, 3
            mix = F(1, 4)
            mdp = random_mdp(rng, T, S, A, mix=mix)
            opt = optimal(mdp)
            lam = mix / S  # coverage lower bound for t>=1; rho0 uniform
            lam = min(lam, F(1, S))
            bound = theorem7_bound(lam, opt["nu"], T, opt["Delta"])
            res = policy_iteration(mdp, rand_det(rng, mdp))
            self.assertLessEqual(res["sweeps"], max(bound, 1))


class TestPPG(unittest.TestCase):
    def test_ppg_monotone_any_step_size(self):
        rng = random.Random(23)
        for _ in range(6):
            mdp = random_mdp(rng, T=5, S=4, A=3, mix=F(1, 5))
            opt = optimal(mdp)
            pi0 = uniform_policy(mdp)
            for alpha in (0.01, 0.1, 1.0, 10.0, 1000.0):
                res = ppg(mdp, pi0, alpha, 15, opt)
                self.assertEqual(res["monotone_violations"], 0)
                self.assertTrue(all(g >= -1e-9 for g in res["gaps"]))

    def test_ppg_large_step_agrees_with_pi_on_visited_states(self):
        rng = random.Random(29)
        mdp = random_mdp(rng, T=5, S=4, A=3, mix=F(1, 5))
        det0 = rand_det(rng, mdp)
        pi0 = det_to_stoch(mdp, det0)
        pi1 = ppg_step(mdp, pi0, F(10 ** 12))
        pi_res = policy_iteration(mdp, det0)
        greedy = pi_res["policies"][1] if pi_res["sweeps"] else det0
        rho = occupancy(mdp, pi0)
        _, _, Adv = evaluate(mdp, pi0)
        for t in range(mdp.T):
            for s in range(mdp.S):
                if rho[t][s] > 0:
                    # PPG limit puts mass only on greedy actions; ties are
                    # split, whereas PI picks one of them.
                    best = max(Adv[t][s])
                    for a in range(mdp.A):
                        if pi1[t][s][a] > 0:
                            self.assertEqual(Adv[t][s][a], best)
                    self.assertGreater(pi1[t][s][greedy[t][s]], F(0))

    def test_ppg_unvisited_states_never_move(self):
        mdp = chain_mdp(5)
        stay = constant_policy(mdp, 0)
        pi1 = ppg_step(mdp, stay, F(100))
        self.assertEqual(pi1, stay)

    def test_chain_stationary_but_suboptimal_without_coverage(self):
        mdp = chain_mdp(6)
        opt = optimal(mdp)
        stay = constant_policy(mdp, 0)
        self.assertEqual(stationarity_residual(mdp, stay), F(0))
        self.assertGreater(opt["J"] - objective(mdp, stay), F(0))

    def test_stationary_iff_optimal_under_coverage(self):
        rng = random.Random(31)
        mdp = random_mdp(rng, T=5, S=4, A=3, mix=F(1, 4))
        opt = optimal(mdp)
        pi_opt = det_to_stoch(mdp, opt["det"])
        self.assertEqual(stationarity_residual(mdp, pi_opt), F(0))
        # a policy that is greedy-suboptimal somewhere visited has residual > 0
        pi_bad = uniform_policy(mdp)
        self.assertGreater(stationarity_residual(mdp, pi_bad), F(0))

    def test_ppg_converges_to_optimum_under_coverage(self):
        rng = random.Random(37)
        mdp = random_mdp(rng, T=5, S=4, A=3, mix=F(1, 4))
        opt = optimal(mdp)
        res = ppg(mdp, uniform_policy(mdp), 5.0, 60, opt)
        self.assertLess(float(res["gaps"][-1]), 1e-6)

    def test_soft_improvement_monotone(self):
        rng = random.Random(41)
        mdp = random_mdp(rng, T=5, S=4, A=3, mix=F(1, 5))
        pi = [[tuple(float(x) for x in row) for row in stage]
              for stage in uniform_policy(mdp)]
        Js = [float(objective(mdp, pi))]
        for _ in range(30):
            pi = soft_improvement(mdp, pi, beta=3.0)
            Js.append(float(objective(mdp, pi)))
        self.assertTrue(all(Js[i + 1] >= Js[i] - 1e-12
                            for i in range(len(Js) - 1)))


class TestInventoryAndCounts(unittest.TestCase):
    def test_inventory_pi_optimal(self):
        mdp = inventory_mdp(T=8, a_max=5, seed=3)
        opt = optimal(mdp)
        res = policy_iteration(mdp, [[0] * mdp.S for _ in range(mdp.T)])
        self.assertLessEqual(res["sweeps"], mdp.T)
        self.assertAlmostEqual(res["Js"][-1], opt["J"], places=9)

    def test_inventory_ppg_monotone(self):
        mdp = inventory_mdp(T=6, a_max=5, seed=5)
        opt = optimal(mdp)
        pi0 = [[tuple(1.0 / mdp.A for _ in range(mdp.A))
                for _ in range(mdp.S)] for _ in range(mdp.T)]
        res = ppg(mdp, pi0, 1.0, 40, opt)
        self.assertEqual(res["monotone_violations"], 0)
        self.assertLess(float(res["gaps"][-1]), float(res["gaps"][0]))

    def test_operation_counts_threshold(self):
        oc = operation_counts(T=100, S=168, A=300, K=8)
        self.assertAlmostEqual(oc["threshold_K"], 100 * 300 / 400)
        self.assertLess(oc["ratio_parallel"], 1.0)
        oc2 = operation_counts(T=20, S=168, A=300, K=19)
        self.assertGreater(oc2["ratio_parallel"], 1.0)


if __name__ == "__main__":
    unittest.main()
