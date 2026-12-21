"""Benchmarks for fhmdp-lab: 15 tables, exact Fraction where feasible,
float for long horizons / many PPG iterations (noted per table)."""

import math
import random
import statistics
import sys
import time
from fractions import Fraction as F
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fhmdp_lab.core import (  # noqa: E402
    backward_sequential_pi, chain_mdp, constant_policy, det_to_stoch,
    evaluate, exponentiated_gradient_step, forward_sequential_pi,
    inventory_mdp, lemma3_bound, lemma4_threshold, objective,
    occupancy, operation_counts, optimal, performance_difference,
    policy_iteration, ppg, ppg_step, random_mdp, soft_improvement,
    stage_optimality_profile, stationarity_residual, theorem4_bound,
    theorem6_bound, theorem7_bound, to_float, uniform_policy,
)


def table(title, header, rows):
    print(f"\n### {title}\n")
    print("| " + " | ".join(header) + " |")
    print("|" + "---|" * len(header))
    for row in rows:
        print("| " + " | ".join(str(x) for x in row) + " |")


def fmt(x, nd=4):
    return f"{float(x):.{nd}f}"


def main():
    t0 = time.time()
    rng = random.Random(20261221)

    # 1. Chain worst case: PI needs exactly T sweeps, J flat until the end.
    rows = []
    for T in (1, 2, 3, 5, 8, 10, 12):
        mdp = chain_mdp(T, eps=F(1, 2 * T))
        opt = optimal(mdp)
        res = policy_iteration(mdp, [[0] * mdp.S for _ in range(T)])
        flat = sum(1 for J in res["Js"][:-1] if J == 0)
        rows.append([T, mdp.S, res["sweeps"], f"{flat}/{len(res['Js']) - 1}",
                     fmt(opt["J"], 3), fmt(res["Js"][-1], 3)])
    table("1. Chuỗi xấu nhất: PI cần đúng T vòng, J đứng yên tới vòng cuối (chính xác)",
          ["T", "S=T+1", "vòng PI", "J=0 trước vòng cuối", "J*", "J cuối"], rows)

    # 2. PPG on the chain: coverage failure traps it.
    rows = []
    for T in (3, 4, 5, 6, 7, 8):
        mdp = chain_mdp(T)
        opt = optimal(mdp)
        stay = constant_policy(mdp, 0)
        gaps = []
        for alpha in (0.5, 1.0, 5.0):
            r = ppg(mdp, uniform_policy(mdp), alpha, 200, opt)
            gaps.append(fmt(r["gaps"][-1], 4))
        rows.append([T, fmt(opt["J"], 3),
                     fmt(stationarity_residual(mdp, stay), 3),
                     fmt(opt["J"] - objective(mdp, stay), 3)] + gaps)
    table("2. PPG trên chuỗi: điểm dừng không tối ưu khi mất bao phủ (float, 200 vòng)",
          ["T", "J*", "residual tại stay", "gap tại stay",
           "gap PPG a=0.5", "a=1", "a=5"], rows)

    # 3. Random MDPs: PI sweeps vs horizon (float).
    rows = []
    for T in (5, 10, 20, 50, 100):
        sweeps = []
        for _ in range(25):
            mdp = to_float(random_mdp(rng, T, 6, 4, mix=F(1, 10)))
            det0 = [[rng.randrange(4) for _ in range(6)] for _ in range(T)]
            sweeps.append(policy_iteration(mdp, det0)["sweeps"])
        rows.append([T, fmt(statistics.mean(sweeps), 2), max(sweeps),
                     fmt(statistics.mean(sweeps) / T, 3)])
    table("3. MDP ngẫu nhiên: số vòng PI theo chân trời T (S=6, A=4, 25 mẫu, float)",
          ["T", "vòng trung bình", "vòng tối đa", "trung bình/T"], rows)

    # 4. PI sweeps vs S, A, determinism.
    rows = []
    for label, S, A, sparse in [("S=4,A=2", 4, 2, 0), ("S=8,A=4", 8, 4, 0),
                                ("S=16,A=8", 16, 8, 0),
                                ("xác định S=8,A=4", 8, 4, 7),
                                ("thưa S=12,A=4", 12, 4, 9)]:
        sweeps = []
        for _ in range(20):
            mdp = to_float(random_mdp(rng, 20, S, A, mix=F(1, 10),
                                      sparse=sparse))
            det0 = [[rng.randrange(A) for _ in range(S)] for _ in range(20)]
            sweeps.append(policy_iteration(mdp, det0)["sweeps"])
        rows.append([label, fmt(statistics.mean(sweeps), 2), max(sweeps)])
    table("4. Số vòng PI theo S, A và độ xác định (T=20, 20 mẫu, float)",
          ["cấu hình", "vòng trung bình", "vòng tối đa"], rows)

    # 5. Stage optimality profile after k sweeps (exact, small).
    mdp = random_mdp(random.Random(11), T=9, S=5, A=3, mix=F(1, 10))
    opt = optimal(mdp)
    det0 = [[random.Random(3).randrange(3) for _ in range(5)]
            for _ in range(9)]
    res = policy_iteration(mdp, det0)
    rows = []
    for k, det in enumerate(res["policies"]):
        prof = stage_optimality_profile(mdp, det, opt)
        V, _, _ = evaluate(mdp, det_to_stoch(mdp, det))
        err = max(abs(float(opt["V"][t][s] - V[t][s]))
                  for t in range(9) for s in range(5))
        rows.append([k, "".join("1" if x else "0" for x in prof),
                     sum(prof), fmt(err, 4), fmt(opt["J"] - res["Js"][k], 4)])
    table("5. Sau k vòng PI, các giai đoạn cuối tối ưu trước (chính xác, T=9)",
          ["k", "giai đoạn tối ưu (0..8)", "số giai đoạn", "sai số V inf",
           "gap J"], rows)

    # 6. Simultaneous vs forward-sequential vs backward-sequential PI.
    rows = []
    for T in (6, 12, 24):
        sim, fwd_rounds, fwd_updates = [], [], []
        for _ in range(15):
            mdp = to_float(random_mdp(rng, T, 6, 4, mix=F(1, 10)))
            det0 = [[rng.randrange(4) for _ in range(6)] for _ in range(T)]
            sim.append(policy_iteration(mdp, det0)["sweeps"])
            fr = forward_sequential_pi(mdp, det0)
            fwd_rounds.append(fr["rounds"])
            fwd_updates.append(fr["stage_updates"])
        rows.append([T, fmt(statistics.mean(sim), 2),
                     fmt(statistics.mean(fwd_rounds), 2),
                     fmt(statistics.mean(fwd_updates), 1), 1])
    table("6. PI song song vs tuần tự xuôi vs tuần tự ngược (=DP) (15 mẫu, float)",
          ["T", "vòng song song", "vòng xuôi", "cập nhật giai đoạn (xuôi)",
           "lượt ngược"], rows)

    # 7. PPG convergence by step size (float).
    rows = []
    mdps = [to_float(random_mdp(rng, 8, 6, 4, mix=F(1, 5))) for _ in range(10)]
    opts = [optimal(m) for m in mdps]
    for alpha in (0.01, 0.1, 0.5, 1.0, 5.0, 50.0, 1000.0):
        gaps_at = {k: [] for k in (0, 1, 5, 20, 60)}
        iters_to = []
        viol = 0
        for mdp, opt in zip(mdps, opts):
            pi0 = [[tuple(1.0 / mdp.A for _ in range(mdp.A))
                    for _ in range(mdp.S)] for _ in range(mdp.T)]
            r = ppg(mdp, pi0, alpha, 60, opt)
            viol += r["monotone_violations"]
            for k in gaps_at:
                gaps_at[k].append(float(r["gaps"][k]))
            hit = next((i for i, g in enumerate(r["gaps"])
                        if float(g) < 1e-6), None)
            iters_to.append(hit if hit is not None else 61)
        rows.append([alpha] + [fmt(statistics.mean(gaps_at[k]), 5)
                                for k in (0, 1, 5, 20, 60)]
                    + [fmt(statistics.mean(iters_to), 1), viol])
    table("7. PPG theo bước alpha: gap trung bình (T=8,S=6,A=4, 10 MDP, float)",
          ["alpha", "gap0", "gap1", "gap5", "gap20", "gap60",
           "vòng tới 1e-6", "vi phạm đơn điệu"], rows)

    # 8. PPG first step vs PI first step.
    rows = []
    for alpha in (0.1, 1.0, 10.0, 100.0):
        beats, margins = 0, []
        rng8 = random.Random(2)
        for _ in range(40):
            mdp = random_mdp(rng8, 6, 5, 3, mix=F(1, 10))
            det0 = [[0] * mdp.S for _ in range(mdp.T)]
            pi_det = det_to_stoch(mdp, det0)
            res = policy_iteration(mdp, det0)
            J_pi = res["Js"][1] if res["sweeps"] else objective(mdp, pi_det)
            r = ppg(mdp, pi_det, alpha, 1)
            margins.append(float(r["Js"][1] - J_pi))
            beats += 1 if r["Js"][1] > J_pi else 0
        rows.append([alpha, f"{beats}/40", fmt(max(margins), 4),
                     fmt(statistics.mean(margins), 4)])
    table("8. Bước đầu PPG có thắng bước đầu PI không? (40 MDP chính xác)",
          ["alpha", "PPG thắng", "biên thắng lớn nhất", "biên trung bình"],
          rows)

    # 9. Lemma 3 bound slack.
    rows = []
    for alpha in (F(1, 10), F(1), F(10), F(100)):
        ratios = []
        rng9 = random.Random(5)
        for _ in range(8):
            mdp = random_mdp(rng9, 5, 4, 3, mix=F(1, 5))
            for t, s, actual, bound in lemma3_bound(
                    mdp, uniform_policy(mdp), alpha):
                if bound > 0:
                    ratios.append(float(actual / bound))
        rows.append([float(alpha), len(ratios), fmt(min(ratios), 2),
                     fmt(statistics.median(ratios), 2),
                     fmt(max(ratios), 2)])
    table("9. Độ lỏng cận Lemma 3 (5): tỉ số thật/cận (chính xác)",
          ["alpha", "số (t,s)", "min", "trung vị", "max"], rows)

    # 10. Theorem 4 one-step bound slack + Lemma 4 threshold conservatism.
    rows = []
    for alpha in (0.1, 1.0, 10.0):
        ratios, first_opt_iter, lemma4_iter = [], [], []
        rng10 = random.Random(6)
        for _ in range(8):
            T, S, A, mix = 6, 5, 3, F(1, 4)
            mdp = to_float(random_mdp(rng10, T, S, A, mix=mix))
            opt = optimal(mdp)
            lam = float(mix) / S
            pi = [[tuple(1.0 / A for _ in range(A)) for _ in range(S)]
                  for _ in range(T)]
            thr = lemma4_threshold(alpha, lam, opt["Delta"])
            lemma4_found = False
            for k in range(40):
                J = objective(mdp, pi)
                gap = opt["J"] - J
                pi_next = ppg_step(mdp, pi, alpha)
                gain = objective(mdp, pi_next) - J
                bound = theorem4_bound(gap, lam, opt["nu"], T, A, alpha)
                if bound > 0 and gap > 1e-9:
                    ratios.append(gain / bound)
                V, _, _ = evaluate(mdp, pi)
                verr = max(abs(opt["V"][0][s] - V[0][s]) for s in range(S))
                if verr <= thr and not lemma4_found:
                    lemma4_iter.append(k)
                    lemma4_found = True
                if gap < 1e-9:
                    first_opt_iter.append(k)
                    break
                pi = pi_next
            else:
                first_opt_iter.append(40)
        rows.append([alpha, fmt(statistics.median(ratios), 1),
                     fmt(min(ratios), 2),
                     fmt(statistics.mean(first_opt_iter), 1),
                     fmt(statistics.mean(lemma4_iter), 1) if lemma4_iter else "-"])
    table("10. Độ lỏng cận Theorem 4 (6) và ngưỡng Lemma 4 (8 MDP, float)",
          ["alpha", "tỉ số tăng/cận (trung vị)", "min",
           "vòng tới tối ưu thật", "vòng thỏa Lemma 4"], rows)

    # 11. Theorem 6 / 7 bounds vs actual.
    rows = []
    rng11 = random.Random(8)
    for mix in (F(1, 2), F(1, 4), F(1, 10)):
        T, S, A = 8, 5, 3
        b6s, b7s, pis, ppgs = [], [], [], []
        for _ in range(6):
            mdp = to_float(random_mdp(rng11, T, S, A, mix=mix))
            opt = optimal(mdp)
            lam = float(mix) / S
            b6s.append(theorem6_bound(lam, opt["nu"], T, A, 1.0, opt["Delta"]))
            b7s.append(theorem7_bound(lam, opt["nu"], T, opt["Delta"]))
            det0 = [[rng11.randrange(A) for _ in range(S)] for _ in range(T)]
            pis.append(policy_iteration(mdp, det0)["sweeps"])
            pi0 = [[tuple(1.0 / A for _ in range(A)) for _ in range(S)]
                   for _ in range(T)]
            r = ppg(mdp, pi0, 1.0, 80, opt)
            ppgs.append(next((i for i, g in enumerate(r["gaps"])
                              if float(g) < 1e-9), 81))
        rows.append([str(mix), f"{statistics.median(b6s):.3g}",
                     fmt(statistics.mean(ppgs), 1),
                     fmt(statistics.mean(b7s), 1),
                     fmt(statistics.mean(pis), 2), T])
    table("11. Cận Theorem 6 (PPG) và 7 (PI) so thực tế (T=8, alpha=1, float)",
          ["mix", "cận Thm6 (trung vị)", "PPG thật", "cận Thm7",
           "PI thật", "cận T"], rows)

    # 12. Coverage strength vs PPG success.
    rows = []
    for mix in (F(0), F(1, 100), F(1, 20), F(1, 5), F(1, 2)):
        gaps, lam_min = [], []
        rng12 = random.Random(9)
        for _ in range(10):
            mdp = to_float(random_mdp(rng12, 8, 6, 3, mix=mix))
            opt = optimal(mdp)
            pi0 = [[tuple(1.0 / 3 for _ in range(3)) for _ in range(6)]
                   for _ in range(8)]
            r = ppg(mdp, pi0, 1.0, 80, opt)
            gaps.append(float(r["gaps"][-1]))
            rho = occupancy(mdp, r["pi"])
            lam_min.append(min(rho[t][s] for t in range(8) for s in range(6)))
        rows.append([str(mix), fmt(statistics.mean(gaps), 6),
                     fmt(max(gaps), 6),
                     f"{statistics.mean(lam_min):.2e}"])
    table("12. Độ mạnh bao phủ (mix) vs PPG 80 vòng alpha=1 (10 MDP, float)",
          ["mix", "gap trung bình", "gap tối đa", "min rho cuối (tb)"], rows)

    # 13. Stationarity residual vs gap for random policies.
    rows = []
    rng13 = random.Random(10)
    for label, mix in [("có bao phủ mix=1/4", F(1, 4)),
                       ("không mix", F(0))]:
        pairs = []
        for _ in range(12):
            mdp = random_mdp(rng13, 5, 4, 3, mix=mix)
            opt = optimal(mdp)
            for _ in range(10):
                pi = []
                for t in range(mdp.T):
                    stage = []
                    for s in range(mdp.S):
                        w = [rng13.randint(0, 4) for _ in range(mdp.A)]
                        if sum(w) == 0:
                            w[0] = 1
                        stage.append(tuple(F(x, sum(w)) for x in w))
                    pi.append(stage)
                pairs.append((float(stationarity_residual(mdp, pi)),
                              float(opt["J"] - objective(mdp, pi))))
        stuck = sum(1 for res_, gap in pairs if res_ < 1e-12 and gap > 1e-9)
        ratio = [gap / res_ for res_, gap in pairs if res_ > 1e-9]
        rows.append([label, len(pairs), stuck,
                     fmt(statistics.median(ratio), 3), fmt(max(ratio), 3)])
    table("13. Residual điểm dừng vs gap của policy ngẫu nhiên (chính xác)",
          ["chế độ", "số policy", "residual=0 mà gap>0",
           "gap/residual trung vị", "max"], rows)

    # 14. Inventory: PI/PPG and operation-count ratio.
    rows = []
    for T, a_max in ((5, 5), (10, 5), (20, 5)):
        mdp = inventory_mdp(T, e_min=-10, e_max=10, n_demand_states=4,
                            a_max=a_max, d_max=5, seed=3)
        opt = optimal(mdp)
        res = policy_iteration(mdp, [[0] * mdp.S for _ in range(T)])
        oc = operation_counts(T, mdp.S, mdp.A, max(res["sweeps"], 1))
        rows.append([f"T={T},S={mdp.S},A={mdp.A}", fmt(-opt["J"], 2),
                     res["sweeps"], fmt(oc["threshold_K"], 2),
                     fmt(oc["ratio_parallel"], 3)])
    mdp = inventory_mdp(5, e_min=-10, e_max=10, n_demand_states=4,
                        a_max=5, d_max=5, seed=3)
    opt = optimal(mdp)
    pi0 = [[tuple(1.0 / mdp.A for _ in range(mdp.A)) for _ in range(mdp.S)]
           for _ in range(mdp.T)]
    for alpha in (0.1, 1.0, 10.0):
        r = ppg(mdp, pi0, alpha, 40, opt)
        rows.append([f"PPG alpha={alpha} (T=5)", fmt(r["gaps"][0], 2),
                     fmt(r["gaps"][1], 2), fmt(r["gaps"][10], 4),
                     fmt(r["gaps"][40], 6)])
    table("14. Tồn kho kiểu Mục 5: PI, tỉ số chi phí song song, PPG (float)",
          ["cấu hình", "chi phí tối ưu/gap0", "vòng PI/gap1",
           "ngưỡng K/gap10", "tỉ số/gap40"], rows)

    # 15. Contrasts: soft PI, exponentiated gradient, PPG; exact invariances.
    rows = []
    rng15 = random.Random(12)
    mdps = [to_float(random_mdp(rng15, 8, 6, 4, mix=F(1, 5)))
            for _ in range(8)]
    opts = [optimal(m) for m in mdps]

    def run(update, iters=40):
        gaps = []
        for mdp, opt in zip(mdps, opts):
            pi = [[tuple(1.0 / mdp.A for _ in range(mdp.A))
                   for _ in range(mdp.S)] for _ in range(mdp.T)]
            for _ in range(iters):
                pi = update(mdp, pi)
            gaps.append(opt["J"] - objective(mdp, pi))
        return statistics.mean(gaps)

    rows.append(["PPG alpha=1", fmt(run(lambda m, p: ppg_step(m, p, 1.0)), 6)])
    rows.append(["PPG alpha=10", fmt(run(lambda m, p: ppg_step(m, p, 10.0)), 6)])
    rows.append(["soft PI beta=1",
                 fmt(run(lambda m, p: soft_improvement(m, p, 1.0)), 6)])
    rows.append(["soft PI beta=5",
                 fmt(run(lambda m, p: soft_improvement(m, p, 5.0)), 6)])
    rows.append(["exp-gradient alpha=1",
                 fmt(run(lambda m, p: exponentiated_gradient_step(m, p, 1.0)), 6)])
    rows.append(["exp-gradient alpha=5",
                 fmt(run(lambda m, p: exponentiated_gradient_step(m, p, 5.0)), 6)])
    # exact invariance checks
    mdp = random_mdp(random.Random(42), 5, 4, 3, mix=F(1, 5))
    pi_old, pi_new = uniform_policy(mdp), det_to_stoch(
        mdp, [[0] * 4 for _ in range(5)])
    ident = (objective(mdp, pi_new) - objective(mdp, pi_old)
             == performance_difference(mdp, pi_new, pi_old))
    rows.append(["đẳng thức Lemma 1 chính xác", str(ident)])
    table("15. Đối chứng cập nhật policy sau 40 vòng: gap trung bình (8 MDP, float)",
          ["phương pháp", "gap"], rows)

    print(f"\nTổng thời gian benchmark: {time.time() - t0:.1f} giây")


if __name__ == "__main__":
    main()
