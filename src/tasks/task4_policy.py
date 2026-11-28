"""Task 4 치료 정책: 순환부전 환자의 수액·승압제 tabular MDP (Komorowski et al. 2018, Nat Med "AI Clinician" 설계).

- 입력: grid, labels, static, splits, (선택) Task 3 순환부전 표현형 할당
- 출력: output/rl/*.csv·json, output/figures/rl_*.png, output/cache/rl_transitions.parquet

MDP 6요소
- decision interval: 4 h (Komorowski 2018)
- 코호트·시간 창: 첫 CF onset이 있는 stay, [onset − 4h, onset + 48h] ∩ ICU 재원. 입원당 궤적 1개.
- state: 4h 블록 임상 변수 20개의 KMeans 클러스터 100개 (train fit) + terminal 2개 (생존, 사망)
- action: 4h 수액 총량 5 bin × 4h NE-eq 최대 5 bin = 25개. bin 0 = 투여 없음, 1–4 = train 비영 값 사분위
- reward: terminal 생존 +100 / 원내 사망 −100 (death_adm), 중간 0
- discount: γ = 0.99
풀이: train transition으로 P(s'|s,a) 추정 → policy iteration. 관측 ≥ 5회인 (s,a)만 허용 (외삽 방지).
평가: test에서 WIS·WDR (환자 bootstrap CI), action 분포, 의사 정책과 일치율, 용량 차이별 사망률 (U-curve).
"""
from __future__ import annotations

from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans

from .. import viz

SEED = 383
STEP_H, BEFORE_H, AFTER_H = 4, 4, 48
N_STATES, N_BINS, GAMMA, TERMINAL_REWARD, MIN_COUNT = 100, 5, 0.99, 100.0, 5
STATE_VARS = {"heart_rate": "mean", "map": "mean", "sbp": "mean", "resp_rate": "mean", "spo2": "mean", "temperature": "mean",
              "gcs_total": "mean", "lactate": "last", "creatinine": "last", "bun": "last", "platelets": "last", "bilirubin": "last",
              "wbc": "last", "hemoglobin": "last", "bicarbonate": "last", "ph": "last", "pf_ratio": "last", "urine_ml": "sum",
              "invasive_ventilation": "max", "shock_index": "mean"}
LOG_VARS = ["lactate", "creatinine", "bun", "bilirubin", "wbc", "urine_ml"]


def build_trajectories(grid: pd.DataFrame, labels: pd.DataFrame, static: pd.DataFrame, splits_frame: pd.DataFrame) -> pd.DataFrame:
    """CF 코호트의 4시간 블록 궤적. 입원당 첫 CF stay 하나, [onset − 4h, onset + 48h] ∩ ICU 재원.

    블록마다 STATE_VARS 요약 + 수액 합(fluid_ml) + NE-eq 최대 + 사망·split. 상태 변수는 궤적 안에서 과거 방향 fill.
    """
    onset = labels.groupby("stay_id").first_onset.first().dropna()
    st = static.set_index("stay_id")
    cohort = pd.DataFrame({"first_onset": onset}).join(st[["subject_id", "hadm_id", "intime", "outtime", "death_adm", "death_record_conflict", "age"]])
    cohort = cohort[~cohort.death_record_conflict.astype(bool)]
    cohort = cohort.sort_values(["hadm_id", "first_onset"]).groupby("hadm_id").head(1)   # 입원당 1개
    cohort["start"] = np.maximum(cohort.first_onset - pd.Timedelta(hours=BEFORE_H), cohort.intime)
    cohort["end"] = np.minimum(cohort.first_onset + pd.Timedelta(hours=AFTER_H), cohort.outtime)
    g = grid[grid.stay_id.isin(cohort.index)].merge(cohort[["start", "end"]], left_on="stay_id", right_index=True)
    g = g[(g.timestamp > g.start) & (g.timestamp <= g.end + pd.Timedelta(minutes=1))].copy()
    g["step"] = ((g.timestamp - g.start).dt.total_seconds() / 3600 - 1e-9) // STEP_H
    agg = {v: ("last" if how == "last" else how) for v, how in STATE_VARS.items()}
    agg.update({"fluid_ml": "sum", "ne_eq": "max", "timestamp": "max"})
    blocks = g.groupby(["stay_id", "step"]).agg(agg).reset_index()
    blocks["fluid_ml"] = g.groupby(["stay_id", "step"]).fluid_ml.sum(min_count=1).to_numpy()
    blocks = blocks.merge(cohort[["subject_id", "death_adm", "age"]], left_on="stay_id", right_index=True)
    blocks = blocks.merge(splits_frame, on="subject_id")
    # 궤적 안에서 과거 방향 fill (마지막 측정 유지) — 블록 단위
    blocks = blocks.sort_values(["stay_id", "step"])
    blocks[list(STATE_VARS)] = blocks.groupby("stay_id")[list(STATE_VARS)].ffill()
    return blocks.reset_index(drop=True)


def dose_bins(values: np.ndarray, train_mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """0 = 투여 없음, 1–4 = train 비영 값의 사분위 bin. 반환: (bin, 사분위 경계 3개)."""
    pos = values[train_mask & (values > 0)]
    edges = np.quantile(pos, [0.25, 0.5, 0.75])
    b = np.where(values > 0, 1 + np.searchsorted(edges, values, side="right"), 0)
    return b.astype(int), edges


def policy_iteration(T: np.ndarray, R: np.ndarray, allowed: np.ndarray, gamma: float = GAMMA,
                     iters: int = 200) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """T[s,a,s'], R[s,a] (기대 즉시 보상). terminal state는 흡수 상태로 V=0. allowed[s,a] 밖 action 금지.

    반환: (정책 pi[s], 가치 V[s], 행동가치 Q[s,a])
    """
    S, A = R.shape
    pi = np.argmax(np.where(allowed, 0, -np.inf), axis=1)
    for _ in range(iters):
        P = T[np.arange(S), pi]
        r = R[np.arange(S), pi]
        V = np.linalg.solve(np.eye(S) - gamma * P, r)
        Q = R + gamma * T @ V
        Q = np.where(allowed, Q, -np.inf)
        new = np.argmax(Q, axis=1)
        if (new == pi).all():
            break
        pi = new
    return pi, V, Q


def shaped_rewards(b: pd.DataFrame) -> np.ndarray:
    """중간 보상 민감도 (Raghu et al. 2017 형식, Jeter et al. 2019 비판 대응):
    r_t = −2·tanh(Δlactate) + tanh((MAP_{t+1} − 65)/10). 마지막 transition은 terminal ±100 그대로."""
    nxt_lac = b.groupby("stay_id").lactate.shift(-1); nxt_map = b.groupby("stay_id")["map"].shift(-1)
    r = -2 * np.tanh((nxt_lac - b.lactate).fillna(0)) + np.tanh(((nxt_map - 65) / 10).fillna(0))
    return np.where(b.next_state >= N_STATES, b.reward, r)


def run(grid: pd.DataFrame, labels: pd.DataFrame, static: pd.DataFrame, splits_frame: pd.DataFrame, out: Path,
        log: Callable[[str], None] = print, n_boot: int = 500, cf_assign: pd.Series | None = None) -> dict:
    """Task 4 전체: 궤적 → state·action → MDP 추정·풀이 → 보상 민감도 → OPE → 비교 표·그림.

    cf_assign: stay_id → 순환부전 표현형 이름 (Task 3 run_cf의 assign). 주면 표현형별 정책 비교를 만든다.
    반환 키: definition, ope, ope_model, agreement, by_phenotype, reward_sensitivity
    출력: output/rl/*.csv·json, output/cache/rl_transitions.parquet, output/figures/rl_*.png
    """
    out = Path(out); rdir, fdir = out / "rl", out / "figures"; rdir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)   # OPE bootstrap(WIS → WDR, 정책 순서대로)에서만 쓴다
    b = build_trajectories(grid, labels, static, splits_frame)
    b["fluid_ml"] = b.fluid_ml.fillna(0)   # input 기록이 있는 stay만 코호트에 남음 (아래)
    b = b[b.ne_eq.notna()].copy()           # input 기록 자체가 없는 stay 제외 (§2.4)
    train = b.split.eq("train").to_numpy()
    # ---- state: STATE_VARS를 train 통계로 표준화 → KMeans 100개
    b["state"] = _state_clusters(b, train)
    # ---- action: 수액 bin × NE-eq bin
    b["fluid_bin"], fluid_edges = dose_bins(b.fluid_ml.to_numpy(), train)
    b["vaso_bin"], vaso_edges = dose_bins(b.ne_eq.to_numpy(), train)
    b["action"] = b.fluid_bin * N_BINS + b.vaso_bin
    # ---- transitions (다음 블록 또는 terminal)
    b = b.sort_values(["stay_id", "step"]).reset_index(drop=True)
    last = b.groupby("stay_id").step.transform("max").eq(b.step)
    nxt = b.groupby("stay_id").state.shift(-1)
    SURV, DEAD = N_STATES, N_STATES + 1
    b["next_state"] = np.where(last, np.where(b.death_adm.astype(int) == 1, DEAD, SURV), nxt).astype(int)
    b["reward"] = np.where(last, np.where(b.death_adm.astype(int) == 1, -TERMINAL_REWARD, TERMINAL_REWARD), 0.0)
    S, A = N_STATES + 2, N_BINS * N_BINS
    T, R, sa, allowed = _estimate_mdp(b[train], S, A)
    pi, V, Q = policy_iteration(T, R, allowed)
    # 의사(behavior) 정책: train 빈도 (+ 지원 action에 작은 smoothing)
    behav = (sa + 0.01 * allowed) / np.maximum((sa + 0.01 * allowed).sum(1, keepdims=True), 1e-12)
    b["ai_action"] = pi[b.state]
    b["ai_fluid_bin"], b["ai_vaso_bin"] = b.ai_action // N_BINS, b.ai_action % N_BINS
    # ---- 민감도: 중간 보상을 넣은 MDP (같은 T, 같은 허용 action)
    rs = shaped_rewards(b)
    rsum2 = np.zeros((S, A)); np.add.at(rsum2, (b.state[train], b.action[train]), rs[train])
    R2 = np.where(sa > 0, rsum2 / np.maximum(sa, 1), 0)
    pi2, _, _ = policy_iteration(T, R2, allowed)
    b["ai2_action"] = pi2[b.state]
    shaped = _reward_sensitivity_table(b[b.split != "train"])
    shaped.to_csv(rdir / "reward_sensitivity.csv", index=False)
    log(shaped.round(3).to_string())
    # 의사 정책의 모델 기반 가치
    P_b = np.einsum("sa,sat->st", behav, T); r_b = (behav * R).sum(1)
    V_b = np.linalg.solve(np.eye(S) - GAMMA * P_b, r_b)
    # ---- OPE on test (WIS + WDR, 환자 bootstrap CI)
    te = b[b.split == "test"].copy()
    te["mu"] = behav[te.state, te.action]
    policies = _evaluation_policies(pi, Q, allowed, behav)
    ope = _off_policy_evaluation(te, policies, T, R, rng, n_boot)
    start_states = te.groupby("stay_id").state.first()
    ope_model = pd.DataFrame([{"policy": "AI policy (model-based V)", "value": float(V[start_states].mean())},
                              {"policy": "Clinician (model-based V)", "value": float(V_b[start_states].mean())}])
    ope.to_csv(rdir / "ope_wis.csv", index=False); ope_model.to_csv(rdir / "ope_model_based.csv", index=False)
    # ---- 비교 지표: 일치율, action 분포
    te = b[b.split == "test"]
    agree = {"exact_action": float((te.action == te.ai_action).mean()), "fluid_bin": float((te.fluid_bin == te.ai_fluid_bin).mean()),
             "vaso_bin": float((te.vaso_bin == te.ai_vaso_bin).mean())}
    phys_dist = pd.crosstab(te.fluid_bin, te.vaso_bin, normalize=True).reindex(index=range(N_BINS), columns=range(N_BINS), fill_value=0)
    ai_dist = pd.crosstab(te.ai_fluid_bin, te.ai_vaso_bin, normalize=True).reindex(index=range(N_BINS), columns=range(N_BINS), fill_value=0)
    phys_dist.to_csv(rdir / "action_distribution_clinician.csv"); ai_dist.to_csv(rdir / "action_distribution_ai.csv")
    # ---- 용량 차이(실제 − AI 권고 bin의 train 중앙 용량) vs 사망률, stay 평균
    tb = b[train]
    vmid = _bin_midpoints(b.ai_vaso_bin.to_numpy(), vaso_edges, tb.ne_eq.to_numpy())
    fmid = _bin_midpoints(b.ai_fluid_bin.to_numpy(), fluid_edges, tb.fluid_ml.to_numpy())
    b["vaso_diff"] = b.ne_eq - vmid; b["fluid_diff"] = b.fluid_ml - fmid
    ucurve = b[b.split.isin(["validation", "test"])].groupby("stay_id").agg(vaso_diff=("vaso_diff", "mean"), fluid_diff=("fluid_diff", "mean"), death=("death_adm", "first"))
    ucurve.to_csv(rdir / "dose_difference_by_stay.csv")
    defs = {"cohort_trajectories": int(b.stay_id.nunique()), "transitions": int(len(b)), "train_transitions": int(train.sum()),
            "states": N_STATES, "actions": A, "gamma": GAMMA, "step_hours": STEP_H, "window": f"[onset-{BEFORE_H}h, onset+{AFTER_H}h]",
            "fluid_bin_edges_ml_per_4h": fluid_edges.round(1).tolist(), "ne_eq_bin_edges_mcg_kg_min": vaso_edges.round(3).tolist(),
            "min_action_count": MIN_COUNT, "supported_state_actions": int(allowed[:N_STATES].sum()), "mortality_cohort": float(b.groupby("stay_id").death_adm.first().mean()),
            "agreement": agree}
    pd.Series(defs).to_json(rdir / "mdp_definition.json", indent=2)
    b.to_parquet(out / "cache/rl_transitions.parquet", index=False)
    log(f"MDP: {defs}"); log(ope.round(2).to_string()); log(ope_model.round(2).to_string())
    fig_actions(phys_dist, ai_dist, fluid_edges, vaso_edges, fdir / "rl_action_heatmaps.png")
    fig_ope(ope, fdir / "rl_ope.png")
    fig_ucurve(ucurve, fdir / "rl_dose_difference_mortality.png")
    fig_by_severity(b[b.split == "test"], fdir / "rl_actions_by_severity.png")
    by_ph = None
    if cf_assign is not None:
        by_ph = _policy_by_phenotype(b[b.split != "train"], cf_assign)
        by_ph.to_csv(rdir / "policy_by_cf_phenotype.csv")
        log(by_ph.round(2).to_string())
        fig_by_phenotype(by_ph, fdir / "rl_policy_by_phenotype.png")
    return {"definition": defs, "ope": ope, "ope_model": ope_model, "agreement": agree, "by_phenotype": by_ph, "reward_sensitivity": shaped}


# ------------------------------------------------------------------ MDP 구성 단계 (run에서 순서대로 호출)
def _state_clusters(b: pd.DataFrame, train: np.ndarray) -> np.ndarray:
    """STATE_VARS → log1p(치우친 변수) → train median 대입·z-score(±5 clip) → train KMeans(N_STATES) 할당."""
    X = b[list(STATE_VARS)].copy()
    for c in LOG_VARS:
        X[c] = np.log1p(X[c].clip(lower=0))
    med = X[train].median(); X = X.fillna(med)
    mu, sd = X[train].mean(), X[train].std().replace(0, 1)
    Z = ((X - mu) / sd).clip(-5, 5).to_numpy()
    km = KMeans(N_STATES, n_init=10, random_state=SEED).fit(Z[train])
    return km.predict(Z)


def _estimate_mdp(tr: pd.DataFrame, S: int, A: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """train transition으로 T[s,a,s'], R[s,a], 방문 수 sa[s,a], 허용 action(sa ≥ MIN_COUNT)을 추정한다.

    terminal(생존·사망)은 흡수 상태: action 0만 허용, 전이 행은 0 (V = 0).
    """
    SURV, DEAD = N_STATES, N_STATES + 1
    counts = np.zeros((S, A, S))
    np.add.at(counts, (tr.state, tr.action, tr.next_state), 1)
    sa = counts.sum(2)
    allowed = sa >= MIN_COUNT
    allowed[[SURV, DEAD], :] = False; allowed[[SURV, DEAD], 0] = True
    T = np.where(sa[..., None] > 0, counts / np.maximum(sa[..., None], 1), 0)
    T[SURV, :, SURV] = 0; T[DEAD, :, DEAD] = 0   # terminal 흡수 (V=0): 행을 0으로
    rsum = np.zeros((S, A)); np.add.at(rsum, (tr.state, tr.action), tr.reward)
    R = np.where(sa > 0, rsum / np.maximum(sa, 1), 0)
    return T, R, sa, allowed


def _reward_sensitivity_table(hold: pd.DataFrame) -> pd.DataFrame:
    """validation + test에서 주 정책(terminal 보상) vs 중간 보상 정책 vs 의사의 action 비교."""
    return pd.DataFrame([
        {"reward": "terminal only (main)", "agree_vaso_bin": (hold.vaso_bin == hold.ai_vaso_bin).mean(), "agree_fluid_bin": (hold.fluid_bin == hold.ai_fluid_bin).mean(),
         "mean_ai_vaso_bin": hold.ai_vaso_bin.mean(), "mean_ai_fluid_bin": hold.ai_fluid_bin.mean(), "same_action_as_main": 1.0},
        {"reward": "terminal + lactate/MAP shaping", "agree_vaso_bin": (hold.vaso_bin == hold.ai2_action % N_BINS).mean(),
         "agree_fluid_bin": (hold.fluid_bin == hold.ai2_action // N_BINS).mean(), "mean_ai_vaso_bin": (hold.ai2_action % N_BINS).mean(),
         "mean_ai_fluid_bin": (hold.ai2_action // N_BINS).mean(), "same_action_as_main": (hold.ai2_action == hold.ai_action).mean()},
        {"reward": "clinicians (observed)", "mean_ai_vaso_bin": hold.vaso_bin.mean(), "mean_ai_fluid_bin": hold.fluid_bin.mean()}])


def _bin_midpoints(bins: np.ndarray, edges: np.ndarray, values: np.ndarray) -> np.ndarray:
    """bin 번호 → 그 bin에 속한 train 비영 값의 중앙값 (bin 0 = 0)."""
    mids = np.r_[0, [np.median(values[(values > 0)][np.searchsorted(edges, values[values > 0], side="right") == i]) for i in range(4)]]
    return mids[bins]


def _policy_by_phenotype(hb: pd.DataFrame, cf_assign: pd.Series) -> pd.DataFrame:
    """validation + test 결정을 순환부전 표현형별로 묶어 의사 vs AI 평균 bin과 일치율을 비교한다."""
    hb = hb.assign(phenotype=lambda d: d.stay_id.map(cf_assign)).dropna(subset=["phenotype"])
    return hb.groupby("phenotype").agg(trajectories=("stay_id", "nunique"), decisions=("state", "size"),
                                       mortality=("death_adm", lambda s_: hb.loc[s_.index].groupby("stay_id").death_adm.first().mean()),
                                       clin_vaso=("vaso_bin", "mean"), ai_vaso=("ai_vaso_bin", "mean"),
                                       clin_fluid=("fluid_bin", "mean"), ai_fluid=("ai_fluid_bin", "mean"),
                                       agree_vaso=("vaso_bin", lambda s_: (s_ == hb.loc[s_.index, "ai_vaso_bin"]).mean()),
                                       agree_fluid=("fluid_bin", lambda s_: (s_ == hb.loc[s_.index, "ai_fluid_bin"]).mean()))


# ------------------------------------------------------------------ off-policy evaluation
def _evaluation_policies(pi: np.ndarray, Q: np.ndarray, allowed: np.ndarray,
                         behav: np.ndarray) -> list[tuple[str, np.ndarray | None]]:
    """평가할 정책 목록 [(이름, π[s,a] 확률 행렬)]. None = 관측된 의사 return 그대로.

    결정적 AI 정책은 ε=0.01로 soften (IS 분모 0 방지). 13단계 궤적에서 결정적 정책의 WIS는 ESS가 매우 작아
    (Gottesman et al. 2019 Nat Med), 의사 정책과 섞은 정책 π_α = α·π_AI + (1−α)·π_clin과
    softmax 정책 π(a|s) ∝ exp(Q(s,a)/τ)(실습 시연에서 ESS≈1의 개선안으로 언급)도 함께 평가한다.
    """
    S, A = allowed.shape
    eps = 0.01
    n_allowed = np.maximum(allowed.sum(1, keepdims=True), 1)
    P_ai = np.where(allowed, eps / n_allowed, 0.0); P_ai[np.arange(S), pi] += 1 - eps
    P_rand = allowed / n_allowed
    zero_ok = allowed[:, [0]]
    P_zero = np.where(zero_ok, np.where(allowed, eps / n_allowed, 0) + (np.arange(A)[None, :] == 0) * (1 - eps), P_ai)
    policies = [("Clinician (observed return)", None), ("AI policy (ε=0.01)", P_ai)]
    for alpha in [0.1, 0.25, 0.5]:
        policies.append((f"Blend {int(alpha * 100)}% AI + {int((1 - alpha) * 100)}% clinician", alpha * P_ai + (1 - alpha) * behav))
    for tau in [5.0, 20.0]:
        z = np.where(allowed, Q, -np.inf) / tau
        e = np.where(allowed, np.exp(z - z.max(1, keepdims=True)), 0.0)
        policies.append((f"Softmax AI (τ={tau:g})", e / np.maximum(e.sum(1, keepdims=True), 1e-300)))
    policies += [("Random supported action", P_rand), ("No treatment where supported", P_zero)]
    return policies


def _wis_weights(df: pd.DataFrame, P: np.ndarray | None) -> pd.DataFrame:
    """궤적별 importance ratio ρ = Π π(a|s)/μ(a|s)와 할인 return. P가 None이면 ρ = 1 (의사 정책)."""
    rows = []
    for stay, g in df.groupby("stay_id", sort=False):
        s_, a_ = g.state.to_numpy(), g.action.to_numpy()
        rho = 1.0 if P is None else float(np.prod(P[s_, a_] / np.maximum(g.mu.to_numpy(), 1e-6)))
        ret = float((g.reward.to_numpy() * GAMMA ** np.arange(len(g))).sum())
        rows.append((stay, rho, ret))
    return pd.DataFrame(rows, columns=["stay_id", "rho", "ret"])


def _wis_estimate(w: pd.DataFrame) -> float:
    """weighted importance sampling 추정값."""
    return float((w.rho * w.ret).sum() / max(w.rho.sum(), 1e-12))


def _wis_bootstrap(w: pd.DataFrame, rng: np.random.Generator, n_boot: int) -> np.ndarray:
    """궤적(환자) 복원추출 WIS의 2.5/97.5 백분위."""
    vals = []
    for _ in range(n_boot):
        i = rng.integers(0, len(w), len(w)); ww = w.iloc[i]
        vals.append((ww.rho * ww.ret).sum() / max(ww.rho.sum(), 1e-12))
    return np.percentile(vals, [2.5, 97.5])


def _model_q_v(P: np.ndarray, T: np.ndarray, R: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """정책 P의 모델 기반 Q̂[s,a], V̂[s] (WDR control variate)."""
    S = R.shape[0]
    P_s = np.einsum("sa,sat->st", P, T); r_s = (P * R).sum(1)
    Ve = np.linalg.solve(np.eye(S) - GAMMA * P_s, r_s)
    return R + GAMMA * T @ Ve, Ve


def _wdr_terms(P: np.ndarray, trajs: list, L_max: int, T: np.ndarray,
               R: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """궤적 × step 배열: 누적 ratio W, 보상, Q̂(s,a), V̂(s). 종료 후는 흡수 상태(보상 0, 가중치 유지)."""
    Qe, Ve = _model_q_v(P, T, R)
    n = len(trajs)
    W = np.zeros((n, L_max)); Rw = np.zeros((n, L_max)); Qa = np.zeros((n, L_max)); Vs = np.zeros((n, L_max))
    for i, (s_, a_, r_, mu_) in enumerate(trajs):
        ratio = (P[s_, a_] / np.maximum(mu_, 1e-6)) if P is not None else np.ones(len(s_))
        w = np.cumprod(ratio); L = len(s_)
        W[i, :L] = w; W[i, L:] = w[-1]            # 종료 후 흡수 상태: 보상 0, 가중치 유지
        Rw[i, :L] = r_; Qa[i, :L] = Qe[s_, a_]; Vs[i, :L] = Ve[s_]
    return W, Rw, Qa, Vs


def _wdr(W: np.ndarray, Rw: np.ndarray, Qa: np.ndarray, Vs: np.ndarray, idx: np.ndarray) -> float:
    """weighted doubly robust 추정값 (Thomas & Brunskill 2016). idx = 사용할 궤적 (bootstrap 표본)."""
    W, Rw, Qa, Vs = W[idx], Rw[idx], Qa[idx], Vs[idx]
    Wn = W / np.maximum(W.sum(0, keepdims=True), 1e-300)
    Wprev = np.hstack([np.full((len(idx), 1), 1.0 / len(idx)), Wn[:, :-1]])
    g = GAMMA ** np.arange(W.shape[1])
    return float((g * (Wn * Rw - (Wn * Qa - Wprev * Vs))).sum())


def _off_policy_evaluation(te: pd.DataFrame, policies: list[tuple[str, np.ndarray | None]], T: np.ndarray, R: np.ndarray,
                           rng: np.random.Generator, n_boot: int) -> pd.DataFrame:
    """정책마다 test WIS(+ bootstrap CI, ESS)와 WDR(+ bootstrap CI). rng는 정책 순서대로 WIS → WDR에 쓴다."""
    trajs = [(g.state.to_numpy(), g.action.to_numpy(), g.reward.to_numpy(), g.mu.to_numpy()) for _, g in te.groupby("stay_id", sort=False)]
    L_max = max(len(t[0]) for t in trajs)
    ope = []
    for name, P in policies:
        w = _wis_weights(te, P)
        lo, hi = _wis_bootstrap(w, rng, n_boot)
        ess = w.rho.sum() ** 2 / max((w.rho ** 2).sum(), 1e-12)
        row = {"policy": name, "value": _wis_estimate(w), "ci_lo": lo, "ci_hi": hi, "effective_sample_size": ess, "trajectories": len(w)}
        if P is not None:
            terms = _wdr_terms(P, trajs, L_max, T, R)
            n = len(trajs)
            row["wdr"] = _wdr(*terms, np.arange(n))
            bs = [_wdr(*terms, rng.integers(0, n, n)) for _ in range(n_boot)]
            row["wdr_lo"], row["wdr_hi"] = np.percentile(bs, [2.5, 97.5])
        ope.append(row)
    return pd.DataFrame(ope)


# ------------------------------------------------------------------ figures
def fig_by_phenotype(d: pd.DataFrame, path: Path) -> Path:
    d = d.sort_values("mortality")
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.2), sharey=True)
    y = np.arange(len(d))
    for ax, c, a, t in [(axes[0], "clin_vaso", "ai_vaso", "Vasopressor dose bin (0–4)"), (axes[1], "clin_fluid", "ai_fluid", "Resuscitation fluid bin (0–4)")]:
        ax.barh(y + 0.2, d[c], height=0.38, color=viz.SERIES[0], label="Clinician")
        ax.barh(y - 0.2, d[a], height=0.38, color=viz.SERIES[1], label="AI policy")
        ax.set_title(t); ax.set_xlabel("Mean bin over 4-h decisions"); ax.grid(axis="y", visible=False)
    axes[0].set_yticks(y, [f"{p}\n(mortality {m * 100:.0f}%, n={n})" for p, m, n in zip(d.index, d.mortality, d.trajectories)])
    axes[0].legend(loc="lower right")
    fig.suptitle("Clinician vs. AI treatment by circulatory-failure phenotype (validation + test)", x=0.01, ha="left", fontsize=12.5, fontweight="bold")
    fig.tight_layout(); return viz.save(fig, path)


def _bin_labels(edges: np.ndarray, unit: str) -> list[str]:
    """dose bin 축 라벨: 0, 0–q1, q1–q2, q2–q3, >q3."""
    e = [f"{x:.3g}" for x in edges]
    return ["0", f"0–{e[0]}", f"{e[0]}–{e[1]}", f"{e[1]}–{e[2]}", f">{e[2]}"]


def fig_actions(phys: pd.DataFrame, ai: pd.DataFrame, fe: np.ndarray, ve: np.ndarray, path: Path) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5))
    for ax, d, title in [(axes[0], phys, "Clinician actions (test)"), (axes[1], ai, "AI policy actions (test)")]:
        im = ax.imshow(d.to_numpy() * 100, cmap=viz.SEQ, vmin=0, vmax=max(phys.to_numpy().max(), ai.to_numpy().max()) * 100, origin="lower")
        for i in range(N_BINS):
            for j in range(N_BINS):
                v = d.iat[i, j] * 100
                ax.text(j, i, f"{v:.1f}", ha="center", va="center", fontsize=8.5, color="white" if v > 12 else viz.INK)
        ax.set_xticks(range(N_BINS), _bin_labels(ve, "")); ax.set_yticks(range(N_BINS), _bin_labels(fe, ""))
        ax.set_xlabel("Vasopressor: max NE-eq (mcg/kg/min)"); ax.set_ylabel("Resuscitation fluid per 4 h (mL)"); ax.set_title(title); ax.grid(False)
    fig.colorbar(im, ax=axes, fraction=0.025, pad=0.02).set_label("% of 4-hour decisions")
    return viz.save(fig, path)


def fig_ope(ope: pd.DataFrame, path: Path) -> Path:
    fig, ax = plt.subplots(figsize=(9.5, 4.6))
    o = ope.iloc[::-1]
    yy = np.arange(len(o))
    cols = [viz.SERIES[i % 8] for i in range(len(o))][::-1]
    ax.hlines(yy, o.ci_lo, o.ci_hi, color=cols, linewidth=4, alpha=0.5)
    ax.scatter(o.value, yy, color=cols, s=60, zorder=3)
    for yi, v, ess in zip(yy, o.value, o.effective_sample_size):
        ax.text(v, yi + 0.22, f"{v:.1f}  (ESS {ess:.0f})", ha="center", fontsize=8.5)
    ax.set_yticks(yy, o.policy); ax.axvline(0, color=viz.MUTED, linewidth=1)
    ax.set_xlabel("Estimated discounted return (−100 death … +100 survival)")
    ax.set_title("Off-policy evaluation on test trajectories (WIS, 95% bootstrap CI)"); ax.grid(axis="y", visible=False)
    return viz.save(fig, path)


def fig_ucurve(u: pd.DataFrame, path: Path) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for ax, col, xl in [(axes[0], "vaso_diff", "Given − recommended NE-eq (mcg/kg/min), mean per stay"),
                        (axes[1], "fluid_diff", "Given − recommended resuscitation fluid (mL per 4 h), mean per stay")]:
        d = u[[col, "death"]].dropna()
        q = pd.qcut(d[col], 8, duplicates="drop")
        g = d.groupby(q, observed=True).agg(x=(col, "median"), m=("death", "mean"), n=("death", "size"))
        se = np.sqrt(g.m * (1 - g.m) / g.n)
        ax.errorbar(g.x, g.m * 100, yerr=1.96 * se * 100, marker="o", color=viz.SERIES[7], capsize=3, elinewidth=1)
        ax.axvline(0, color=viz.MUTED, linestyle="--", linewidth=1)
        ax.set(xlabel=xl, ylabel="In-hospital mortality (%)")
    axes[0].set_title("Mortality vs. deviation from AI vasopressor dose"); axes[1].set_title("Mortality vs. deviation from AI fluid dose")
    fig.tight_layout(); return viz.save(fig, path)


def fig_by_severity(te: pd.DataFrame, path: Path) -> Path:
    q = pd.qcut(te.lactate, 4, labels=["Q1 (lowest)", "Q2", "Q3", "Q4 (highest)"])
    d = te.assign(lac_q=q).groupby("lac_q", observed=True).agg(clin_v=("vaso_bin", "mean"), ai_v=("ai_vaso_bin", "mean"),
                                                                clin_f=("fluid_bin", "mean"), ai_f=("ai_fluid_bin", "mean"))
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    x = np.arange(len(d))
    for ax, c, a, t in [(axes[0], "clin_v", "ai_v", "Vasopressor dose bin"), (axes[1], "clin_f", "ai_f", "Resuscitation fluid dose bin")]:
        ax.bar(x - 0.2, d[c], width=0.38, color=viz.SERIES[0], label="Clinician")
        ax.bar(x + 0.2, d[a], width=0.38, color=viz.SERIES[1], label="AI policy")
        ax.set_xticks(x, d.index); ax.set_xlabel("Lactate quartile in the 4-h block"); ax.set_ylabel("Mean dose bin (0–4)"); ax.set_title(t)
        ax.grid(axis="x", visible=False)
    axes[0].legend(); fig.suptitle("Treatment intensity by severity", x=0.01, ha="left", fontsize=12.5, fontweight="bold")
    fig.tight_layout(); return viz.save(fig, path)
