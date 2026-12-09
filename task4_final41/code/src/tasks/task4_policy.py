"""Task 4 치료 정책: 순환부전 환자의 수액·승압제 tabular MDP.

팀 저장소(jun-hash/hse-circulatory-failure, 728090c)의 src/tasks/task4_policy.py를 바탕으로 다시 작성했다.
입력과 run() 호출 방식은 그대로다: grid, labels, static, splits (Task 1 final41 결과물), (선택) Task 3 표현형 할당.

MDP 6요소 (숫자는 config/task4.yaml)
- decision interval: 4 h
- 코호트·시간 창: 첫 순환부전 onset이 있는 stay, 입원당 1개, [onset − 4h, onset + 48h] ∩ ICU 재원
- state: 4h 블록 임상 변수 20개 + 직전 블록 수액·승압제 용량 → train KMeans 100개, terminal 2개 (생존, 사망)
- action: 4h 수액 총량 5 bin × 4h NE-equivalent 최대 5 bin = 25개 (bin 0 = 무투여, 1–4 = train 비영 값 사분위)
- reward: terminal 원내 생존 +100 / 원내 사망 −100, 중간 0.  discount γ = 0.99
풀이: train transition으로 P(s'|s,a) 추정 → policy iteration. train에서 5회 이상 관측된 (s,a)만 허용.

기준 코드에서 바꾼 점 (근거는 Task4_결과요약.md(GitHub 저장소에서는 task4_final41/README.md))
1. 소변 4h 합계: 기록이 없는 블록을 0 mL가 아니라 결측으로 둔다.
2. GCS 총점 대신 motor 성분을 쓴다 (삽관 환자는 verbal 평가 불가라 총점이 창 안 60% 결측).
3. 직전 블록의 수액·승압제 용량을 상태에 넣는다.
4. 의사 정책에서 벗어나는 정도를 조절하는 정책 계열 π_τ ∝ μ·exp(Q/τ)를 추가하고, τ는 validation에서 고른다.
5. bootstrap을 궤적이 아니라 환자(subject) 단위로 한다 (한 환자가 여러 입원으로 들어온다).
6. 숫자 규칙을 config로 옮기고, 설계 민감도·seed 안정성을 함께 보고한다.
"""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Callable

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from sklearn.cluster import KMeans

DEFAULT_CONFIG = Path(__file__).resolve().parents[2] / "config" / "task4.yaml"
INK, MUTED, C_CLIN, C_AI, C_REG = "#1f2933", "#8a94a0", "#3b6ea5", "#c8553d", "#2a9d8f"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": 0.25, "figure.dpi": 130, "savefig.bbox": "tight"})


def load_config(path: Path | str | None = None) -> dict:
    with open(path or DEFAULT_CONFIG, encoding="utf-8") as f:
        return yaml.safe_load(f)


# ------------------------------------------------------------------ 1. 궤적
def build_trajectories(grid: pd.DataFrame, labels: pd.DataFrame, static: pd.DataFrame, splits_frame: pd.DataFrame,
                       cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """순환부전 코호트의 4시간 블록 궤적과 코호트 선정 단계별 수.

    grid.timestamp는 1시간 칸의 종료 시각이다. 블록 k는 (start + 4k, start + 4(k+1)] 구간의 칸을 묶는다.
    직전 블록 처치량(prev_*)을 만들려고 창 시작 전 4시간(step −1)도 읽은 뒤 버린다.
    """
    c, step_h = cfg["cohort"], cfg["mdp"]["step_hours"]
    svars: dict[str, str] = cfg["state_variables"]
    onset = labels.groupby("stay_id").first_onset.first().dropna()
    st = static.set_index("stay_id")
    cohort = pd.DataFrame({"first_onset": onset}).join(
        st[["subject_id", "hadm_id", "intime", "outtime", "death_adm", "death_record_conflict", "age"]])
    flow = [("first onset이 있는 ICU stay", len(cohort))]
    if c["drop_death_record_conflict"]:
        cohort = cohort[~cohort.death_record_conflict.astype(bool)]
        flow.append(("사망 기록 충돌 제외", len(cohort)))
    if c["one_per_admission"]:
        cohort = cohort.sort_values(["hadm_id", "first_onset"]).groupby("hadm_id").head(1)
        flow.append(("입원당 첫 stay 1개", len(cohort)))
    cohort["start"] = np.maximum(cohort.first_onset - pd.Timedelta(hours=c["before_onset_hours"]), cohort.intime)
    cohort["end"] = np.minimum(cohort.first_onset + pd.Timedelta(hours=c["after_onset_hours"]), cohort.outtime)

    cols = ["stay_id", "timestamp", "fluid_ml", "ne_eq"] + list(svars)
    g = grid.loc[grid.stay_id.isin(cohort.index), cols].merge(cohort[["start", "end"]], left_on="stay_id", right_index=True)
    g = g[(g.timestamp > g.start - pd.Timedelta(hours=step_h)) & (g.timestamp <= g.end + pd.Timedelta(minutes=1))].copy()
    g["step"] = np.floor(((g.timestamp - g.start).dt.total_seconds() / 3600 - 1e-9) / step_h).astype(int)
    gb = g.groupby(["stay_id", "step"])
    parts = {}
    for v, how in svars.items():
        parts[v] = gb[v].sum(min_count=1) if how == "sum" else gb[v].agg(how)   # last = 마지막 비결측 값
    parts["fluid_ml"] = gb.fluid_ml.sum(min_count=1)
    parts["ne_eq"] = gb.ne_eq.max()
    blocks = pd.DataFrame(parts).reset_index().sort_values(["stay_id", "step"])
    # 궤적 안에서 과거 방향으로만 채운다 (블록 단위, 마지막 측정 유지). 소변 합계는 채우지 않는다.
    fill = [v for v, how in svars.items() if how != "sum"]
    blocks[fill] = blocks.groupby("stay_id")[fill].ffill()
    blocks["prev_fluid_ml"] = blocks.groupby("stay_id").fluid_ml.shift(1).fillna(0.0)   # 입실 직후 등 직전 기록 없음 = 0
    blocks["prev_ne_eq"] = blocks.groupby("stay_id").ne_eq.shift(1).fillna(0.0)
    blocks = blocks[blocks.step >= 0]
    blocks = blocks[blocks.ne_eq.notna()].copy()        # input 기록 자체가 없는 stay 제외 (Task 1: 무기록 stay는 NaN)
    blocks["fluid_ml"] = blocks.fluid_ml.fillna(0.0)
    flow.append(("input 기록이 있는 stay", blocks.stay_id.nunique()))
    blocks = blocks.merge(cohort[["subject_id", "death_adm", "age"]], left_on="stay_id", right_index=True)
    blocks = blocks.merge(splits_frame[["subject_id", "split"]], on="subject_id")
    blocks["death_adm"] = blocks.death_adm.astype(int)
    return blocks.sort_values(["stay_id", "step"]).reset_index(drop=True), pd.DataFrame(flow, columns=["step", "stays"])


# ------------------------------------------------------------------ 2. state · action · MDP
def dose_bins(values: np.ndarray, train_mask: np.ndarray, n_bins: int) -> tuple[np.ndarray, np.ndarray]:
    """0 = 투여 없음, 1..n_bins−1 = train 비영 값의 분위 bin. 반환: (bin, 분위 경계)."""
    pos = values[train_mask & (values > 0)]
    edges = np.quantile(pos, np.linspace(0, 1, n_bins)[1:-1])
    return np.where(values > 0, 1 + np.searchsorted(edges, values, side="right"), 0).astype(int), edges


def state_clusters(b: pd.DataFrame, train: np.ndarray, state_cols: list[str], log_cols: list[str], n_states: int,
                   seed: int) -> np.ndarray:
    """log1p(치우친 변수) → train 중앙값 대입 → train z-score(±5 clip) → train KMeans 할당."""
    X = b[state_cols].astype(float).copy()
    for col in set(log_cols) & set(state_cols):
        X[col] = np.log1p(X[col].clip(lower=0))
    X = X.fillna(X[train].median())
    mu, sd = X[train].mean(), X[train].std().replace(0, 1)
    Z = ((X - mu) / sd).clip(-5, 5).to_numpy()
    return KMeans(n_states, n_init=10, random_state=seed).fit(Z[train]).predict(Z)


def estimate_mdp(tr: pd.DataFrame, n_states: int, n_actions: int, min_count: int, reward_col: str = "reward"):
    """train transition으로 T[s,a,s'], R[s,a], 방문 수 sa, 허용 action을 추정. terminal 2개는 흡수 상태 (V = 0)."""
    S = n_states + 2
    counts = np.zeros((S, n_actions, S))
    np.add.at(counts, (tr.state.to_numpy(), tr.action.to_numpy(), tr.next_state.to_numpy()), 1)
    sa = counts.sum(2)
    allowed = sa >= min_count
    none = ~allowed[:n_states].any(1)                    # 허용 action이 없는 상태: 가장 흔한 action 하나를 허용
    allowed[np.where(none)[0], sa[:n_states][none].argmax(1)] = True
    allowed[n_states:, :] = False; allowed[n_states:, 0] = True
    T = np.where(sa[..., None] > 0, counts / np.maximum(sa[..., None], 1), 0.0)
    rsum = np.zeros((S, n_actions)); np.add.at(rsum, (tr.state.to_numpy(), tr.action.to_numpy()), tr[reward_col].to_numpy())
    R = np.where(sa > 0, rsum / np.maximum(sa, 1), 0.0)
    return T, R, sa, allowed


def policy_iteration(T: np.ndarray, R: np.ndarray, allowed: np.ndarray, gamma: float, iters: int = 500):
    """allowed[s,a] 안에서 policy iteration. 반환: (정책 pi[s], 가치 V[s], 행동가치 Q[s,a])."""
    S = R.shape[0]
    pi = np.argmax(allowed, axis=1)
    for _ in range(iters):
        V = np.linalg.solve(np.eye(S) - gamma * T[np.arange(S), pi], R[np.arange(S), pi])
        Q = R + gamma * T @ V
        new = np.argmax(np.where(allowed, Q, -np.inf), axis=1)
        if (new == pi).all():
            break
        pi = new
    return pi, V, Q


def policy_value(P: np.ndarray, T: np.ndarray, R: np.ndarray, gamma: float, seen: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """확률 정책 P[s,a]의 모델 기반 Q[s,a], V[s].

    seen[s,a] = train에서 한 번이라도 관측된 쌍. 관측되지 않은 쌍은 전이 추정이 없으므로(행이 0) 가치를 0으로 두지 않고,
    정책을 관측된 action 안에서 다시 정규화해 V를 구한 뒤 Q(s,a) = V(s)로 둔다 (WDR 보정항이 치우치지 않게).
    """
    S = R.shape[0]
    Pm = P
    if seen is not None:
        Pm = np.where(seen, P, 0.0); tot = Pm.sum(1, keepdims=True)
        Pm = np.where(tot > 0, Pm / np.maximum(tot, 1e-300), P)
    V = np.linalg.solve(np.eye(S) - gamma * np.einsum("sa,sat->st", Pm, T), (Pm * R).sum(1))
    Q = R + gamma * T @ V
    if seen is not None:
        Q = np.where(seen, Q, V[:, None])
    return Q, V


def greedy_policy(pi: np.ndarray, n_actions: int, eps: float) -> np.ndarray:
    P = np.full((len(pi), n_actions), eps / n_actions)
    P[np.arange(len(pi)), pi] += 1 - eps
    return P


def regularized_policy(mu: np.ndarray, Q: np.ndarray, allowed: np.ndarray, tau: float) -> np.ndarray:
    """π_τ(a|s) ∝ μ(a|s)·exp(Q(s,a)/τ). 근거가 부족한(허용 밖) action의 Q는 그 상태의 허용 action 최솟값으로 본다 (비관적)."""
    if np.isinf(tau):
        return mu.copy()
    Qp = np.where(allowed, Q, np.where(allowed, Q, np.inf).min(1, keepdims=True))
    w = mu * np.exp((Qp - Qp.max(1, keepdims=True)) / tau)
    return w / w.sum(1, keepdims=True)


def solve(blocks: pd.DataFrame, cfg: dict, *, n_states: int | None = None, n_bins: int | None = None,
          prev_dose: bool | None = None, seed: int | None = None) -> SimpleNamespace:
    """블록 궤적 → state·action 부여 → MDP 추정 → 최적 정책. 설계 민감도는 키워드 인자로 바꿔 부른다."""
    m = cfg["mdp"]
    n_states = n_states or m["n_states"]; n_bins = n_bins or m["n_dose_bins"]
    prev_dose = cfg["previous_dose_in_state"] if prev_dose is None else prev_dose
    seed = cfg["seed"] if seed is None else seed
    b = blocks.copy()
    train = b.split.eq("train").to_numpy()
    state_cols = list(cfg["state_variables"]) + (["prev_fluid_ml", "prev_ne_eq"] if prev_dose else [])
    b["state"] = state_clusters(b, train, state_cols, cfg["log_variables"], n_states, seed)
    b["fluid_bin"], fluid_edges = dose_bins(b.fluid_ml.to_numpy(), train, n_bins)
    b["vaso_bin"], vaso_edges = dose_bins(b.ne_eq.to_numpy(), train, n_bins)
    b["action"] = b.fluid_bin * n_bins + b.vaso_bin
    last = b.groupby("stay_id").step.transform("max").eq(b.step)
    nxt = b.groupby("stay_id").state.shift(-1)
    b["next_state"] = np.where(last, n_states + b.death_adm, nxt).astype(int)       # n_states = 생존, n_states+1 = 사망
    b["reward"] = np.where(last, np.where(b.death_adm == 1, -m["terminal_reward"], m["terminal_reward"]), 0.0)
    A = n_bins * n_bins
    T, R, sa, allowed = estimate_mdp(b[train], n_states, A, m["min_action_count"])
    pi, V, Q = policy_iteration(T, R, allowed, m["gamma"])
    a0 = m["behavior_pseudocount"]
    mu = (sa + a0) / (sa.sum(1, keepdims=True) + a0 * A)
    b["ai_action"] = pi[b.state]
    b["ai_fluid_bin"], b["ai_vaso_bin"] = b.ai_action // n_bins, b.ai_action % n_bins
    return SimpleNamespace(b=b, T=T, R=R, sa=sa, allowed=allowed, pi=pi, V=V, Q=Q, mu=mu, n_states=n_states, n_bins=n_bins,
                           n_actions=A, fluid_edges=fluid_edges, vaso_edges=vaso_edges, state_cols=state_cols, gamma=m["gamma"])


# ------------------------------------------------------------------ 3. off-policy evaluation
def _trajectories(df: pd.DataFrame) -> tuple[list, np.ndarray]:
    trajs, subj = [], []
    for _, g in df.groupby("stay_id", sort=False):
        trajs.append((g.state.to_numpy(), g.action.to_numpy(), g.reward.to_numpy())); subj.append(g.subject_id.iat[0])
    return trajs, np.asarray(subj)


def _subject_resamples(subj: np.ndarray, rng: np.random.Generator, n_boot: int) -> list[np.ndarray]:
    """환자 단위 복원추출 → 궤적 index 배열. 한 환자의 모든 궤적이 함께 뽑힌다."""
    uniq = np.unique(subj); where = {u: np.where(subj == u)[0] for u in uniq}
    return [np.concatenate([where[u] for u in rng.choice(uniq, len(uniq))]) for _ in range(n_boot)]


def _wdr(P, mu, trajs, T, R, gamma, idx_sets, seen=None):
    """weighted doubly robust (Thomas & Brunskill 2016). 반환: (추정값, bootstrap 추정값 배열)."""
    Qe, Ve = policy_value(P, T, R, gamma, seen)
    n, L = len(trajs), max(len(t[0]) for t in trajs)
    W = np.zeros((n, L)); Rw = np.zeros((n, L)); Qa = np.zeros((n, L)); Vs = np.zeros((n, L))
    for i, (s, a, r) in enumerate(trajs):
        w = np.cumprod(P[s, a] / mu[s, a]); k = len(s)
        W[i, :k] = w; W[i, k:] = w[-1]; Rw[i, :k] = r; Qa[i, :k] = Qe[s, a]; Vs[i, :k] = Ve[s]
    g = gamma ** np.arange(L)

    def est(idx):
        w = W[idx]; wn = w / np.maximum(w.sum(0, keepdims=True), 1e-300)
        wprev = np.hstack([np.full((len(idx), 1), 1.0 / len(idx)), wn[:, :-1]])
        return float((g * (wn * Rw[idx] - (wn * Qa[idx] - wprev * Vs[idx]))).sum())
    return est(np.arange(n)), np.array([est(i) for i in idx_sets])


def evaluate_policy(df: pd.DataFrame, P: np.ndarray, mdp: SimpleNamespace, rng: np.random.Generator, n_boot: int,
                    with_wdr: bool = True) -> dict:
    """한 split에서 정책 P의 WIS(환자 bootstrap CI)·ESS·WDR·의사와의 일치 확률."""
    trajs, subj = _trajectories(df)
    rho = np.array([np.prod(P[s, a] / mdp.mu[s, a]) for s, a, _ in trajs])
    ret = np.array([(r * mdp.gamma ** np.arange(len(r))).sum() for _, _, r in trajs])
    wis = lambda i: float((rho[i] * ret[i]).sum() / max(rho[i].sum(), 1e-300))
    idx_sets = _subject_resamples(subj, rng, n_boot)
    boots = np.array([wis(i) for i in idx_sets])
    row = {"trajectories": len(trajs), "patients": len(np.unique(subj)), "wis": wis(np.arange(len(trajs))),
           "wis_lo": np.percentile(boots, 2.5), "wis_hi": np.percentile(boots, 97.5),
           "ess": float(rho.sum() ** 2 / max((rho ** 2).sum(), 1e-300)),
           "prob_of_clinician_action": float(P[df.state.to_numpy(), df.action.to_numpy()].mean())}
    if with_wdr:
        est, bs = _wdr(P, mdp.mu, trajs, mdp.T, mdp.R, mdp.gamma, idx_sets, mdp.sa > 0)
        row.update(wdr=est, wdr_lo=np.percentile(bs, 2.5), wdr_hi=np.percentile(bs, 97.5))
    start = np.array([t[0][0] for t in trajs])
    row["model_based_value"] = float(policy_value(P, mdp.T, mdp.R, mdp.gamma, mdp.sa > 0)[1][start].mean())
    return row


def action_distribution(P: np.ndarray, states: np.ndarray, n_bins: int) -> pd.DataFrame:
    """주어진 결정 시점들에서 정책이 고르는 action의 평균 분포 (행 = 수액 bin, 열 = 승압제 bin)."""
    return pd.DataFrame(P[states].mean(0).reshape(n_bins, n_bins), index=pd.RangeIndex(n_bins, name="fluid_bin"),
                        columns=pd.RangeIndex(n_bins, name="vaso_bin"))


def observed_distribution(df: pd.DataFrame, n_bins: int) -> pd.DataFrame:
    d = pd.crosstab(df.fluid_bin, df.vaso_bin, normalize=True).reindex(index=range(n_bins), columns=range(n_bins), fill_value=0.0)
    d.index.name, d.columns.name = "fluid_bin", "vaso_bin"
    return d


def expected_bins(P: np.ndarray, states: np.ndarray, n_bins: int) -> tuple[np.ndarray, np.ndarray]:
    """결정 시점별 정책의 기대 수액 bin, 기대 승압제 bin."""
    a = np.arange(P.shape[1])
    return P[states] @ (a // n_bins), P[states] @ (a % n_bins)


# ------------------------------------------------------------------ 4. 전체 실행
def run(grid: pd.DataFrame, labels: pd.DataFrame, static: pd.DataFrame, splits_frame: pd.DataFrame, out: Path,
        log: Callable[[str], None] = print, n_boot: int | None = None, cf_assign: pd.Series | None = None,
        config: dict | None = None) -> dict:
    """Task 4 전체. 출력: out/rl/*.csv·json, out/figures/rl_*.png, out/cache/rl_transitions.parquet (환자 단위, 공유 금지)."""
    cfg = config or load_config()
    out = Path(out); rdir, fdir, cdir = out / "rl", out / "figures", out / "cache"
    for d in (rdir, fdir, cdir):
        d.mkdir(parents=True, exist_ok=True)
    n_boot = n_boot or cfg["evaluation"]["n_bootstrap"]
    rng = np.random.default_rng(cfg["seed"])
    blocks, flow = build_trajectories(grid, labels, static, splits_frame, cfg)
    flow.to_csv(rdir / "cohort_flow.csv", index=False)
    m = solve(blocks, cfg)
    b, nb = m.b, m.n_bins
    tr, va, te = (b[b.split == s] for s in ("train", "validation", "test"))
    hold = b[b.split != "train"]

    # ---- 상태 변수 요약 (대입 전 결측률, train)
    svar = pd.DataFrame({"variable": m.state_cols,
                         "block_summary": [cfg["state_variables"].get(c, "previous block dose") for c in m.state_cols],
                         "missing_before_imputation_train": [float(tr[c].isna().mean()) for c in m.state_cols]})
    svar.to_csv(rdir / "state_variables.csv", index=False)

    # ---- 정책 계열: 의사(τ=∞) … 탐욕. τ는 validation ESS 기준으로 고른다.
    taus = [float(t) for t in cfg["regularized_policy"]["taus"]]
    P_greedy = greedy_policy(m.pi, m.n_actions, cfg["mdp"]["greedy_epsilon"])
    rows = []
    for split_name, df in (("validation", va), ("test", te)):
        for tau in taus:
            P = regularized_policy(m.mu, m.Q, m.allowed, tau)
            rows.append({"split": split_name, "policy": "clinician (estimated)" if np.isinf(tau) else f"regularized tau={tau:g}",
                         "tau": tau, **evaluate_policy(df, P, m, rng, n_boot)})
        rows.append({"split": split_name, "policy": "greedy AI (eps=0.01)", "tau": 0.0, **evaluate_policy(df, P_greedy, m, rng, n_boot)})
    frontier = pd.DataFrame(rows)
    frontier["ess_fraction"] = frontier.ess / frontier.trajectories
    val = frontier[(frontier.split == "validation") & (frontier.tau > 0) & np.isfinite(frontier.tau)]
    ok = val[val.ess_fraction >= cfg["regularized_policy"]["min_ess_fraction"]]
    tau_sel = float(ok.tau.min()) if len(ok) else float(val.tau.max())
    frontier["selected"] = frontier.tau.eq(tau_sel)
    frontier.to_csv(rdir / "ope_policy_frontier.csv", index=False)
    P_sel = regularized_policy(m.mu, m.Q, m.allowed, tau_sel)
    observed = {s: float(_observed_return(df, m.gamma)) for s, df in (("validation", va), ("test", te))}
    log(f"선택된 tau = {tau_sel:g} (validation ESS 비율 ≥ {cfg['regularized_policy']['min_ess_fraction']})")
    log(frontier.round(3).to_string())

    # ---- action 분포와 의사 비교 (test)
    dist = {"clinician": observed_distribution(te, nb), "greedy_ai": action_distribution(P_greedy, te.state.to_numpy(), nb),
            "regularized_ai": action_distribution(P_sel, te.state.to_numpy(), nb)}
    for k, d in dist.items():
        d.to_csv(rdir / f"action_distribution_{k}.csv")
    agree = pd.DataFrame([{"split": s, "decisions": len(df), "exact_action": (df.action == df.ai_action).mean(),
                           "fluid_bin": (df.fluid_bin == df.ai_fluid_bin).mean(), "vaso_bin": (df.vaso_bin == df.ai_vaso_bin).mean(),
                           "ai_more_vaso": (df.ai_vaso_bin > df.vaso_bin).mean(), "ai_less_vaso": (df.ai_vaso_bin < df.vaso_bin).mean(),
                           "ai_more_fluid": (df.ai_fluid_bin > df.fluid_bin).mean(), "ai_less_fluid": (df.ai_fluid_bin < df.fluid_bin).mean()}
                          for s, df in (("validation", va), ("test", te))])
    agree.to_csv(rdir / "agreement_greedy_vs_clinician.csv", index=False)
    sev = _by_severity(te, P_sel, nb); sev.to_csv(rdir / "policy_by_lactate_quartile.csv")

    # ---- 보상 민감도: 같은 전이·허용 action에 중간 보상을 더해 다시 푼다 (Raghu 2017 형식)
    shaped = _shaped_reward(b, m.n_states)
    T2, R2, _, _ = estimate_mdp(b.assign(reward2=shaped)[b.split == "train"], m.n_states, m.n_actions, cfg["mdp"]["min_action_count"], "reward2")
    pi2, _, _ = policy_iteration(m.T, R2, m.allowed, m.gamma)
    a2 = pi2[hold.state]
    reward_sens = pd.DataFrame([
        {"reward": "terminal only (main)", "mean_vaso_bin": hold.ai_vaso_bin.mean(), "mean_fluid_bin": hold.ai_fluid_bin.mean(),
         "agree_vaso_bin": (hold.vaso_bin == hold.ai_vaso_bin).mean(), "agree_fluid_bin": (hold.fluid_bin == hold.ai_fluid_bin).mean(), "same_action_as_main": 1.0},
        {"reward": "terminal + lactate/MAP shaping", "mean_vaso_bin": (a2 % nb).mean(), "mean_fluid_bin": (a2 // nb).mean(),
         "agree_vaso_bin": (hold.vaso_bin == a2 % nb).mean(), "agree_fluid_bin": (hold.fluid_bin == a2 // nb).mean(),
         "same_action_as_main": (a2 == hold.ai_action).mean()},
        {"reward": "clinicians (observed)", "mean_vaso_bin": hold.vaso_bin.mean(), "mean_fluid_bin": hold.fluid_bin.mean()}])
    reward_sens.to_csv(rdir / "reward_sensitivity.csv", index=False)

    # ---- 설계 민감도 (validation만) · seed 안정성 (validation + test 결정)
    design = _design_sensitivity(blocks, cfg, rng, n_boot); design.to_csv(rdir / "design_sensitivity_validation.csv", index=False)
    stab = _seed_stability(blocks, cfg); stab.to_csv(rdir / "seed_stability.csv", index=False)

    # ---- 용량 차이 vs 사망률 (관찰 연관, 인과 아님). 환자 단위 행은 cache에만 둔다.
    vmid = _bin_medians(tr.ne_eq.to_numpy(), tr.vaso_bin.to_numpy(), nb); fmid = _bin_medians(tr.fluid_ml.to_numpy(), tr.fluid_bin.to_numpy(), nb)
    u = hold.assign(vaso_diff=hold.ne_eq - vmid[hold.ai_vaso_bin], fluid_diff=hold.fluid_ml - fmid[hold.ai_fluid_bin])
    ucurve = u.groupby("stay_id").agg(vaso_diff=("vaso_diff", "mean"), fluid_diff=("fluid_diff", "mean"), death=("death_adm", "first"))
    ucurve.to_csv(cdir / "rl_dose_difference_by_stay.csv")
    b.to_parquet(cdir / "rl_transitions.parquet", index=False)

    by_ph = None
    if cf_assign is not None:
        by_ph = _by_phenotype(hold, cf_assign, P_sel, nb); by_ph.to_csv(rdir / "policy_by_cf_phenotype.csv")

    te_row = frontier[(frontier.split == "test")].set_index("tau")
    defs = {
        "source": "Task 1 final41 (team folder HSE_Task1/data): grid, labels, static, patient_splits",
        "cohort_trajectories": int(b.stay_id.nunique()), "cohort_patients": int(b.subject_id.nunique()),
        "trajectories_by_split": b.groupby("split").stay_id.nunique().to_dict(), "transitions": int(len(b)),
        "train_transitions": int(len(tr)), "mortality_cohort": float(b.groupby("stay_id").death_adm.first().mean()),
        "decision_interval_hours": cfg["mdp"]["step_hours"],
        "window": f"[onset-{cfg['cohort']['before_onset_hours']}h, onset+{cfg['cohort']['after_onset_hours']}h] within ICU stay",
        "states": m.n_states, "terminal_states": ["survived to hospital discharge", "in-hospital death"], "state_variables": m.state_cols,
        "actions": m.n_actions, "fluid_bin_edges_ml_per_4h": m.fluid_edges.round(1).tolist(),
        "ne_eq_bin_edges_mcg_kg_min": m.vaso_edges.round(3).tolist(),
        "reward": f"terminal +{cfg['mdp']['terminal_reward']:g} survival / -{cfg['mdp']['terminal_reward']:g} in-hospital death, 0 otherwise",
        "gamma": m.gamma, "min_action_count": cfg["mdp"]["min_action_count"], "supported_state_actions": int(m.allowed[:m.n_states].sum()),
        "share_of_clinician_decisions_supported": {s: float(m.allowed[df.state, df.action].mean()) for s, df in (("train", tr), ("validation", va), ("test", te))},
        "solver": "policy iteration on the empirical MDP", "selected_tau": tau_sel,
        "observed_return": observed,
        "test_selected_policy": {k: float(te_row.loc[tau_sel, k]) for k in ("wis", "wis_lo", "wis_hi", "ess", "wdr", "wdr_lo", "wdr_hi", "prob_of_clinician_action")},
        "test_greedy_policy": {k: float(te_row.loc[0.0, k]) for k in ("wis", "wis_lo", "wis_hi", "ess", "wdr", "wdr_lo", "wdr_hi")},
        "agreement_test": agree[agree.split == "test"].drop(columns="split").iloc[0].to_dict(),
    }
    (rdir / "mdp_definition.json").write_text(json.dumps(defs, ensure_ascii=False, indent=2, default=float), encoding="utf-8")

    fig_actions(dist, m, fdir / "rl_action_heatmaps.png")
    fig_frontier(frontier, observed, fdir / "rl_ope_frontier.png")
    fig_severity(sev, fdir / "rl_actions_by_severity.png")
    fig_ucurve(ucurve, fdir / "rl_dose_difference_mortality.png")
    fig_sensitivity(reward_sens, stab, fdir / "rl_robustness.png")
    for name, t in (("cohort", flow), ("agreement", agree), ("reward sensitivity", reward_sens), ("design sensitivity", design), ("seed stability", stab)):
        log(f"[{name}]\n{t.round(3).to_string()}")
    return {"definition": defs, "frontier": frontier, "agreement": agree, "reward_sensitivity": reward_sens, "design": design,
            "stability": stab, "by_phenotype": by_ph, "mdp": m}


# ------------------------------------------------------------------ 보조 분석
def _observed_return(df: pd.DataFrame, gamma: float) -> float:
    return float(np.mean([(g.reward.to_numpy() * gamma ** np.arange(len(g))).sum() for _, g in df.groupby("stay_id")]))


def _shaped_reward(b: pd.DataFrame, n_states: int) -> np.ndarray:
    """r_t = −2·tanh(Δlactate) + tanh((MAP_{t+1} − 65)/10). 마지막 전이는 terminal ±100 그대로."""
    nxt_lac = b.groupby("stay_id").lactate.shift(-1); nxt_map = b.groupby("stay_id")["map"].shift(-1)
    r = -2 * np.tanh((nxt_lac - b.lactate).fillna(0)) + np.tanh(((nxt_map - 65) / 10).fillna(0))
    return np.where(b.next_state >= n_states, b.reward, r)


def _bin_medians(values: np.ndarray, bins: np.ndarray, n_bins: int) -> np.ndarray:
    return np.array([0.0] + [float(np.median(values[bins == i])) if (bins == i).any() else np.nan for i in range(1, n_bins)])


def _by_severity(te: pd.DataFrame, P_sel: np.ndarray, n_bins: int) -> pd.DataFrame:
    """test 결정을 블록 lactate 사분위로 나눠 의사·탐욕 AI·선택된 정책의 평균 용량 bin을 비교."""
    ef, ev = expected_bins(P_sel, te.state.to_numpy(), n_bins)
    d = te.assign(reg_fluid=ef, reg_vaso=ev, lac_q=pd.qcut(te.lactate, 4, labels=["Q1 (lowest)", "Q2", "Q3", "Q4 (highest)"]))
    return d.groupby("lac_q", observed=True).agg(decisions=("state", "size"), lactate_median=("lactate", "median"),
                                                  clin_vaso=("vaso_bin", "mean"), greedy_vaso=("ai_vaso_bin", "mean"), reg_vaso=("reg_vaso", "mean"),
                                                  clin_fluid=("fluid_bin", "mean"), greedy_fluid=("ai_fluid_bin", "mean"), reg_fluid=("reg_fluid", "mean"))


def _by_phenotype(hold: pd.DataFrame, cf_assign: pd.Series, P_sel: np.ndarray, n_bins: int) -> pd.DataFrame:
    """validation + test 결정을 Task 3 표현형으로 나눠 의사·탐욕 AI·선택된 정책의 평균 용량 bin을 비교 (기술 통계, 성능 평가 아님)."""
    ef, ev = expected_bins(P_sel, hold.state.to_numpy(), n_bins)
    h = hold.assign(reg_fluid=ef, reg_vaso=ev, phenotype=hold.stay_id.map(cf_assign)).dropna(subset=["phenotype"])
    out = h.groupby("phenotype").agg(trajectories=("stay_id", "nunique"), decisions=("state", "size"),
                                     clin_vaso=("vaso_bin", "mean"), greedy_vaso=("ai_vaso_bin", "mean"), reg_vaso=("reg_vaso", "mean"),
                                     clin_fluid=("fluid_bin", "mean"), greedy_fluid=("ai_fluid_bin", "mean"), reg_fluid=("reg_fluid", "mean"))
    out["agree_vaso_bin"] = h.groupby("phenotype").apply(lambda d: (d.vaso_bin == d.ai_vaso_bin).mean())
    out["agree_fluid_bin"] = h.groupby("phenotype").apply(lambda d: (d.fluid_bin == d.ai_fluid_bin).mean())
    out["mortality"] = h.groupby("phenotype").apply(lambda d: d.groupby("stay_id").death_adm.first().mean())
    return out


def _design_sensitivity(blocks: pd.DataFrame, cfg: dict, rng: np.random.Generator, n_boot: int) -> pd.DataFrame:
    """설계 선택(상태 수·action 수·직전 용량 포함)별 validation 지표. test는 보지 않는다."""
    rows = []
    for v in cfg["design_sensitivity"]:
        mv = solve(blocks, cfg, n_states=v["n_states"], n_bins=v["n_dose_bins"], prev_dose=v["previous_dose_in_state"])
        va = mv.b[mv.b.split == "validation"]
        nll = float(-np.log(mv.mu[va.state, va.action]).mean())
        g = evaluate_policy(va, greedy_policy(mv.pi, mv.n_actions, cfg["mdp"]["greedy_epsilon"]), mv, rng, max(50, n_boot // 5), with_wdr=False)
        r50 = evaluate_policy(va, regularized_policy(mv.mu, mv.Q, mv.allowed, 50.0), mv, rng, max(50, n_boot // 5), with_wdr=False)
        rows.append({"variant": v["name"], "states": v["n_states"], "actions": mv.n_actions, "supported_state_actions": int(mv.allowed[:mv.n_states].sum()),
                     "clinician_action_nll_validation": nll, "clinician_action_supported_validation": float(mv.allowed[va.state, va.action].mean()),
                     "greedy_ess_validation": g["ess"], "greedy_agree_vaso": float((va.vaso_bin == va.ai_vaso_bin).mean()),
                     "greedy_agree_fluid": float((va.fluid_bin == va.ai_fluid_bin).mean()), "tau50_ess_validation": r50["ess"], "tau50_wis_validation": r50["wis"]})
    return pd.DataFrame(rows)


def _seed_stability(blocks: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """KMeans seed만 바꿔 다시 풀었을 때, 같은 결정 시점에 대한 탐욕 정책 권고가 얼마나 같은지 (validation + test)."""
    recs = {}
    for s in cfg["evaluation"]["stability_seeds"]:
        mv = solve(blocks, cfg, seed=s); h = mv.b[mv.b.split != "train"]
        recs[s] = (h.ai_vaso_bin.to_numpy(), h.ai_fluid_bin.to_numpy(), float(h.ai_vaso_bin.mean()), float(h.ai_fluid_bin.mean()))
    seeds, rows = list(recs), []
    for i, s1 in enumerate(seeds):
        for s2 in seeds[i + 1:]:
            rows.append({"seed_a": s1, "seed_b": s2, "same_vaso_bin": float((recs[s1][0] == recs[s2][0]).mean()),
                         "same_fluid_bin": float((recs[s1][1] == recs[s2][1]).mean()),
                         "vaso_within_1_bin": float((np.abs(recs[s1][0] - recs[s2][0]) <= 1).mean()),
                         "fluid_within_1_bin": float((np.abs(recs[s1][1] - recs[s2][1]) <= 1).mean()),
                         "mean_vaso_bin_a": recs[s1][2], "mean_vaso_bin_b": recs[s2][2], "mean_fluid_bin_a": recs[s1][3], "mean_fluid_bin_b": recs[s2][3]})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ figures (슬라이드용, 영어)
def _bin_labels(edges: np.ndarray) -> list[str]:
    e = [f"{x:.3g}" for x in edges]
    return ["0"] + [f"0–{e[0]}"] + [f"{e[i]}–{e[i + 1]}" for i in range(len(e) - 1)] + [f">{e[-1]}"]


def fig_actions(dist: dict, m: SimpleNamespace, path: Path) -> None:
    titles = {"clinician": "Clinicians (observed)", "regularized_ai": "Clinician-regularized policy", "greedy_ai": "Greedy MDP policy"}
    vmax = max(d.to_numpy().max() for d in dist.values()) * 100
    fig, axes = plt.subplots(1, 3, figsize=(17.5, 4.8), gridspec_kw={"wspace": 0.32})
    for ax, k in zip(axes, ("clinician", "regularized_ai", "greedy_ai")):
        d = dist[k].to_numpy() * 100
        im = ax.imshow(d, cmap="Blues", vmin=0, vmax=vmax, origin="lower")
        for i in range(m.n_bins):
            for j in range(m.n_bins):
                ax.text(j, i, f"{d[i, j]:.1f}", ha="center", va="center", fontsize=8, color="white" if d[i, j] > vmax * 0.55 else INK)
        ax.set_xticks(range(m.n_bins), _bin_labels(m.vaso_edges), fontsize=8); ax.set_yticks(range(m.n_bins), _bin_labels(m.fluid_edges), fontsize=8)
        ax.set_xlabel("Vasopressor: max NE-equivalent (mcg/kg/min)"); ax.set_ylabel("IV fluid per 4 h (mL)"); ax.set_title(titles[k]); ax.grid(False)
    fig.colorbar(im, ax=axes, fraction=0.02, pad=0.02).set_label("% of 4-hour decisions (test)")
    fig.savefig(path); plt.close(fig)


def fig_frontier(fr: pd.DataFrame, observed: dict, path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
    order = fr[fr.split == "test"].sort_values("tau", ascending=False).reset_index(drop=True)
    ticks = ["clinician" if np.isinf(t) else ("greedy" if t == 0 else f"τ={t:g}") for t in order.tau]
    for split, color, off in (("validation", MUTED, -0.08), ("test", C_AI, 0.08)):
        d = fr[fr.split == split].sort_values("tau", ascending=False).reset_index(drop=True); x = np.arange(len(d)) + off
        axes[0].plot(x, d.ess_fraction * 100, marker="o", color=color, label=split)
        axes[1].errorbar(x, d.wis, yerr=[d.wis - d.wis_lo, d.wis_hi - d.wis], marker="o", linestyle="none", color=color, capsize=3, label=f"{split} (WIS, 95% CI)")
    k = int(np.where(order.selected)[0][0])
    for ax in axes:
        ax.axvspan(k - 0.4, k + 0.4, color=C_REG, alpha=0.15, label="selected on validation")
        ax.set_xticks(range(len(ticks)), ticks, fontsize=8); ax.set_xlabel("Policy: from clinicians (left) to the greedy MDP policy (right)"); ax.grid(axis="x", visible=False)
    axes[1].axhline(observed["test"], color=C_CLIN, linestyle="--", linewidth=1, label="observed clinician return (test)")
    axes[1].set_ylim(-105, 105)
    axes[0].set_ylabel("Effective sample size (% of trajectories)"); axes[0].set_title("Evidence runs out as the policy departs from clinicians")
    axes[1].set_ylabel("Estimated return (−100 death … +100 survival)"); axes[1].set_title("Off-policy value estimate")
    axes[0].legend(fontsize=8); axes[1].legend(fontsize=8)
    fig.savefig(path); plt.close(fig)


def fig_severity(sev: pd.DataFrame, path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4)); x = np.arange(len(sev))
    for ax, key, title in ((axes[0], "vaso", "Vasopressor dose bin"), (axes[1], "fluid", "IV fluid dose bin")):
        for off, col, color, lab in ((-0.27, f"clin_{key}", C_CLIN, "Clinicians"), (0, f"reg_{key}", C_REG, "Clinician-regularized policy"), (0.27, f"greedy_{key}", C_AI, "Greedy MDP policy")):
            ax.bar(x + off, sev[col], width=0.26, color=color, label=lab)
        ax.set_xticks(x, sev.index); ax.set_xlabel("Lactate quartile in the 4-h block (test)"); ax.set_ylabel("Mean dose bin (0–4)"); ax.set_title(title); ax.grid(axis="x", visible=False)
    axes[0].legend(fontsize=8)
    fig.savefig(path); plt.close(fig)


def fig_ucurve(u: pd.DataFrame, path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for ax, col, xl in ((axes[0], "vaso_diff", "Given − recommended NE-eq (mcg/kg/min), mean per stay"), (axes[1], "fluid_diff", "Given − recommended IV fluid (mL per 4 h), mean per stay")):
        d = u[[col, "death"]].dropna(); q = pd.qcut(d[col], 8, duplicates="drop")
        g = d.groupby(q, observed=True).agg(x=(col, "median"), m=("death", "mean"), n=("death", "size"))
        ax.errorbar(g.x, g.m * 100, yerr=1.96 * np.sqrt(g.m * (1 - g.m) / g.n) * 100, marker="o", color=INK, capsize=3)
        ax.axvline(0, color=MUTED, linestyle="--", linewidth=1); ax.set_xlabel(xl); ax.set_ylabel("In-hospital mortality (%)")
    fig.suptitle("Mortality vs. deviation from the greedy policy (validation + test) — association only, confounded by severity", x=0.01, ha="left", fontsize=11)
    fig.savefig(path); plt.close(fig)


def fig_sensitivity(rs: pd.DataFrame, stab: pd.DataFrame, path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    same = float(rs.same_action_as_main.iloc[1]) * 100
    axes[0].bar(["Same action with\nshaped reward", "Same vasopressor\nbin across seeds", "Same fluid bin\nacross seeds"],
                [same, stab.same_vaso_bin.mean() * 100, stab.same_fluid_bin.mean() * 100], color=[C_AI, C_CLIN, C_CLIN])
    axes[0].set_ylabel("% of held-out decisions"); axes[0].set_ylim(0, 100); axes[0].set_title("How stable is the greedy recommendation?"); axes[0].grid(axis="x", visible=False)
    r = rs.set_index("reward"); x = np.arange(len(r))
    axes[1].bar(x - 0.2, r.mean_vaso_bin, width=0.38, color=C_AI, label="Vasopressor bin"); axes[1].bar(x + 0.2, r.mean_fluid_bin, width=0.38, color=C_CLIN, label="IV fluid bin")
    axes[1].set_xticks(x, ["Terminal reward\n(main)", "Terminal +\nlactate/MAP shaping", "Clinicians\n(observed)"]); axes[1].set_ylabel("Mean dose bin (0–4)")
    axes[1].set_title("Reward design changes the recommended intensity"); axes[1].legend(fontsize=8); axes[1].grid(axis="x", visible=False)
    fig.savefig(path); plt.close(fig)
