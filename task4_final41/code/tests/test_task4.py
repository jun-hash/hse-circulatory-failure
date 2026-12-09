"""Task 4 핵심 함수의 합성 데이터 테스트. `python tests/test_task4.py` 또는 `pytest -q tests`."""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd

from src.tasks import task4_policy as t4


def _toy_mdp():
    """상태 0에서 action 1이 생존(+100), action 0이 사망(-100)으로 가는 2-action MDP. terminal = 상태 1, 2."""
    T = np.zeros((3, 2, 3)); T[0, 1, 1] = 1; T[0, 0, 2] = 1
    R = np.array([[-100.0, 100.0], [0, 0], [0, 0]])
    allowed = np.array([[True, True], [True, False], [True, False]])
    return T, R, allowed


def test_policy_iteration_picks_better_action():
    T, R, allowed = _toy_mdp()
    pi, V, Q = t4.policy_iteration(T, R, allowed, 0.99)
    assert pi[0] == 1 and np.isclose(V[0], 100) and np.isclose(Q[0, 0], -100)


def test_policy_iteration_respects_support():
    T, R, allowed = _toy_mdp(); allowed[0, 1] = False
    pi, V, _ = t4.policy_iteration(T, R, allowed, 0.99)
    assert pi[0] == 0 and np.isclose(V[0], -100)


def test_dose_bins_zero_is_no_treatment_and_edges_from_train_only():
    v = np.array([0, 1, 2, 3, 4, 1000.0]); train = np.array([1, 1, 1, 1, 1, 0], bool)
    b, edges = t4.dose_bins(v, train, 5)
    assert b[0] == 0 and b[1] == 1 and b[4] == 4 and b[5] == 4 and edges.max() < 5


def test_regularized_policy_limits():
    T, R, allowed = _toy_mdp(); _, _, Q = t4.policy_iteration(T, R, allowed, 0.99)
    mu = np.array([[0.7, 0.3], [0.5, 0.5], [0.5, 0.5]])
    assert np.allclose(t4.regularized_policy(mu, Q, allowed, np.inf), mu)
    P = t4.regularized_policy(mu, Q, allowed, 1.0)
    assert np.allclose(P.sum(1), 1) and P[0, 1] > 0.999
    assert t4.regularized_policy(mu, Q, allowed, 200.0)[0, 1] > mu[0, 1]


def _toy_frame(n=40, seed=0):
    rng = np.random.default_rng(seed); rows = []
    for i in range(n):
        dead = int(rng.random() < 0.4)
        for t in range(3):
            rows.append({"stay_id": i, "subject_id": i // 2, "step": t, "state": int(rng.integers(0, 2)), "action": int(rng.integers(0, 2)),
                         "reward": (100.0 if not dead else -100.0) if t == 2 else 0.0})
    return pd.DataFrame(rows)


def test_wis_of_behavior_policy_equals_observed_return():
    df = _toy_frame()
    mu = np.array([[0.5, 0.5], [0.4, 0.6], [1, 0], [1, 0]])
    m = t4.SimpleNamespace(mu=mu, gamma=0.99, T=np.zeros((4, 2, 4)), R=np.zeros((4, 2)), sa=np.ones((4, 2)))
    r = t4.evaluate_policy(df, mu, m, np.random.default_rng(0), 50, with_wdr=False)
    assert np.isclose(r["wis"], t4._observed_return(df, 0.99)) and np.isclose(r["ess"], r["trajectories"])


def test_bootstrap_resamples_whole_patients():
    subj = np.array([1, 1, 2, 3, 3, 3])
    for idx in t4._subject_resamples(subj, np.random.default_rng(0), 20):
        s = subj[idx]
        assert all((s == u).sum() % (subj == u).sum() == 0 for u in np.unique(s))


def test_trajectories_keep_missing_urine_and_use_train_only_splits():
    cfg = t4.load_config()
    t0 = pd.Timestamp("2100-01-01 00:00")
    ts = [t0 + pd.Timedelta(hours=h) for h in range(1, 13)]
    g = pd.DataFrame({"stay_id": 1, "timestamp": ts, "fluid_ml": 10.0, "ne_eq": 0.1})
    for v in cfg["state_variables"]:
        g[v] = 1.0
    g["urine_ml"] = np.nan                                    # 소변 기록 없음 → 블록 합계도 NaN이어야 한다
    labels = pd.DataFrame({"stay_id": 1, "first_onset": [ts[3]] * 12})
    static = pd.DataFrame({"stay_id": [1], "subject_id": [7], "hadm_id": [70], "intime": [t0], "outtime": [ts[-1]],
                           "death_adm": [0], "death_record_conflict": [False], "age": [60]})
    splits = pd.DataFrame({"subject_id": [7], "split": ["train"]})
    b, flow = t4.build_trajectories(g, labels, static, splits, cfg)
    assert b.urine_ml.isna().all() and len(b) == 3 and np.isclose(b.fluid_ml.iloc[0], 40.0)
    assert b.prev_fluid_ml.iloc[0] == 0 and np.isclose(b.prev_fluid_ml.iloc[1], 40.0) and flow.stays.iloc[-1] == 1


def test_unseen_state_action_gets_state_value_not_zero():
    T, R, _ = _toy_mdp()
    seen = np.array([[False, True], [False, False], [False, False]])      # 상태 0의 action 0은 train에서 본 적 없음
    P = np.array([[0.5, 0.5], [1, 0], [1, 0]])
    Q, V = t4.policy_value(P, T, R, 0.99, seen)
    assert np.isclose(V[0], 100) and np.isclose(Q[0, 0], V[0])


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t(); print("ok", t.__name__)
    print(f"{len(tests)} passed")
