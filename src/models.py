"""Model definitions: baselines, linear models, LightGBM and a GRU.

Every model predicts, for each horizon h in {30, 60} minutes:
  r{h}: number of available bikes at t+h   (regression)
  p{h}: probability of <= 2 bikes at t+h    (near-empty classification)
"""
import numpy as np
import pandas as pd

from config import HORIZONS, SEED

BASE = ["bikes", "cap", "fill", "age_steps"]
LAGS = ["lag1", "lag2", "lag3", "lag6", "d10", "d30", "d60", "roll_mean60", "roll_std60"]
TIME = ["tod_sin", "tod_cos", "hour", "dow", "daytype"]
STATIC = ["loc_type", "dist_mrt_m", "n_neighbors", "lat", "lon"]
NBR = ["nbr_fill", "nbr_d30", "nbr_empty_frac", "nbr_bikes"]
PROF = ["prof_bikes_now", "prof_empty_now"] + [f"prof_{k}_{h}" for h in HORIZONS for k in ("bikes", "empty")]
WEATHER = ["precip_mm", "temp_c", "rain_3h"]


def feature_set(name, columns):
    full = BASE + LAGS + TIME + STATIC + NBR + PROF + [w for w in WEATHER if w in columns]
    sets = {
        "full": full,
        "no_nbr": [f for f in full if f not in NBR],
        "no_prof": [f for f in full if f not in PROF],
        "no_weather": [f for f in full if f not in WEATHER],
        "basic": BASE + LAGS + TIME,
    }
    return sets[name]


# ---------- baselines ----------

def predict_persistence(df):
    out = pd.DataFrame(index=df.index)
    for h in HORIZONS:
        out[f"r{h}"] = df["bikes"]
        # monotone score: fewer bikes now -> more likely empty later (used for PR-AUC)
        out[f"p{h}"] = 1.0 / (1.0 + df["bikes"])
    return out


def predict_hist_avg(df):
    out = pd.DataFrame(index=df.index)
    for h in HORIZONS:
        out[f"r{h}"] = df[f"prof_bikes_{h}"].fillna(df["bikes"])
        out[f"p{h}"] = df[f"prof_empty_{h}"].fillna(0.0)
    return out


# ---------- linear ----------

class LinearModel:
    """Ridge regression on the change in bikes, logistic regression for near-empty."""

    def __init__(self, feats):
        self.feats = feats

    def _X(self, df):
        X = df[self.feats].astype("float64")
        return ((X.fillna(self.med) - self.mu) / self.sd).to_numpy()

    def fit(self, df, max_rows=600_000):
        from sklearn.linear_model import LogisticRegression, Ridge
        d = df.sample(min(len(df), max_rows), random_state=SEED)
        X = d[self.feats].astype("float64")
        self.med = X.median()
        X = X.fillna(self.med)
        self.mu, self.sd = X.mean(), X.std().replace(0, 1)
        Xs = ((X - self.mu) / self.sd).to_numpy()
        self.reg, self.clf = {}, {}
        for h in HORIZONS:
            m = d[f"y{h}"].notna().to_numpy()
            self.reg[h] = Ridge(alpha=1.0).fit(Xs[m], (d[f"y{h}"] - d["bikes"]).to_numpy()[m])
            self.clf[h] = LogisticRegression(max_iter=300, C=1.0).fit(Xs[m], d[f"empty{h}"].to_numpy()[m])
        return self

    def predict(self, df):
        """Plain numpy prediction, so saved models load without matching sklearn versions."""
        if not hasattr(self, "W"):
            self._export()
        X = self._X(df)
        out = pd.DataFrame(index=df.index)
        for h in HORIZONS:
            d = X @ self.W[h]["reg"] + self.B[h]["reg"]
            z = X @ self.W[h]["clf"] + self.B[h]["clf"]
            out[f"r{h}"] = np.clip(df["bikes"].to_numpy() + d, 0, df["cap"].to_numpy())
            out[f"p{h}"] = 1.0 / (1.0 + np.exp(-z))
        return out

    def _export(self):
        self.W = {h: {"reg": np.asarray(self.reg[h].coef_, float).ravel(),
                      "clf": np.asarray(self.clf[h].coef_, float).ravel()} for h in HORIZONS}
        self.B = {h: {"reg": float(np.ravel(self.reg[h].intercept_)[0]),
                      "clf": float(np.ravel(self.clf[h].intercept_)[0])} for h in HORIZONS}

    def save_json(self, path):
        import json
        self._export()
        d = {"feats": self.feats, "med": self.med.tolist(), "mu": self.mu.tolist(), "sd": self.sd.tolist(),
             "W": {h: {k: v.tolist() for k, v in w.items()} for h, w in self.W.items()}, "B": self.B}
        open(path, "w").write(json.dumps(d))

    @classmethod
    def load_json(cls, path):
        import json
        d = json.loads(open(path).read())
        m = cls(d["feats"])
        m.med, m.mu, m.sd = (pd.Series(d[k], index=d["feats"]) for k in ("med", "mu", "sd"))
        m.W = {h: {k: np.array(v) for k, v in w.items()} for h, w in d["W"].items()}
        m.B = d["B"]
        return m


# ---------- LightGBM ----------

class LGBModel:
    def __init__(self, feats, objective="l1", rounds=500, lr=0.1, leaves=63):
        self.feats, self.objective, self.rounds, self.lr, self.leaves = feats, objective, rounds, lr, leaves

    def _params(self, objective):
        return dict(objective=objective, learning_rate=self.lr, num_leaves=self.leaves,
                    min_data_in_leaf=200, feature_fraction=0.8, bagging_fraction=0.5, bagging_freq=1,
                    lambda_l2=1.0, seed=SEED, verbose=-1, num_threads=0)

    def fit(self, train, val):
        import lightgbm as lgb
        self.reg, self.clf, self.best = {}, {}, {}
        self.cats = [c for c in ["loc_type"] if c in self.feats]
        for h in HORIZONS:
            tr, va = train[train[f"y{h}"].notna()], val[val[f"y{h}"].notna()]
            # regression target: change in bikes (more stable across station sizes)
            dtr = lgb.Dataset(tr[self.feats], tr[f"y{h}"] - tr["bikes"], categorical_feature=self.cats)
            dva = lgb.Dataset(va[self.feats], va[f"y{h}"] - va["bikes"], reference=dtr)
            self.reg[h] = lgb.train(self._params(self.objective), dtr, self.rounds, valid_sets=[dva],
                                    callbacks=[lgb.early_stopping(50, verbose=False)])
            ctr = lgb.Dataset(tr[self.feats], tr[f"empty{h}"], categorical_feature=self.cats)
            cva = lgb.Dataset(va[self.feats], va[f"empty{h}"], reference=ctr)
            self.clf[h] = lgb.train(self._params("binary"), ctr, self.rounds, valid_sets=[cva],
                                    callbacks=[lgb.early_stopping(50, verbose=False)])
            self.best[h] = (self.reg[h].best_iteration, self.clf[h].best_iteration)
        return self

    def predict(self, df):
        out = pd.DataFrame(index=df.index)
        for h in HORIZONS:
            d = self.reg[h].predict(df[self.feats], num_iteration=self.reg[h].best_iteration)
            out[f"r{h}"] = np.clip(df["bikes"].to_numpy() + d, 0, df["cap"].to_numpy())
            out[f"p{h}"] = self.clf[h].predict(df[self.feats], num_iteration=self.clf[h].best_iteration)
        return out

    def save(self, prefix):
        for h in HORIZONS:
            self.reg[h].save_model(f"{prefix}_reg{h}.txt")
            self.clf[h].save_model(f"{prefix}_clf{h}.txt")

    @classmethod
    def load(cls, prefix, feats):
        import lightgbm as lgb
        m = cls(feats)
        m.reg = {h: lgb.Booster(model_file=f"{prefix}_reg{h}.txt") for h in HORIZONS}
        m.clf = {h: lgb.Booster(model_file=f"{prefix}_clf{h}.txt") for h in HORIZONS}
        return m


# ---------- GRU ----------

SEQ_LEN = 12  # 2 hours of 10-minute steps
SEQ_FEATS = ["fill", "nbr_fill", "nbr_empty_frac", "age_steps"]
CTX_FEATS = ["tod_sin", "tod_cos", "daytype", "cap", "dist_mrt_m"] + PROF


def make_sequences(df):
    """For every row with SEQ_LEN contiguous previous steps, return (seq, ctx, row index)."""
    df = df.sort_values(["sno", "ts"])
    seq_parts, ctx_parts, idx_parts = [], [], []
    for _, g in df.groupby("sno", sort=False):
        if len(g) < SEQ_LEN:
            continue
        ts = g["ts"].to_numpy()
        gap = (ts[SEQ_LEN - 1:] - ts[:len(ts) - SEQ_LEN + 1]) == np.timedelta64(10 * (SEQ_LEN - 1), "m")
        s = g[SEQ_FEATS].to_numpy("float32")
        s = np.nan_to_num(s, nan=0.0)
        s[:, 3] = s[:, 3] / 6.0
        win = np.lib.stride_tricks.sliding_window_view(s, (SEQ_LEN, s.shape[1]))[:, 0]
        keep = np.where(gap)[0]
        seq_parts.append(win[keep])
        ctx_parts.append(g[CTX_FEATS].to_numpy("float32")[keep + SEQ_LEN - 1])
        idx_parts.append(g.index.to_numpy()[keep + SEQ_LEN - 1])
    seq = np.concatenate(seq_parts)
    ctx = np.nan_to_num(np.concatenate(ctx_parts), nan=0.0)
    return seq, ctx, np.concatenate(idx_parts)


class GRUModel:
    def __init__(self, hidden=64, epochs=4, batch=1024, lr=2e-3, max_train=500_000):
        self.hidden, self.epochs, self.batch, self.lr, self.max_train = hidden, epochs, batch, lr, max_train

    def _net(self, n_ctx):
        import torch
        import torch.nn as nn

        class Net(nn.Module):
            def __init__(s, hidden):
                super().__init__()
                s.gru = nn.GRU(len(SEQ_FEATS), hidden, batch_first=True)
                s.head = nn.Sequential(nn.Linear(hidden + n_ctx, 64), nn.ReLU(), nn.Linear(64, 2 * len(HORIZONS)))

            def forward(s, seq, ctx):
                _, hN = s.gru(seq)
                return s.head(torch.cat([hN[-1], ctx], dim=1))

        torch.manual_seed(SEED)
        return Net(self.hidden)

    def _ctx(self, ctx):
        return (ctx - self.cmu) / self.csd

    def fit(self, train):
        import torch
        torch.set_num_threads(max(1, torch.get_num_threads()))
        seq, ctx, idx = make_sequences(train)
        rng = np.random.default_rng(SEED)
        pick = rng.choice(len(idx), size=min(self.max_train, len(idx)), replace=False)
        seq, ctx, idx = seq[pick], ctx[pick], idx[pick]
        self.cmu, self.csd = ctx.mean(0), ctx.std(0) + 1e-6
        rows = train.loc[idx]
        cap = rows["cap"].to_numpy("float32")
        yr = np.stack([((rows[f"y{h}"] - rows["bikes"]) / cap).to_numpy("float32") for h in HORIZONS], 1)
        yc = np.stack([rows[f"empty{h}"].to_numpy("float32") for h in HORIZONS], 1)
        mask = ~np.isnan(yr)
        yr, yc = np.nan_to_num(yr), np.nan_to_num(yc)
        T = lambda a: torch.from_numpy(np.ascontiguousarray(a))
        S, C, YR, YC, M = T(seq), T(self._ctx(ctx).astype("float32")), T(yr), T(yc), T(mask.astype("float32"))
        self.net = self._net(C.shape[1])
        opt = torch.optim.Adam(self.net.parameters(), lr=self.lr)
        H = len(HORIZONS)
        for ep in range(self.epochs):
            perm = torch.randperm(len(S))
            tot = 0.0
            for i in range(0, len(S), self.batch):
                b = perm[i:i + self.batch]
                out = self.net(S[b], C[b])
                l_reg = (torch.abs(out[:, :H] - YR[b]) * M[b]).sum() / M[b].sum()
                l_clf = (torch.nn.functional.binary_cross_entropy_with_logits(out[:, H:], YC[b], reduction="none") * M[b]).sum() / M[b].sum()
                loss = 5 * l_reg + l_clf
                opt.zero_grad()
                loss.backward()
                opt.step()
                tot += loss.item() * len(b)
            print(f"    GRU epoch {ep + 1}: loss {tot / len(S):.4f}")
        return self

    def predict(self, df):
        import torch
        seq, ctx, idx = make_sequences(df)
        self.net.eval()
        outs = []
        with torch.no_grad():
            for i in range(0, len(seq), 8192):
                outs.append(self.net(torch.from_numpy(seq[i:i + 8192]),
                                     torch.from_numpy(self._ctx(ctx[i:i + 8192]).astype("float32"))).numpy())
        o = np.concatenate(outs)
        rows = df.loc[idx]
        out = pd.DataFrame(index=df.index, columns=[f"{k}{h}" for h in HORIZONS for k in "rp"], dtype="float64")
        H = len(HORIZONS)
        for j, h in enumerate(HORIZONS):
            r = rows["bikes"].to_numpy() + o[:, j] * rows["cap"].to_numpy()
            out.loc[idx, f"r{h}"] = np.clip(r, 0, rows["cap"].to_numpy())
            out.loc[idx, f"p{h}"] = 1 / (1 + np.exp(-o[:, H + j]))
        return out

    def save(self, path):
        import torch
        torch.save({"state": self.net.state_dict(), "cmu": self.cmu, "csd": self.csd, "hidden": self.hidden}, path)

    @classmethod
    def load(cls, path):
        import torch
        ck = torch.load(path, weights_only=False)
        m = cls(hidden=ck["hidden"])
        m.cmu, m.csd = ck["cmu"], ck["csd"]
        m.net = m._net(len(m.cmu))
        m.net.load_state_dict(ck["state"])
        return m
