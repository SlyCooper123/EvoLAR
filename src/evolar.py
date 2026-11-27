"""
EvoLAR: Evolving Fuzzy Local Autoregressive experts.

Implementation of the model described in the paper (Section 3):
  - antecedent: Gaussian memberships over the (standardized) autoregressive state,
    combined by a relevance-weighted geometric (conjunctive) aggregation;
  - consequents: one local AR / ARX expert per rule, adapted by fuzzy-weighted
    recursive least squares with forgetting;
  - structure: Chebyshev-distance rule creation against a data-driven scale
    Sigma_t = V_t / 2, recursive centre/spread adaptation, similarity-based
    redundancy control and a maximum capacity M_max (least-supported rule removed).

Prequential protocol for horizon h: at time t the model predicts y_{t+h} from the
state available at t; the pair (state_t, y_{t+h}) is used for learning only when
y_{t+h} is observed, i.e. h steps later. No future information is ever used.
"""
import numpy as np


class OnlineRLS:
    """Single global (weighted) RLS model -- the AR-RLS / ARX-RLS baseline."""

    def __init__(self, dim, lam=0.999, delta=100.0):
        self.beta = np.zeros(dim)
        self.P = np.eye(dim) * delta
        self.lam = lam

    def predict(self, phi):
        return float(phi @ self.beta)

    def update(self, phi, y, w=1.0):
        if w <= 0:
            return
        s = np.sqrt(w)
        pt, yt = phi * s, y * s
        Pp = self.P @ pt
        k = Pp / (self.lam + pt @ Pp)
        self.beta = self.beta + k * (yt - pt @ self.beta)
        self.P = (self.P - np.outer(k, Pp)) / self.lam
        # keep P symmetric / bounded for long streams
        self.P = 0.5 * (self.P + self.P.T)


class EvoLAR:
    def __init__(self, p_ant, dim_phi, lam=0.999, rho=2.0, tau_gamma=1e-3,
                 eta_sigma=0.05, sigma_min=0.1, tau_S=0.95, M_max=48,
                 delta=100.0, w_min=0.05, use_weights=True, eps=1e-12,
                 scale='perdim', kappa=1.0, agg='prod', wdist=False):
        self.p = p_ant
        self.dim = dim_phi
        self.lam, self.rho, self.tau_gamma = lam, rho, tau_gamma
        self.eta_sigma, self.sigma_min, self.tau_S = eta_sigma, sigma_min, tau_S
        self.M_max, self.delta, self.w_min = M_max, delta, w_min
        self.use_weights, self.eps = use_weights, eps
        self.scale, self.kappa, self.agg, self.wdist = scale, kappa, agg, wdist
        # rule base
        self.C = np.zeros((0, p_ant))      # centres
        self.sig = np.zeros(0)             # spreads
        self.n = np.zeros(0)               # support
        self.born = []                     # creation step
        self.ids = []                      # persistent rule identifiers
        self.experts = []                  # OnlineRLS per rule
        self._next_id = 0
        # global stream statistics for the structural scale
        self.t = 0
        self.mu = np.zeros(p_ant)
        self.Q = 0.0
        # online relevance weights: running correlation between antecedent dims and target
        self._k = 0
        self._mx = np.zeros(p_ant); self._my = 0.0
        self._sxx = np.zeros(p_ant); self._syy = 0.0; self._sxy = np.zeros(p_ant)
        self.w = np.ones(p_ant)
        self.growth_events = 0

    # ---------------- antecedent ----------------
    def activations(self, x):
        M = len(self.sig)
        if M == 0:
            return np.zeros(0), np.zeros(0)
        d2 = (x[None, :] - self.C) ** 2 / (2.0 * self.sig[:, None] ** 2)
        logmu = np.maximum(-d2, np.log(self.eps))           # log(max(mu, eps))
        w = self.w if self.use_weights else np.ones(self.p)
        if self.agg == 'geo':   # weighted geometric mean (normalised by sum of weights)
            g = np.exp((logmu * w[None, :]).sum(1) / w.sum())
        else:                   # weighted product t-norm (AND-like); weights rescaled to mean 1
            g = np.exp((logmu * (w * self.p / w.sum())[None, :]).sum(1))
        s = g.sum()
        if s < 1e-300:
            gb = np.zeros(M); gb[np.argmin(np.max(np.abs(x - self.C), 1))] = 1.0
        else:
            gb = g / s
        return g, gb

    # ---------------- inference ----------------
    def predict(self, x, phi):
        if len(self.sig) == 0:
            return 0.0, np.zeros(0), np.zeros(0)
        _, gb = self.activations(x)
        local = np.array([e.predict(phi) for e in self.experts])
        return float(gb @ local), gb, local

    # ---------------- parametric update (delayed pair) ----------------
    def update_params(self, x, phi, y):
        if len(self.sig) == 0:
            return
        _, gb = self.activations(x)
        for i in np.where(gb >= self.tau_gamma)[0]:
            self.experts[i].update(phi, y, gb[i] ** self.rho)
        # relevance weights from running |corr(x_j, y)|
        self._k += 1; k = self._k
        dx = x - self._mx; dy = y - self._my
        self._mx += dx / k; self._my += dy / k
        self._sxx += dx * (x - self._mx); self._syy += dy * (y - self._my)
        self._sxy += dx * (y - self._my)
        if k > 10:
            corr = np.abs(self._sxy) / np.sqrt(self._sxx * self._syy + 1e-12)
            self.w = np.maximum(corr, self.w_min)

    # ---------------- structural update ----------------
    def _new_expert(self, x):
        e = OnlineRLS(self.dim, self.lam, self.delta)
        if len(self.experts):
            _, gb = self.activations(x)
            e.beta = sum(g * ex.beta for g, ex in zip(gb, self.experts))  # inherit current local model
        return e

    def update_structure(self, x):
        self.t += 1
        t = self.t
        self.mu = ((t - 1) * self.mu + x) / t
        self.Q = ((t - 1) * self.Q + x @ x) / t
        var = max(self.Q - self.mu @ self.mu, self.eps)
        if self.scale == 'paper':      # original formulation: grows with sqrt(p)
            Sig = np.sqrt(2.0 * var) / 2.0
        else:                          # per-dimension scale (dimension-free)
            Sig = self.kappa * np.sqrt(var / self.p)
        if len(self.sig) == 0:
            self._add_rule(x, max(Sig, self.sigma_min)); return
        if self.wdist:   # relevance-weighted Chebyshev distance (weights rescaled to mean 1)
            wt = self.w * self.p / self.w.sum()
            D = np.max(np.abs(x - self.C) * wt[None, :], 1)
        else:
            D = np.max(np.abs(x - self.C), 1)
        i = int(np.argmin(D))
        if D[i] < Sig:
            self.n[i] += 1
            self.C[i] = ((self.n[i] - 1) * self.C[i] + x) / self.n[i]
            self.sig[i] = (1 - self.eta_sigma) * self.sig[i] + self.eta_sigma * Sig
            return
        # candidate rule: redundancy check against existing rules
        s_new = max(Sig, self.sigma_min)
        S = np.exp(-((self.C - x) ** 2).sum(1) / (self.sig ** 2 + s_new ** 2 + self.eps))
        if S.max() > self.tau_S:
            j = int(np.argmax(S)); self.n[j] += 1
            self.C[j] = ((self.n[j] - 1) * self.C[j] + x) / self.n[j]
            return
        self._add_rule(x, s_new)
        if len(self.sig) > self.M_max:
            cand = np.arange(len(self.sig) - 1)              # never remove the rule just created
            j = int(cand[np.argmin(self.n[cand])])
            self._remove(j)

    def _add_rule(self, x, s):
        e = self._new_expert(x)
        self.C = np.vstack([self.C, x]); self.sig = np.append(self.sig, s)
        self.n = np.append(self.n, 1.0); self.born.append(self.t)
        self.ids.append(self._next_id); self._next_id += 1
        self.experts.append(e); self.growth_events += 1

    def _remove(self, j):
        self.C = np.delete(self.C, j, 0); self.sig = np.delete(self.sig, j)
        self.n = np.delete(self.n, j); del self.born[j]; del self.ids[j]; del self.experts[j]

    @property
    def M(self):
        return len(self.sig)


def run_online(model_kind, Xant, Phi, y_target, h, params=None, log=False):
    """
    Prequential run.
    Xant[t], Phi[t]: antecedent state / consequent regressor available at origin t.
    y_target[t]: value y_{t+h} (the target of origin t). Learned only at time t+h.
    Returns predictions for every origin (np.nan where not available) and logs.
    """
    params = params or {}
    T, p = Xant.shape
    preds = np.full(T, np.nan)
    rules_t = np.zeros(T, int)
    dom_id = np.full(T, -1)
    if model_kind == 'rls':
        m = OnlineRLS(Phi.shape[1], params.get('lam', 0.999), params.get('delta', 100.0))
    else:
        m = EvoLAR(p, Phi.shape[1], **params)
    for t in range(T):
        # 1) learn from the pair whose target has just become observable
        s = t - h
        if s >= 0 and not np.isnan(y_target[s]):
            if model_kind == 'rls':
                m.update(Phi[s], y_target[s])
            else:
                m.update_params(Xant[s], Phi[s], y_target[s])
        # 2) structural update with the current (target-free) state
        if model_kind != 'rls':
            m.update_structure(Xant[t])
        # 3) predict y_{t+h} from the state available at t
        if model_kind == 'rls':
            preds[t] = m.predict(Phi[t])
        else:
            yhat, gb, _ = m.predict(Xant[t], Phi[t])
            preds[t] = yhat
            rules_t[t] = m.M
            if log and len(gb):
                dom_id[t] = m.ids[int(np.argmax(gb))]
                if callable(log):
                    log(t, list(m.ids), gb)
    return preds, m, rules_t, dom_id
