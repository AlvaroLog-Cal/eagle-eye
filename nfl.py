"""Modelo NFL: ratings ridge + mercado, simulacion por drives y reparto de TD/yardas por jugador."""
import json, sys
import numpy as np, pandas as pd
from datos import HIST

ALIAS = {"LAR": "LA", "WSH": "WAS"}
PESO_MODELO = 0.0       # 4.006 partidos (2009-2026): el peso optimo del modelo frente a la linea es -0,02 +- 0,08
# Diferencias finales tipicas de la NFL (3, 6, 7, 10...): frecuencia real 2015-2026 entre la simulada. En 1.932 partidos no vistos mejora 5 veces su error.
MARGEN = [1.652, .892, 1.164, 1.752, .762, 1.186, 1.104, 1.348, 1.075, .46, .883, .459, .685, .535, 1.144, .609, .941, 1.059, .866, .681, .892, .956, .85, 1.096, 1.105, 1.023, 1.282, .751, 1.492, 1.293]
CFG = dict(vida=5.0, mezcla=.9, k=2.0, eps=.05, rol=0.0, dvp=0.0, dsp=0.0)     # parametros de uso; se eligen con afinar.py
VIDA = 160              # semivida en dias de los ratings


def ratings(g, hasta, lam=6.0, lam_qb=14.0):
    d = g[(g.gameday < hasta) & g.home_score.notna() & (g.gameday >= hasta - pd.Timedelta(days=900))]
    eq = sorted(set(d.home_team) | set(d.away_team)); qb = sorted(set(d.home_qb_id.dropna()) | set(d.away_qb_id.dropna()))
    ie = {t: k for k, t in enumerate(eq)}; iq = {q: k for k, q in enumerate(qb)}
    n, E = len(d), len(eq); X = np.zeros((2 * n, 2 + 2 * E + len(qb))); r = np.arange(n)
    X[:, 0] = 1; X[:n, 1] = .5; X[n:, 1] = -.5
    for o, a, b, q in ((0, "home_team", "away_team", "home_qb_id"), (n, "away_team", "home_team", "away_qb_id")):
        X[r + o, 2 + d[a].map(ie).values] = 1; X[r + o, 2 + E + d[b].map(ie).values] = -1
        ok = d[q].notna().values; X[r[ok] + o, 2 + 2 * E + d[q][ok].map(iq).values.astype(int)] = 1
    y = np.r_[d.home_score.values, d.away_score.values]
    w = np.tile(.5 ** ((hasta - d.gameday).dt.days.values / VIDA), 2)
    P = np.diag(np.r_[1e-6, 1e-2, np.full(2 * E, lam), np.full(len(qb), lam_qb)])
    b = np.linalg.solve(X.T @ (X * w[:, None]) + P, X.T @ (w * y))
    return dict(mu=b[0], hfa=b[1], of={t: b[2 + ie[t]] for t in eq}, df={t: b[2 + E + ie[t]] for t in eq}, qb={q: b[2 + 2 * E + iq[q]] for q in qb})


def esperado(R, h, a, qh, qa, neutral=False):
    f = 0 if neutral else R["hfa"] / 2
    q = lambda x: R["qb"].get(x, -1.5)      # QB sin historial: nivel suplente
    return R["mu"] + f + R["of"][h] - R["df"][a] + q(qh), R["mu"] - f + R["of"][a] - R["df"][h] + q(qa)


def cargar():
    """Carga con cache: solo reprocesa si cambian los ficheros descargados."""
    c = HIST / "nfl_cache.pkl"; src = [HIST / n for n in ("nfl_games.csv", "nfl_pw0.csv", "nfl_pw1.csv", "pbp0.csv.gz", "pbp1.csv.gz")]
    if c.exists() and c.stat().st_mtime > max(s.stat().st_mtime for s in src): return pd.read_pickle(c)
    r = _cargar(); pd.to_pickle(r, c); return r


def _cargar():
    g = pd.read_csv(HIST / "nfl_games.csv", low_memory=False); g["gameday"] = pd.to_datetime(g.gameday)
    pw = pd.concat([pd.read_csv(HIST / f"nfl_pw{i}.csv", low_memory=False) for i in (0, 1)])
    c = ["season", "week", "posteam", "play_type", "yardline_100", "air_yards", "pass_touchdown", "rush_touchdown", "receiver_player_id",
         "rusher_player_id", "qb_kneel", "two_point_attempt", "sack"]
    pb = pd.concat([pd.read_csv(HIST / f"pbp{i}.csv.gz", usecols=c, low_memory=False) for i in (0, 1)])
    pb = pb[pb.two_point_attempt != 1]
    # xTD: probabilidad historica de TD segun yarda y si el pase va a la end zone
    r = pb[(pb.play_type == "run") & pb.rusher_player_id.notna() & (pb.qb_kneel != 1)].copy()
    t = pb[(pb.play_type == "pass") & pb.receiver_player_id.notna()].copy()
    cortes = [0, 1, 2, 3, 5, 7, 10, 15, 20, 30, 50, 100]
    r["b"] = pd.cut(r.yardline_100, cortes).astype(str); r["x"] = r.groupby("b").rush_touchdown.transform("mean")
    t["b"] = pd.cut(t.yardline_100, cortes).astype(str); t["ez"] = t.air_yards >= t.yardline_100
    t["x"] = t.groupby(["b", "ez"]).pass_touchdown.transform("mean")
    k = ["season", "week"]
    xr = r.groupby(k + ["rusher_player_id"]).x.sum().rename_axis(k + ["player_id"]).rename("xr")
    xt = t.groupby(k + ["receiver_player_id"]).x.sum().rename_axis(k + ["player_id"]).rename("xt")
    pw = pw.merge(xr.reset_index(), how="left", on=k + ["player_id"]).merge(xt.reset_index(), how="left", on=k + ["player_id"])
    num = ["xr", "xt", "targets", "receptions", "receiving_yards", "receiving_tds", "carries", "rushing_yards", "rushing_tds", "attempts", "completions", "passing_yards", "passing_tds", "passing_interceptions"]
    pw[num] = pw[num].fillna(0)
    pw = pw[pw.position.isin(["QB", "RB", "FB", "WR", "TE"])]
    pw = pw.copy(); pw["t"] = pw.season * 100 + pw.week
    return g, pw


def uso(pw, t0, n_max=16, vida=None):
    """Cuotas de uso por jugador, ponderando mas lo reciente, solo con datos anteriores a t0."""
    vida = vida or CFG['vida']; mz, kk = CFG['mezcla'], CFG['k']
    d = pw[pw.t < t0].copy()
    eq = d.groupby(["t", "team"])[["targets", "carries", "attempts", "xt", "xr"]].sum().rename(columns=lambda c: "T" + c).reset_index()
    d = d.merge(eq, on=["t", "team"]).sort_values("t")
    d["orden"] = d.groupby("player_id").cumcount(ascending=False)
    d = d[d.orden < n_max]
    d["w"] = .5 ** (d.orden / vida) * np.where(d.season < d.season.max(), .5, 1)
    cols = ["targets", "Ttargets", "receptions", "receiving_yards", "receiving_tds", "xt", "Txt", "Txr", "carries", "Tcarries", "rushing_yards", "rushing_tds", "xr", "attempts", "completions", "passing_yards", "passing_interceptions"]
    s = d[cols].mul(d.w, axis=0).groupby(d.player_id).sum(); s["w"] = d.groupby("player_id").w.sum()
    u = d.groupby("player_id").tail(1).set_index("player_id")[["player_display_name", "position", "team", "t"]]
    j = s.join(u); pos = j.position.replace("FB", "RB")
    tot = j.groupby(pos)[cols].sum()
    p = lambda a, b: pos.map(tot[a] / tot[b].clip(lower=1))
    enc = lambda a, b, k: (j[a] + k * p(a, b)) / (j[b] + k)
    o = u.copy()
    o["st"] = j.targets / j.Ttargets.clip(lower=1); o["sc"] = j.carries / j.Tcarries.clip(lower=1)
    o["cr"] = enc("receptions", "targets", 25); o["ypr"] = enc("receiving_yards", "receptions", 20); o["ypc"] = enc("rushing_yards", "carries", 60)
    o["tdt"] = mz * enc("xt", "targets", 20 * kk) + (1 - mz) * enc("receiving_tds", "targets", 60 * kk)
    o["tdc"] = mz * enc("xr", "carries", 25 * kk) + (1 - mz) * enc("rushing_tds", "carries", 80 * kk)
    o["rt"] = j.xt / j.Txt.clip(lower=.5); o["rc"] = j.xr / j.Txr.clip(lower=.5)
    o["ypa"] = enc("passing_yards", "attempts", 150); o["int"] = enc("passing_interceptions", "attempts", 250); o["att"] = j.attempts / j.w
    return o


def pesos_td(o, activos, qb, volumen=None):
    """Reparto esperado de TD de carrera y de pase entre los jugadores activos."""
    a = o.loc[[i for i in activos if i in o.index]].copy()
    a = a[(a.position != "QB") | (a.index == qb)]
    a.loc[a.position == "QB", "st"] = 0
    a["st"] *= .97 / max(a.st.sum(), .3); a["sc"] *= .985 / max(a.sc.sum(), .3)
    return a


def defensa(pw, t0, k=8):
    """xTD concedido por cada defensa a cada posicion, relativo a la liga y encogido hacia 1."""
    d = pw[(pw.t < t0) & (pw.season == pw[pw.t < t0].season.max())]; pos = d.position.replace('FB', 'RB'); n = d.groupby('opponent_team').t.nunique(); f = lambda c: d.pivot_table(index='opponent_team', columns=pos, values=c, aggfunc='sum', fill_value=0).div(n, axis=0)
    q = lambda x: x.div(x.mean()).mul(n, axis=0).add(k).div(n + k, axis=0)
    r, c = q(f('xt')), q(f('xr')); T = d.groupby('opponent_team')[['xt', 'xr']].sum().div(n, axis=0); s = T.xt / (T.xt + T.xr)
    return r, c, (s - s.mean()) * n / (n + k)


def reparto(a, dv=None):
    """Pesos finales de TD de pase y de carrera: uso x eficiencia, cuota de xTD y suelo para jugadores poco usados."""
    wt, wc = a.st * a.tdt, a.sc * a.tdc; wt, wc = wt / wt.sum(), wc / wc.sum(); r = CFG['rol']
    if dv is not None and CFG['dvp']: q = a.position.replace('FB', 'RB'); wt = wt * q.map(dv[0]).fillna(1).clip(.5, 2) ** CFG['dvp']; wc = wc * q.map(dv[1]).fillna(1).clip(.5, 2) ** CFG['dvp']
    if r: wt = (1 - r) * wt + r * a.rt * (a.position != 'QB') / max((a.rt * (a.position != 'QB')).sum(), .1); wc = (1 - r) * wc + r * a.rc / max(a.rc.sum(), .1)
    ut = (a.position != 'QB').astype(float); ut /= ut.sum(); uc = a.position.isin(['RB', 'FB', 'QB']).astype(float); uc /= uc.sum(); e = CFG['eps']
    return (1 - e) * wt / wt.sum() + e * ut, (1 - e) * wc / wc.sum() + e * uc


def equipo_pw(pw, t0, vida=6.0):
    d = pw[pw.t < t0].groupby(["t", "season", "team"])[["attempts", "carries", "passing_tds", "rushing_tds", "passing_yards"]].sum().reset_index().sort_values("t")
    op = pw[pw.t < t0].groupby(["t", "season", "opponent_team"])[["passing_yards", "rushing_yards", "attempts", "carries"]].sum().reset_index()
    d["o"] = d.groupby("team").cumcount(ascending=False); op["o"] = op.groupby("opponent_team").cumcount(ascending=False)
    f = lambda x, k, c: (lambda w: x[c].mul(w, axis=0).groupby(x[k]).sum().div(w.groupby(x[k]).sum(), axis=0))(.5 ** (x.o / vida))
    A = f(d[d.o < 17], "team", ["attempts", "carries", "passing_tds", "rushing_tds"])
    D = f(op[op.o < 17], "opponent_team", ["passing_yards", "rushing_yards", "attempts", "carries"])
    m = A.mean(); A = .7 * A + .3 * m
    A["ptd"] = (A.passing_tds * 10 + 6.2) / ((A.passing_tds + A.rushing_tds) * 10 + 10)
    D["fy"] = ((D.passing_yards / D.attempts) / (D.passing_yards.sum() / D.attempts.sum())) ** .5
    D["fr"] = ((D.rushing_yards / D.carries) / (D.rushing_yards.sum() / D.carries.sum())) ** .5
    return A, D


def defensores(vida=6.0):
    """Media reciente de placajes, sacks y patadas de cada jugador."""
    c = ["player_id", "player_display_name", "season", "week", "def_tackles_solo", "def_tackles_with_assist", "def_tackle_assists", "def_sacks", "fg_made", "pat_made"]
    d = pd.concat([pd.read_csv(HIST / f"nfl_pw{i}.csv", usecols=c, low_memory=False) for i in (0, 1)]).fillna(0); d["tk"] = d.def_tackles_solo + d.def_tackles_with_assist; d["as"] = d.def_tackle_assists; d["ta"] = d.tk + d["as"]; d["sk"] = d.def_sacks; d["fg"] = d.fg_made; d["xp"] = d.pat_made; d["pk"] = 3 * d.fg + d.xp
    k = ["tk", "as", "ta", "sk", "fg", "xp", "pk"]; d = d[d[k].sum(axis=1).groupby(d.player_id).transform("sum") > 0].sort_values(["season", "week"]); o = d.groupby("player_id").cumcount(ascending=False); d = d[o < 16]; w = .5 ** (o[o < 16] / vida); s = d[k].mul(w, axis=0).groupby(d.player_id).sum().div(w.groupby(d.player_id).sum(), axis=0)
    n = d.groupby("player_id").player_display_name.last(); G = {i: x[["week", "tk", "as", "sk", "fg", "xp"]].tail(10).values.tolist() for i, x in d.groupby("player_id")}
    return {i: {**r, "n": n[i], "log": G[i]} for i, r in s.to_dict("index").items()}


def lam_td(pts):
    """TD ofensivos esperados a partir de los puntos esperados."""
    return np.clip((pts - .8 - 11 * .155 * 3) / 6.95, .5, 7)


def simular(rng, N, ph, pa):
    """Simula y acepta cada marcador segun lo habitual que es su diferencia en la NFL."""
    K = np.array(MARGEN); K /= K.max(); L, n = [], 0
    while n < N:
        r = _simular(rng, int((N - n) * 1.9) + 500, ph, pa); ok = rng.random(len(r[0])) < K[np.minimum(np.abs(r[0] - r[1]), len(K) - 1)]; L.append([x[ok] for x in r]); n += int(ok.sum())
    return tuple(np.concatenate(x)[:N] for x in zip(*L))


def _simular(rng, N, ph, pa):
    """Marcadores por drives. Devuelve puntos y TD ofensivos."""
    D = np.full(N, 11); pf = .155; M = np.full(N, 7)   # M=7 "ocasiones de TD": varianza ajustada a la real de la NFL
    out = []
    for m in (ph, pa):
        ptd = lam_td(m) / 11
        td = rng.binomial(M, np.minimum(ptd * 11 / M, .95)); fg = rng.binomial(D - td, 11 * pf / (11 - 11 * ptd)); df = rng.poisson(.115, N)
        dos = rng.binomial(td, .09); con = 2 * rng.binomial(dos, .47) + rng.binomial(td - dos, .95)
        out.append([6 * td + con + 3 * fg + 7 * df, td, df])
    (sh, th, dh), (sa, ta, da) = out
    e = sh == sa; k = e.sum(); q = ph / (ph + pa); u = rng.random(k); gana = rng.random(k) < q; esTD = rng.random(k) < .42; hay = u > .05
    prorroga = e.copy()
    for s, t, cond in ((sh, th, gana), (sa, ta, ~gana)):
        z = np.zeros(k, int); z[hay & cond & esTD] = 6; z[hay & cond & ~esTD] = 3; s[e] += z; t[e] += (z == 6)
    return sh, sa, th, ta, dh, da, prorroga


def repartir(rng, n, w, ruido=6.0):
    """Reparto multinomial de n sucesos con incertidumbre del rol (pesos gamma)."""
    N = len(n); w = np.asarray(w, float); w = w / w.sum()
    g = rng.gamma(np.maximum(w * ruido * 6, .03)[None, :], size=(N, len(w))).astype(np.float32); g /= g.sum(1, keepdims=True)
    out = np.zeros((N, len(w)), np.int16); resto = n.astype(int).copy(); q = np.ones(N, np.float32)
    for j in range(len(w) - 1):
        out[:, j] = rng.binomial(resto, np.clip(g[:, j] / np.maximum(q, 1e-9), 0, 1)); resto -= out[:, j]; q -= g[:, j]
    out[:, -1] = resto
    return out


def validar(g, pw, temporada):
    """Backtest sin mirar el futuro: marcador frente a la linea de cierre y calibracion de TD por jugador."""
    fil = []
    d = g[g.home_score.notna() & (((g.season == temporada - 1) & (g.week >= 5)) | (g.season == temporada))]
    for (s, w), x in d.groupby(["season", "week"]):
        R = ratings(g, x.gameday.min())
        for r in x.itertuples():
            a, b = esperado(R, r.home_team, r.away_team, r.home_qb_id, r.away_qb_id, r.location == "Neutral")
            fil.append((s, w, a - b, a + b, r.spread_line, r.total_line, r.result, r.total))
    v = pd.DataFrame(fil, columns="s w mm mt lm tl rm rt".split()).dropna()
    res = {"n": len(v), "mae_modelo": (v.mm - v.rm).abs().mean(), "mae_mercado": (v.lm - v.rm).abs().mean(),
           "acierto_modelo": ((v.mm > 0) == (v.rm > 0)).mean(), "acierto_mercado": ((v.lm > 0) == (v.rm > 0)).mean(), "sd_margen": (v.rm - v.lm).std(), "sd_total": (v.rt - v.tl).std()}
    for p in (0, .1, .2, .3, .5): res[f"mae_mezcla_{p}"] = (p * v.mm + (1 - p) * v.lm - v.rm).abs().mean()
    x = v.mm - v.lm; res["peso_optimo_margen"] = float((x * (v.rm - v.lm)).sum() / (x * x).sum())
    x = v.mt - v.tl; res["peso_optimo_total"] = float((x * (v.rt - v.tl)).sum() / (x * x).sum())
    F = []; Z = []
    for w in range(6, int(pw[pw.season == temporada].week.max()) + 1):
        t0 = temporada * 100 + w; o = uso(pw, t0); A, _ = equipo_pw(pw, t0); hoy = pw[pw.t == t0]
        for r in g[(g.season == temporada) & (g.week == w) & g.home_score.notna()].itertuples():
            for eq, pts, qb in ((r.home_team, (r.total_line + r.spread_line) / 2, r.home_qb_id), (r.away_team, (r.total_line - r.spread_line) / 2, r.away_qb_id)):
                h = hoy[(hoy.team == eq) & (hoy.targets + hoy.carries > 0)].set_index("player_id")
                a = pesos_td(o, h.index, qb); L = lam_td(pts); pt = A.ptd[eq]
                q2 = L / 7 * float(np.clip(pt, .35, .8)); y2 = hoy[(hoy.team == eq)].passing_tds.sum(); Z.append((1 - (1 - q2) ** 7 - 7 * q2 * (1 - q2) ** 6, y2 >= 2))
                wt, wc = reparto(a)
                l = L * (pt * wt / wt.sum() * .97 + (1 - pt) * wc / wc.sum() * .97)
                for i in a.index: F.append((a.position[i], 1 - np.exp(-l[i]), int(h.receiving_tds[i] + h.rushing_tds[i] > 0)))
    f = pd.DataFrame(F, columns=["pos", "p", "y"]); base = f.groupby("pos").y.transform("mean")
    res["td_n"] = len(f); res["td_brier"] = ((f.p - f.y) ** 2).mean(); res["td_brier_base"] = ((base - f.y) ** 2).mean()
    f["b"] = pd.cut(f.p, [0, .1, .2, .3, .4, .5, .6, 1]); c = f.groupby("b", observed=True).agg(p=("p", "mean"), y=("y", "mean"), n=("y", "size"))
    res["td_calibracion"] = [dict(p=float(r.p), real=float(r.y), n=int(r.n)) for r in c.itertuples()]
    z = pd.DataFrame(Z, columns=['p', 'y']).astype(float); res['pase2_brier'] = ((z.p - z.y) ** 2).mean(); res['pase2_base'] = z.y.mean() * (1 - z.y.mean())
    z['b'] = pd.qcut(z.p, 4); res['pase2_calibracion'] = [dict(p=float(r.p), real=float(r.y), n=int(r.n)) for r in z.groupby('b', observed=True).agg(p=('p', 'mean'), y=('y', 'mean'), n=('y', 'size')).itertuples()]
    return {k: (float(x) if isinstance(x, (float, np.floating)) else x) for k, x in res.items()}


if __name__ == "__main__":
    g, pw = cargar(); print(json.dumps(validar(g, pw, int(pw.season.max())), indent=1))
    rng = np.random.default_rng(1); s = simular(rng, 200000, 25, 21)
    print("media", s[0].mean(), s[1].mean(), "sd margen", (s[0] - s[1]).std(), "sd total", (s[0] + s[1]).std(), "prorroga", s[6].mean())
