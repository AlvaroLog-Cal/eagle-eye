"""Afinado: elige parametros con la temporada anterior y los mide en la actual, sin tocarla.  python afinar.py nfl|epl|gol"""
import json, sys, datetime as dt
import numpy as np, pandas as pd
import nfl, premier
from datos import HIST, RAIZ

ll = lambda p, y: float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean())


def datos_td(g, pw, temp, ws):
    F = []
    for w in ws:
        t0 = temp * 100 + w; o = nfl.uso(pw, t0); A, _ = nfl.equipo_pw(pw, t0); hoy = pw[(pw.t == t0) & (pw.targets + pw.carries > 0)]
        for r in g[(g.season == temp) & (g.week == w) & g.home_score.notna()].itertuples():
            for eq, s, qb in ((r.home_team, 1, r.home_qb_id), (r.away_team, -1, r.away_qb_id)):
                h = hoy[hoy.team == eq].set_index("player_id"); a = nfl.pesos_td(o, h.index, qb)
                L = nfl.lam_td((r.total_line + s * r.spread_line) / 2); wt, wc = nfl.reparto(a); l = .97 * L * (A.ptd[eq] * wt + (1 - A.ptd[eq]) * wc)
                y = (h.receiving_tds + h.rushing_tds > 0).reindex(a.index).astype(float); F += list(zip(a.position, 1 - np.exp(-l), y))
    f = pd.DataFrame(F, columns=["pos", "p", "y"]); f["p"] = f.p.clip(.005, .95); return f


def afina_nfl():
    g, pw = nfl.cargar(); T = int(pw.season.max()); base = dict(nfl.CFG); ant = pw[pw.season == T - 1]
    m = lambda: (lambda f: ll(f.p, f.y))(datos_td(g, ant, T - 1, range(7, 19, 2)))
    mejor = m(); print("2025 inicial", round(mejor, 5))
    for k, vs in (("vida", (3, 8, 12)), ("rol", (.25, .5)), ("eps", (.05, .1, .15)), ("mezcla", (.5, .9)), ("k", (.5, 2, 4))):
        for v in vs:
            old = nfl.CFG[k]; nfl.CFG[k] = v; x = m(); print(" ", k, v, round(x, 5), flush=True)
            if x < mejor - 1e-5: mejor = x
            else: nfl.CFG[k] = old
    nuevo = dict(nfl.CFG); print("elegido", nuevo)
    for n, c in (("antes", base), ("despues", nuevo)):
        nfl.CFG.update(c); f = datos_td(g, pw, T, range(6, 17)); f = f; f["b"] = pd.cut(f.p, [0, .1, .2, .3, .4, .5, .6, 1])
        print("2026", n, "n", len(f), "logloss", round(ll(f.p, f.y), 5), "brier", round(((f.p - f.y) ** 2).mean(), 5)); print(f.groupby("b", observed=True)[["p", "y"]].mean().round(3).T.to_string())


def afina_epl():
    d = premier.cargar(); d0 = d[d["div"] == "e0"]; fin = d.Date.max(); ini = pd.Timestamp(year=fin.year if fin.month >= 8 else fin.year - 1, month=8, day=1); print("xG disponible desde", d.loc[d.get("HxG", pd.Series(dtype=float)).notna() & (d["div"] == "e0"), "Date"].min() if "HxG" in d else None)
    def prob(x, a, vida, lam):
        d["mH"] = (1 - a) * d.FTHG + a * d.xH; d["mA"] = (1 - a) * d.FTAG + a * d.xA; P = []
        for s, q in x.groupby(pd.Grouper(key="Date", freq="14D")):
            if q.empty: continue
            R = premier.ajustar(d, s, "mH", "mA", lam, vida)
            for r in q.itertuples():
                if r.HomeTeam in R["at"] and r.AwayTeam in R["at"]: P.append((*premier.uno_x_dos(premier.matriz(*premier.medias(R, r.HomeTeam, r.AwayTeam))), *premier.desmargen([r.B365H, r.B365D, r.B365A]), "HDA".index(r.FTR)))
        P = np.array(P); y = P[:, 6].astype(int); i = np.arange(len(P)); l = lambda q: float(-np.log(q[i, y]).mean()); return [round(l(P[:, :3]), 5)] + [round(l(w * P[:, :3] + (1 - w) * P[:, 3:6]), 5) for w in (.15, .25, .4)] + [round(l(P[:, 3:6]), 5)]
    A = d0[(d0.Date < ini) & (d0.Date >= ini - pd.Timedelta(days=290))]; B = d0[d0.Date >= ini]; c = dict(a=.6, vida=200, lam=5.); print("25/26 inicial", prob(A, **c)); mejor = prob(A, **c)[0]
    for k, vs in (("a", (.3, .8, 1.)), ("vida", (120, 350, 600)), ("lam", (2.5, 10., 20.))):
        for v in vs:
            z = prob(A, **{**c, k: v}); print(" ", k, v, z, flush=True)
            if z[0] < mejor - 1e-5: mejor = z[0]; c[k] = v
    print("elegido", c, "\n26/27 [modelo, mezcla .15 .25 .4, mercado] antes", prob(B, .6, 200, 5.), "despues", prob(B, **c))


def valida_gol():
    d = premier.cargar(); d = d[(d["div"] == "e0")]; fpl = json.loads((HIST / "fpl.json").read_text(encoding="utf-8")); D = sorted((RAIZ / "datos").glob("20*"))[-1]
    H = json.loads((D / "fpl_hist.json").read_text()); hoy = D.name; N = {t["id"]: {"Man Utd": "Man United", "Spurs": "Tottenham"}.get(t["name"], t["name"].replace(" City", "") if t["name"] != "Man City" else "Man City") for t in fpl["teams"]}
    el = {p["id"]: p for p in fpl["elements"]}; ses = {}
    for k, v in H.items():
        p = el[int(k)]
        for x in v["history"]:
            if x["starts"] and x["kickoff_time"][:10] < hoy: ses.setdefault((p["team"], x["kickoff_time"][:10], x["was_home"], x["opponent_team"]), {})[int(k)] = x["goals_scored"]
    F = []
    for (t, f, casa, op), go in ses.items():
        if len(go) < 9 or f < f"{hoy[:4]}-09-20": continue
        q = d[(d.HomeTeam == N[t if casa else op]) & (d.AwayTeam == N[op if casa else t]) & ((d.Date - pd.Timestamp(f)).abs() < pd.Timedelta(days=2))]
        if q.empty: continue
        r = q.iloc[0]; lam = premier.del_mercado(premier.desmargen([r.B365H, r.B365D, r.B365A]), premier.desmargen([r["B365>2.5"], r["B365<2.5"]])[0])[0 if casa else 1]
        j, _ = premier.jugadores(fpl, H, t, {el[i]["first_name"] + " " + el[i]["second_name"]: True for i in go}, dt.date.fromisoformat(f), {})
        s = j.wg.sum() * 1.12        # ~12% de los goles son de suplentes
        F += [(z.pos, 1 - np.exp(-.97 * lam * z.wg / s), go[z.id] > 0) for z in j.itertuples() if z.id in go and z.pos > 1]
    f = pd.DataFrame(F, columns=["pos", "p", "y"]).astype(float); f["p"] = f.p.clip(.003, .9); b = f.groupby("pos").y.transform("mean"); f["b"] = pd.cut(f.p, [0, .05, .1, .2, .3, .4, 1])
    c = f.groupby("b", observed=True).agg(p=("p", "mean"), real=("y", "mean"), n=("y", "size")); print("goleadores n", len(f), "logloss", round(ll(f.p, f.y), 5), "base por posicion", round(ll(b, f.y), 5), "brier", round(((f.p - f.y) ** 2).mean(), 5), round(((b - f.y) ** 2).mean(), 5)); print(c.round(3).to_string())
    return dict(gol_n=len(f), gol_brier=float(((f.p - f.y) ** 2).mean()), gol_base=float(((b - f.y) ** 2).mean()), gol_calibracion=[dict(p=float(r.p), real=float(r.real), n=int(r.n)) for r in c.itertuples()])


if __name__ == "__main__": dict(nfl=afina_nfl, epl=afina_epl, gol=valida_gol)[sys.argv[1]]()
