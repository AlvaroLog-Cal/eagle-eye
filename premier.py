"""Modelo Premier League: Poisson atacante/defensa (goles + xG) con ridge, mezcla con mercado y reparto por jugador."""
import json, unicodedata
import numpy as np, pandas as pd
from datos import HIST

PESO_MODELO = 0.10      # 4.695 partidos (2014-2026): un 10 % empata con el mercado y un 35 % lo empeora
VIDA = 120


def cargar():
    L = []
    for n in ("e0_2", "e0_1", "e0_0", "e1_1"):
        d = pd.read_csv(HIST / f"{n}.csv", encoding="utf-8-sig"); d["div"] = n[:2]; L.append(d)
    d = pd.concat(L, ignore_index=True); d = d[d.FTHG.notna()].copy()
    d["Date"] = pd.to_datetime(d.Date, format="mixed", dayfirst=True)
    for a, x in (("H", "HxG"), ("A", "AxG")):
        gx = pd.to_numeric(d[x], errors="coerce") if x in d else pd.Series(np.nan, d.index)
        sot = d["HST" if a == "H" else "AST"]
        d["x" + a] = gx.fillna(sot * d["FT" + a + "G"].sum() / sot.sum())     # sin xG: tiros a puerta
        d["m" + a] = .4 * d["FT" + a + "G"] + .6 * d["x" + a]
    return d.sort_values("Date")


def ajustar(d, hasta, ch, ca, lam=2.5, vida=VIDA):
    """Regresion de Poisson con ridge: log(mu)=c+campo+at-de. Championship enlaza a los ascendidos."""
    x = d[(d.Date < hasta) & d[ch].notna()]; eq = sorted(set(x.HomeTeam) | set(x.AwayTeam)); ix = {t: k for k, t in enumerate(eq)}; E = len(eq); n = len(x)
    X = np.zeros((2 * n, 3 + 2 * E)); r = np.arange(n); X[:, 0] = 1; X[:n, 1] = 1; X[:, 2] = np.tile((x["div"] == "e1").values, 2)
    h = x.HomeTeam.map(ix).values; a = x.AwayTeam.map(ix).values
    X[r, 3 + h] = 1; X[r, 3 + E + a] = -1; X[n + r, 3 + a] = 1; X[n + r, 3 + E + h] = -1
    y = np.r_[x[ch], x[ca]].astype(float); w = np.tile(.5 ** ((hasta - x.Date).dt.days.values / vida), 2)
    P = np.diag(np.r_[1e-6, 1e-3, 1e-1, np.full(2 * E, lam)]); b = np.zeros(X.shape[1]); b[0] = np.log(y.mean())
    for _ in range(12):
        mu = np.exp(X @ b); b = b + np.linalg.solve(X.T @ (X * (w * mu)[:, None]) + P, X.T @ (w * (y - mu)) - P @ b)
    return dict(c=b[0], f=b[1], at={t: b[3 + ix[t]] for t in eq}, de={t: b[3 + E + ix[t]] for t in eq})


def medias(R, h, a):
    return float(np.exp(R["c"] + R["f"] + R["at"][h] - R["de"][a])), float(np.exp(R["c"] + R["at"][a] - R["de"][h]))


def matriz(lh, la, rho=-.06, K=11):
    k = np.arange(K); lf = np.r_[0, np.cumsum(np.log(np.arange(1, K)))]
    M = np.outer(np.exp(k * np.log(lh) - lh - lf), np.exp(k * np.log(la) - la - lf))
    M[0, 0] *= 1 - lh * la * rho; M[0, 1] *= 1 + lh * rho; M[1, 0] *= 1 + la * rho; M[1, 1] *= 1 - rho
    return M / M.sum()


def uno_x_dos(M):
    return np.array([np.tril(M, -1).sum(), np.trace(M), np.triu(M, 1).sum()])


def desmargen(cuotas):
    """Quita el margen de la casa (metodo potencia)."""
    q = 1 / np.asarray(cuotas, float); lo, hi = .5, 3
    for _ in range(50):
        k = (lo + hi) / 2
        if (q ** k).sum() > 1: lo = k
        else: hi = k
    return q ** k


def del_mercado(p3, pover, linea=2.5):
    """Goles esperados implicitos en 1X2 + total (descenso por rejilla)."""
    mejor = (9, 1.4, 1.2); paso = .4; c = (1.5, 1.3)
    for _ in range(6):
        for i in np.arange(-3, 4):
            for j in np.arange(-3, 4):
                lh, la = max(.1, c[0] + i * paso), max(.1, c[1] + j * paso); M = matriz(lh, la); t = np.add.outer(np.arange(11), np.arange(11))
                e = ((uno_x_dos(M) - p3) ** 2).sum() + (M[t > linea].sum() - pover) ** 2
                if e < mejor[0]: mejor = (e, lh, la)
        c = mejor[1:]; paso /= 2.2
    return c


def norm(s):
    s = s.replace("ø", "o").replace("Ø", "O").replace("ß", "ss").replace("ı", "i").replace("đ", "d")
    return "".join(c for c in unicodedata.normalize("NFKD", s) if not unicodedata.combining(c)).lower().replace("-", " ").replace("'", "").strip()


def jugadores(fpl, hist, equipo_id, once, fecha, ajustes):
    """once: {nombre_espn: titular?} confirmado, o vacio -> probabilidad de titularidad por minutos recientes y parte medico."""
    PRI = {1: (.001, .005), 2: (.05, .06), 3: (.16, .14), 4: (.40, .12)}; F = []
    for p in fpl["elements"]:
        if p["team"] != equipo_id or p["status"] == "u" or str(p["id"]) not in hist: continue
        h = [x for x in hist[str(p["id"])]["history"] if x["kickoff_time"][:10] < str(fecha)]
        w = np.array([.5 ** (k / 12) for k in range(len(h))][::-1]); m = np.array([x["minutes"] for x in h], float)
        s = lambda c: float((w * np.array([float(x[c]) for x in h])).sum()) if h else 0.
        mi = float((w * m).sum()) if h else 0.; xg, xa, go, am = s("expected_goals"), s("expected_assists"), s("goals_scored"), s("yellow_cards")
        for q in hist[str(p["id"])]["history_past"][-1:]:
            if q["season_name"].startswith(str(fecha.year - 1 if fecha.month >= 8 else fecha.year - 2)):
                k = .3; mi += k * q["minutes"]; xg += k * float(q["expected_goals"]); xa += k * float(q["expected_assists"]); go += k * q["goals_scored"]; am += k * q["yellow_cards"]
        a, b = PRI[p["element_type"]]; K = 600
        rg = (.75 * xg + .25 * go + a * K / 90) / (mi + K) * 90; ra = (xa + b * K / 90) / (mi + K) * 90; ry = (am + .17 * K / 90) / (mi + K) * 90
        r = h[-6:]; ini = [x["starts"] for x in r]; mt = [x["minutes"] for x in r if x["starts"]]; ms = [x["minutes"] for x in r if not x["starts"] and x["minutes"]]
        F.append(dict(id=p["id"], nombre=p["web_name"], completo=norm(p["first_name"] + " " + p["second_name"]), corto=norm(p["web_name"]), pos=p["element_type"], rg=rg, ra=ra, ry=ry,
                      ini=np.average(ini, weights=np.arange(1, len(ini) + 1)) if ini else 0., mt=np.mean(mt) if mt else 78., ms=np.mean(ms) if ms else 20., psup=len(ms) / max(1, len(r) - sum(ini)) if r else 0,
                      disp=1. if p["status"] == "a" else (p["chance_of_playing_next_round"] or 0) / 100, estado=p["status"], nota=p["news"], pen=p["penalties_order"]))
    d = pd.DataFrame(F); d["tit"] = 0.; d["ban"] = 0.; sin = []
    if once:
        for n, t in once.items():
            q = norm(n); c = d[(d.completo == q) | (d.corto == q)]
            if c.empty: c = d[[q in z or z in q or all(v in z for v in q.split()) for z in d.completo]]
            if c.empty: c = d[[z.split(".")[-1].strip() == q.split()[-1] for z in d.corto]]
            if len(c): d.loc[c.index[0], "tit" if t else "ban"] = 1.
            else: sin.append(n)
        d["pj"] = d.tit + d.ban * d.psup.clip(.25, .8)
    else:
        d["tit"] = (d.ini * d.disp).clip(0, .97)
        for n, v in ajustes.items(): d.loc[d.nombre == n, "tit"] = v
        for gk, tot in ((True, 1), (False, 10)):
            i = d.index[(d.pos == 1) == gk]
            for _ in range(30): d.loc[i, "tit"] = (d.tit[i] * tot / max(d.tit[i].sum(), .1)).clip(0, .97)
        d["pj"] = d.tit + (1 - d.tit) * d.disp * d.psup.clip(0, .8) * (d.pos != 1)
    d["min"] = d.tit * d.mt.clip(60, 90) + (d.pj - d.tit) * d.ms.clip(8, 35)
    d["wg"] = d.rg * d["min"] / 90; d["wa"] = d.ra * d["min"] / 90
    return d[d["min"] > 1].reset_index(drop=True), sin


def validar(d):
    """Backtest semanal de la temporada actual frente a cuotas Bet365 sin margen."""
    x = d[(d["div"] == "e0") & (d.Date >= d.Date.max() - pd.Timedelta(days=420)) & d.B365H.notna()]; F = []
    for s, g in x.groupby(pd.Grouper(key="Date", freq="7D")):
        if g.empty: continue
        R = ajustar(d, s, "mH", "mA")
        for r in g.itertuples():
            if r.HomeTeam not in R["at"] or r.AwayTeam not in R["at"]: continue
            M = matriz(*medias(R, r.HomeTeam, r.AwayTeam)); t = np.add.outer(np.arange(11), np.arange(11))
            F.append((*uno_x_dos(M), *desmargen([r.B365H, r.B365D, r.B365A]), "HDA".index(r.FTR), M[t > 2.5].sum(), M[1:, 1:].sum(), r.FTHG + r.FTAG > 2.5, min(r.FTHG, r.FTAG) > 0, r.B365H, r.B365D, r.B365A))
    F = np.array(F, float); y = F[:, 6].astype(int); i = np.arange(len(F)); ll = lambda p: float(-np.log(p[i, y]).mean())
    res = dict(n=len(F), logloss_modelo=ll(F[:, :3]), logloss_mercado=ll(F[:, 3:6]), logloss_azar=float(np.log(3)), acierto_modelo=float((F[:, :3].argmax(1) == y).mean()), acierto_mercado=float((F[:, 3:6].argmax(1) == y).mean()))
    for p in (.15, .25, .4): res[f"logloss_mezcla_{p}"] = ll(p * F[:, :3] + (1 - p) * F[:, 3:6])
    res["over25_brier"] = float(((F[:, 7] - F[:, 9]) ** 2).mean()); res["over25_base"] = float(F[:, 9].mean() * (1 - F[:, 9].mean()))
    q = np.r_[F[:, 0], F[:, 1], F[:, 2]]; z = np.r_[y == 0, y == 1, y == 2]; b = np.digitize(q, [.15, .25, .35, .45, .55, .65])
    W = PESO_MODELO; pm = W * F[:, :3] + (1 - W) * F[:, 3:6]; ev = pm * F[:, 11:14] - 1; g = ev > .02
    res["valor_n"] = int(g.sum()); res["valor_roi"] = float((np.where(np.arange(3)[None] == y[:, None], F[:, 11:14], 0)[g] - 1).mean()) if g.any() else None
    for nom, ch, ca, lam, lin in (("corners", "HC", "AC", 25, 9.5), ("tarjetas", "HY", "AY", 40, 3.5)):
        P = []
        for s, g in x.groupby(pd.Grouper(key="Date", freq="14D")):
            if g.empty: continue
            R = ajustar(d, s, ch, ca, lam); ant = d[(d["div"] == "e0") & (d.Date < s)]; T = ant[ch] + ant[ca]; ph = max(1.02, T.var() / T.mean() * .97)
            for r in g.itertuples():
                if r.HomeTeam in R["at"] and r.AwayTeam in R["at"]:
                    mu = sum(medias(R, r.HomeTeam, r.AwayTeam)); kk = mu / (ph - 1); sim = np.random.default_rng(1).negative_binomial(kk, kk / (kk + mu), 4000)
                    P.append(((sim > lin).mean(), getattr(r, ch) + getattr(r, ca) > lin))
        P = np.array(P, float); m = P[:, 1].mean(); res[nom + "_brier"] = float(((P[:, 0] - P[:, 1]) ** 2).mean()); res[nom + "_base"] = float(m * (1 - m)); res[nom + "_p_real"] = [float(P[:, 0].mean()), float(m)]
    res["calibracion"] = [dict(p=float(q[b == k].mean()), real=float(z[b == k].mean()), n=int((b == k).sum())) for k in range(7) if (b == k).sum()]
    return res


if __name__ == "__main__":
    d = cargar(); print(json.dumps(validar(d), indent=1)); h = d.Date.max() + pd.Timedelta(days=1); R = ajustar(d, h, "mH", "mA")
    print(sorted(((round(R["at"][t] + R["de"][t], 2), t) for t in d[(d["div"] == "e0") & (d.Date > h - pd.Timedelta(days=140))].HomeTeam.unique()), reverse=True))
    for a, b in (("Coventry", "Chelsea"), ("Man United", "Nott'm Forest"), ("Crystal Palace", "Arsenal")): print(a, b, medias(R, a, b), uno_x_dos(matriz(*medias(R, a, b))).round(3))
    import datetime as dt; from datos import RAIZ; fe = dt.date(2026, 12, 27); D = RAIZ / "datos" / str(fe)
    H = json.loads((D / "fpl_hist.json").read_text()); fpl = json.loads((HIST / "fpl.json").read_text(encoding="utf-8"))
    for ev, ids in (("401879195", (16, 18)), ("401878735", (8, 1)), ("401878736", (7, 6))):
        S = json.loads((D / f"sum_{ev}.json").read_text(encoding="utf-8"))
        for t, r in zip(ids, S["rosters"]):
            j, sin = jugadores(fpl, H, t, {p["athlete"]["displayName"]: p["starter"] for p in r.get("roster", [])}, fe, {}); print("\n", r["team"]["displayName"], "sin casar:", sin, "tit", j.tit.sum().round(1))
            print(j.sort_values("wg", ascending=False).head(9)[["nombre", "rg", "ra", "tit", "pj", "min", "wg", "disp"]].round(2).to_string())
