"""Modelo propio de Eagle Eye. Solo usa partidos y jugadores: ninguna cuota entra en sus pronosticos.
Capa 1: fuerza de ataque y defensa (premier.ajustar, nfl.ratings). Capa 2: Elo, ascensos, eficacia por jugada, descanso y clima, con
pesos aprendidos de partidos anteriores. Cada dia intenta reajustarse y solo cambia si mejora los ultimos partidos, que no ha usado."""
import datetime as dt, json
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd
import nfl, premier
from datos import HIST, RAIZ, SITE, bajar

VERSION = 2; F = RAIZ / "datos" / "propio.json"; BASE = RAIZ / "base_propia.json"; JUG = HIST / "epl_jug.json"
VIDA_EPL, EXAMEN = 200, 50        # semivida en dias; partidos que se reservan para examinar cada cambio
MG, TT = ["mb", "elo", "ep", "desc", "neu", "qd"], ["tb", "t4", "cub", "vi", "fr", "ept", "ypt", "ligt"]


# ------------------------------------------------------------ Premier: capa 2
def elo_epl(d, E=None, ul=None):
    """Elo con margen de goles. Devuelve la diferencia antes de cada partido y el estado final."""
    E = dict(E or {}); out = []
    for r in d.itertuples():
        b = lambda t: E.get(t, 1500 if r.div == "e0" else 1330); a, c = b(r.HomeTeam), b(r.AwayTeam); p = 1 / (1 + 10 ** (-(a + 60 - c) / 400)); g = r.FTHG - r.FTAG
        k = 18 * (1 + .5 * np.log1p(max(abs(g) - 1, 0))) * (.5 * (np.sign(g) + 1) - p); out.append((a - c) / 400); E[r.HomeTeam] = a + k; E[r.AwayTeam] = c - k
    return np.array(out), E


def x_epl(lh, la, elo, ph, pa):
    lh, la, elo, ph, pa = (np.atleast_1d(np.asarray(v, float)) for v in (lh, la, elo, ph, pa)); o = np.ones(len(lh))
    return np.column_stack([o, o, np.log(lh), elo, ph, pa]), np.column_stack([o, 0 * o, np.log(la), -elo, pa, ph])


def fit_epl(M, lam=20.):
    XH, XA = x_epl(*M[:, :5].T); X, y = np.r_[XH, XA], np.r_[M[:, 5], M[:, 6]]; p0 = np.array([0, 0, 1., 0, 0, 0]); b = p0.copy(); P = np.eye(6) * lam; P[0, 0] = P[1, 1] = .01
    for _ in range(15): mu = np.exp(np.clip(X @ b, -3, 2.5)); b = b + np.linalg.solve(X.T @ (X * mu[:, None]) + P, X.T @ (y - mu) - P @ (b - p0))
    return b


def goles(b, *x):
    XH, XA = x_epl(*x); return np.exp(XH @ b), np.exp(XA @ b)


def res_epl(lh, la): return np.array([premier.uno_x_dos(premier.matriz(a, c)) for a, c in zip(lh, la)])


def ll_epl(b, M):
    P = res_epl(*goles(b, *M[:, :5].T)); y = np.where(M[:, 5] > M[:, 6], 0, np.where(M[:, 5] == M[:, 6], 1, 2)); return -np.log(P[np.arange(len(P)), y])


# ------------------------------------------------------------ NFL: capa 2
def fit_nfl(X, y, s, lam):
    """Regresion ridge sobre variables tipificadas; las temporadas viejas pesan menos."""
    mu, sd = X.mean(0), X.std(0) + 1e-9; Z = np.c_[np.ones(len(X)), (X - mu) / sd]; w = .5 ** ((s.max() - s) / 8); P = np.eye(Z.shape[1]) * lam; P[0, 0] = 0
    b = np.linalg.solve(Z.T @ (Z * w[:, None]) + P, Z.T @ (w * y)); return np.r_[b[0] - (b[1:] * mu / sd).sum(), b[1:] / sd]


def lineal(b, X): return b[0] + np.atleast_2d(X) @ np.asarray(b[1:])


def elo_nfl(g):
    E, uq, se, out = {}, {}, None, []
    for r in g.itertuples():
        if r.season != se: E = {k: 1500 + .67 * (v - 1500) for k, v in E.items()}; se = r.season
        a, c = E.get(r.home_team, 1500), E.get(r.away_team, 1500); out.append(((a - c) / 25, int(uq.get(r.home_team) not in (None, r.home_qb_id)) - int(uq.get(r.away_team) not in (None, r.away_qb_id))))
        if r.home_score == r.home_score:
            d = r.home_score - r.away_score; p = 1 / (1 + 10 ** (-(a + 48 - c) / 400)); k = 20 * np.log1p(abs(d)) * (2.2 / ((a - c) * np.sign(d) * .001 + 2.2)) * (.5 * (np.sign(d) + 1) - p)
            E[r.home_team] = a + k; E[r.away_team] = c - k; uq[r.home_team], uq[r.away_team] = r.home_qb_id, r.away_qb_id
    return pd.DataFrame(out, index=g.index, columns=["elo", "qd"]), uq


def eficacia(T):
    """Puntos esperados y yardas por jugada, a favor y en contra, de cada equipo."""
    T = T.copy(); T["off"] = T.passing_epa.fillna(0) + T.rushing_epa.fillna(0); T["ypp"] = (T.passing_yards.fillna(0) + T.rushing_yards.fillna(0)) / (T.attempts + T.carries + T.sacks_suffered).clip(lower=20); T["t"] = T.season * 100 + T.week
    T = T.merge(T[["t", "team", "off", "ypp"]].rename(columns=dict(team="opponent_team", off="def_", ypp="dypp")), on=["t", "opponent_team"]).sort_values("t"); C = {t: (x.t.values, x[["off", "def_", "ypp", "dypp"]].values, x.season.values) for t, x in T.groupby("team")}
    def f(t, s, w):
        if t not in C: return np.zeros(4)
        a, v, ss = C[t]; k = a < s * 100 + w; v, ss = v[k][-20:], ss[k][-20:]
        if len(v) < 4: return np.array([0, 0, 5.3, 5.3])
        q = .5 ** (np.arange(len(v))[::-1] / 7) * np.where(ss < s, .5, 1); return ((v * q[:, None]).sum(0) + np.array([0, 0, 5.3, 5.3]) * 1.5) / (q.sum() + 1.5)
    return f


def ratings_nfl(g, hasta):
    v = nfl.VIDA; nfl.VIDA = 400
    try: r4 = nfl.ratings(g, hasta)
    finally: nfl.VIDA = v
    return nfl.ratings(g, hasta), r4


def fila_nfl(r, R, R4, ef, elo, qd, ligt, qh, qa, viento=8.):
    """Variables de un partido con lo que se sabia antes de jugarlo."""
    n = r.location == "Neutral"; h, a = nfl.esperado(R, r.home_team, r.away_team, qh, qa, n); h4, a4 = nfl.esperado(R4, r.home_team, r.away_team, qh, qa, n); H, A = ef(r.home_team, r.season, r.week), ef(r.away_team, r.season, r.week)
    cub = float(r.roof in ("dome", "closed")); num = lambda x, z: z if x is None or x != x else float(x)
    return dict(mb=h - a, elo=elo, ep=H[0] - H[1] - A[0] + A[1], desc=float(np.clip(num(r.home_rest, 7) - num(r.away_rest, 7), -7, 7)), neu=float(n), qd=float(qd), tb=h + a, t4=h4 + a4, cub=cub, vi=0. if cub else num(r.wind, viento), fr=0. if cub else float(np.clip(45 - num(r.temp, 55), 0, 40)),
                ept=H[0] + H[1] + A[0] + A[1], ypt=H[2] + H[3] + A[2] + A[3], ligt=ligt)


def tabla_nfl(g, T, desde, solo=None):
    """Una fila por partido jugado desde esa temporada, calculada semana a semana sin mirar el futuro."""
    g = g.sort_values(["gameday", "game_id"]); e, _ = elo_nfl(g); ef = eficacia(T); lig = g.groupby("season").total.mean(); out = []
    for (s, w), x in g[g.home_score.notna() & (g.season >= desde)].groupby(["season", "week"]):
        R, R4 = ratings_nfl(g, x.gameday.min())
        for r in x.itertuples():
            if r.home_team in R["of"] and r.away_team in R["of"]: out.append(dict(s=int(s), **fila_nfl(r, R, R4, ef, e.elo[r.Index], e.qd[r.Index], lig.get(s - 1, 45.), r.home_qb_id, r.away_qb_id), y=r.home_score - r.away_score, yt=r.home_score + r.away_score, lm=r.spread_line, lt=r.total_line))
    return pd.DataFrame(out)


# ------------------------------------------------------------ aprendizaje: solo se acepta lo que mejora partidos no usados
def _estado(): return json.loads(F.read_text(encoding="utf-8")) if F.exists() else {}


def reajusta(P, k, fecha, n, ajusta, falla):
    """P[k]: pesos en uso. Entrena sin los ultimos partidos, los usa de examen y cambia solo si el error medio baja."""
    v = P.get(k)
    if not v: v = P[k] = dict(b=[float(x) for x in ajusta(0)], desde=fecha, n=n, exam=[])      # punto de partida: temporadas cerradas
    if v["n"] == n: return np.array(v["b"])
    c = ajusta(EXAMEN); a, b = float(np.mean(falla(np.array(v["b"])))), float(np.mean(falla(c))); ok = b < a - 1e-4
    v["exam"] = (v["exam"] + [dict(f=fecha, antes=round(a, 4), despues=round(b, 4), ok=int(ok), n=min(EXAMEN, n))])[-40:]; v["n"] = n
    if ok: v["b"] = [float(x) for x in c]; v["desde"] = fecha
    return np.array(v["b"])


def prepara_epl(d, fecha):
    """Deja listo el modelo de la Premier para un dia: fuerza de los equipos, Elo, ascendidos y pesos aprendidos."""
    B = json.loads(BASE.read_text())["epl"]; hoy = pd.Timestamp(fecha); d = d[d.Date < hoy]; v = d[d.Date > pd.Timestamp(B["hasta"])]; e, E = elo_epl(v, B["elo"]); v = v.assign(elo=e); temp = lambda f: f.year if f.month >= 8 else f.year - 1; T = {}
    for y, x in d[d["div"] == "e0"].groupby(d.Date.map(temp)): T[y] = set(x.HomeTeam) | set(x.AwayTeam)
    asc = lambda t, f: int(temp(f) - 1 in T and t not in T[temp(f) - 1]); N = []; n0 = len(B["filas"])
    for s, q in v[v["div"] == "e0"].groupby(pd.Grouper(key="Date", freq="7D")):
        if q.empty: continue
        R = premier.ajustar(d, s, "mH", "mA", vida=VIDA_EPL)
        for r in q.itertuples():
            if r.HomeTeam in R["at"] and r.AwayTeam in R["at"]: N.append((*premier.medias(R, r.HomeTeam, r.AwayTeam), r.elo, asc(r.HomeTeam, r.Date), asc(r.AwayTeam, r.Date), r.FTHG, r.FTAG))
    M = np.array(B["filas"] + N, float); P = _estado(); aj = lambda c: fit_epl(M[:len(M) - c] if c else M[:n0]); b = reajusta(P, "epl", str(fecha), len(M), aj, lambda z: ll_epl(z, M[-EXAMEN:])); F.write_text(json.dumps(P), encoding="utf-8")
    R = premier.ajustar(d, hoy, "mH", "mA", vida=VIDA_EPL)
    def pred(h, a):
        x = (*premier.medias(R, h, a), (E.get(h, 1430) - E.get(a, 1430)) / 400, asc(h, hoy), asc(a, hoy)); lh, la = goles(b, *x); return float(lh[0]), float(la[0]), x
    return pred


def prepara_nfl(g, T, fecha):
    B = json.loads(BASE.read_text())["nfl"]; hoy = pd.Timestamp(fecha); g = g.sort_values(["gameday", "game_id"]); gp = g[(g.gameday < hoy) | g.home_score.isna()]; Z = pd.DataFrame(B["filas"], columns=B["col"]); n0 = len(Z); N = tabla_nfl(gp[gp.gameday < hoy], T, int(B["hasta"]) + 1)
    if len(N): Z = pd.concat([Z, N[B["col"]]], ignore_index=True)
    P = _estado(); s = Z.s.values
    def ap(k, C, y, lam): X, Y = Z[C].values.astype(float), Z[y].values.astype(float); return reajusta(P, k, str(fecha), len(Z), lambda c: fit_nfl(X[:len(X) - c] if c else X[:n0], Y[:len(X) - c] if c else Y[:n0], s[:len(X) - c] if c else s[:n0], lam), lambda b: np.abs(lineal(b, X[-EXAMEN:]) - Y[-EXAMEN:]))
    bm, bt = ap("nfl_margen", MG, "y", 300), ap("nfl_total", TT, "yt", 100); F.write_text(json.dumps(P), encoding="utf-8")
    R, R4 = ratings_nfl(g, hoy); e, uq = elo_nfl(g[(g.gameday < hoy + pd.Timedelta(days=8))]); ef = eficacia(T); lig = g.groupby("season").total.mean()
    def pred(r, qh, qa):
        qd = int(uq.get(r.home_team) not in (None, qh)) - int(uq.get(r.away_team) not in (None, qa)); x = fila_nfl(r, R, R4, ef, e.elo[r.name], qd, lig.get(r.season - 1, 45.), qh, qa); m, t = float(lineal(bm, [x[c] for c in MG])[0]), float(lineal(bt, [x[c] for c in TT])[0]); return max(7., (t + m) / 2), max(7., (t - m) / 2), x
    return pred


# ------------------------------------------------------------ Premier: tiros, faltas, fueras de juego, entradas y paradas de cada jugador
CE = ("ti", "tp", "fc", "fr", "fj"); RIV = dict(ti="ti", tp="tp", fc="fr", fr="fc", fj="fj")


def _partido(e):
    j = json.loads(bajar(f"{SITE}soccer/eng.1/summary?event={e[0]}", 2)); T = []
    for t in j.get("rosters", []):
        P = []
        for p in t.get("roster", []):
            s = {x["name"]: x.get("value") or 0 for x in p.get("stats", [])}
            if s.get("appearances") or p["starter"]: P.append([str(p["athlete"]["id"]), p["athlete"]["displayName"], int(p["starter"]), int(bool(p.get("subbedOut"))), *(int(s.get(k, 0)) for k in ("totalShots", "shotsOnTarget", "foulsCommitted", "foulsSuffered", "offsides", "saves", "yellowCards"))])
        T.append([t["team"]["displayName"], t["homeAway"], P])
    return e[0], dict(f=e[1][:10], t=T)


def baja_jugadores(fecha):
    """Añade los partidos que falten desde el ultimo guardado. Si ESPN no responde se sigue con lo que hay."""
    R = json.loads(JUG.read_text(encoding="utf-8")) if JUG.exists() else {}; ini = dt.date(fecha.year if fecha.month >= 8 else fecha.year - 1, 8, 1); u = max([dt.date.fromisoformat(x["f"]) for x in R.values()] + [ini]) - dt.timedelta(days=4)
    dias = [max(u, ini) + dt.timedelta(days=i) for i in range((fecha - max(u, ini)).days + 1)]
    def cal(a):
        try: return [(e["id"], e["date"]) for e in json.loads(bajar(f"{SITE}soccer/eng.1/scoreboard?dates={a:%Y%m%d}", 2))["events"] if e["status"]["type"]["completed"]]
        except Exception: return []
    def uno(e):
        try: return _partido(e)
        except Exception: return None
    with ThreadPoolExecutor(5) as ex: X = {x[0]: x for r in ex.map(cal, dias) for x in r if x[0] not in R}; N = [x for x in ex.map(uno, X.values()) if x and len(x[1]["t"]) == 2 and x[1]["t"][0][2]]
    if N: R |= dict(N); JUG.write_text(json.dumps(R), encoding="utf-8")
    return R


class Fichas:
    """Ritmo de cada jugador por 90 minutos: lo reciente pesa mas, y con pocos minutos se acerca a la media de su puesto."""
    def __init__(self, R, hasta, pos=None):
        self.J, eq, liga = {}, {}, []; self.pos = pos or {}
        for x in sorted((x for x in R.values() if x["f"] < str(hasta)), key=lambda x: x["f"]):
            S = [np.array([p[4:9] for p in t[2]], float).sum(0) for t in x["t"]]
            for k, t in enumerate(x["t"]):
                eq.setdefault(t[0], []).append(S[1 - k]); liga.append(S[k])
                for p in t[2]: self.J.setdefault(p[0], []).append((x["f"], (72 if p[3] else 90) if p[2] else 22, p[2], p[4:9], t[0]))
        self.liga = np.mean(liga, 0) if liga else np.ones(5); self.eq = {t: (np.sum(v, 0) + 6 * self.liga) / (len(v) + 6) / self.liga for t, v in eq.items()}; A = {}
        for i, L in self.J.items():
            for _, m, _, v, _ in L: q = A.setdefault(self.pos.get(i, 0), [np.zeros(5), 0.]); q[0] += v; q[1] += m / 90
        T = [sum(q[0] for q in A.values()) if A else np.zeros(5), sum(q[1] for q in A.values()) or 1]; self.med = {k: (q[0] + 20 * T[0] / T[1]) / (q[1] + 20) for k, q in A.items()}; self.med[None] = T[0] / T[1]
    def ritmo(self, i, rival=None, K=4.):
        L = self.J.get(str(i), [])[::-1]; pr = self.med.get(self.pos.get(str(i), 0), self.med[None]); s, m = K * pr, K
        for k, (_, mi, _, v, _) in enumerate(L): w = .5 ** (k / 12); s = s + w * np.array(v, float); m += w * mi / 90
        f = self.eq.get(rival, np.ones(5)); f = f[[CE.index(RIV[c]) if c in ("fc", "fr") else j for j, c in enumerate(CE)]]; return s / m * f ** .7


def al_menos(mu, k, fi=1.25):
    """P(X >= k) con una binomial negativa: los recuentos de jugador varian mas que en una Poisson."""
    from math import exp, lgamma, log
    mu = max(float(mu), 1e-4); r = mu / (fi - 1); return 1 - sum(exp(lgamma(r + j) - lgamma(r) - lgamma(j + 1) - r * log(fi) + j * log((fi - 1) / fi)) for j in range(int(k)))


def mezcla(ritmo, k, tit, pj, mt, ms, fi=1.25):
    """Si juega: parte de las veces sale de titular y parte desde el banquillo."""
    q = tit / max(pj, tit, 1e-6); return q * al_menos(ritmo * mt / 90, k, fi) + (1 - q) * al_menos(ritmo * ms / 90, k, fi)
