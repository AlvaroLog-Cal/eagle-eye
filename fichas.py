"""Fichas de jugadores y equipos (estadisticas reales, sin modelo) para que el usuario analice por su cuenta."""
import pandas as pd
import nfl, premier

FN = {"Man Utd": "Man United", "Spurs": "Tottenham", "Ipswich Town": "Ipswich", "Hull City": "Hull", "Coventry City": "Coventry", "Leicester City": "Leicester"}
n1 = lambda x: round(float(x), 1)
n2 = lambda x: round(float(x), 2)


def _rangos(T, filas):
    """filas: (etiqueta, columna, mejor_si_alto, decimales). Devuelve {equipo: [[etiqueta, valor, puesto], ...]}"""
    R = {c: T[c].rank(ascending=not alto, method="min") for _, c, alto, _ in filas}
    return {t: [[e, round(float(T[c][t]), d), int(R[c][t])] for e, c, _, d in filas] for t in T.index}


def nfl_fichas(pw, g, ms, fecha):
    temp = int(pw.season.max()); d = pw[pw.season == temp]; ant = pw[pw.season == temp - 1]; hoy = pd.Timestamp(fecha); J = {}
    Tq = d.groupby(["t", "team"])[["targets", "carries"]].sum()
    res = {(r.week, t): (pf, pc) for r in g[(g.season == temp) & g.home_score.notna()].itertuples() for t, pf, pc in ((r.home_team, r.home_score, r.away_score), (r.away_team, r.away_score, r.home_score))}
    def log(x):
        F = []
        for r in x.sort_values("t").itertuples():
            q = Tq.loc[(r.t, r.team)]; s = res.get((r.week, r.team), (0, 0))
            F.append(dict(s=int(r.week), r=r.opponent_team, c=int(str(r.game_id).endswith("_" + r.team)), m=f"{int(s[0])}-{int(s[1])}", car=int(r.carries), yc=int(r.rushing_yards), tc=int(r.rushing_tds), tg=int(r.targets), re=int(r.receptions), yr=int(r.receiving_yards), tr=int(r.receiving_tds),
                          td=int(r.rushing_tds + r.receiving_tds), x=n2(r.xt + r.xr), pt=round(100 * r.targets / max(q.targets, 1)), pc=round(100 * r.carries / max(q.carries, 1)), cp=int(r.completions), at=int(r.attempts), yp=int(r.passing_yards), tp=int(r.passing_tds), it=int(r.passing_interceptions)))
        return F
    ids = {j["id"] for m in ms for j in m["jug"]} | {m[k]["qbid"] for m in ms for k in ("local", "visita")}
    D, A = dict(tuple(d[d.player_id.isin(ids)].groupby("player_id"))), dict(tuple(ant[ant.player_id.isin(ids)].groupby("player_id")))
    for i in ids:
        a = A.get(i); J[i] = dict(log=log(D[i]) if i in D else [], ant=None if a is None else dict(t=temp - 1, pj=len(a), td=int((a.rushing_tds + a.receiving_tds).sum()), yc=int(a.rushing_yards.sum()), yr=int(a.receiving_yards.sum()), re=int(a.receptions.sum()), yp=int(a.passing_yards.sum()), tp=int(a.passing_tds.sum()), it=int(a.passing_interceptions.sum())))
    # equipos
    G = g[(g.season == temp) & g.home_score.notna() & (g.gameday < hoy)]; L = []
    for r in G.itertuples():
        for t, o, c, pf, pc, s in ((r.home_team, r.away_team, 1, r.home_score, r.away_score, r.spread_line), (r.away_team, r.home_team, 0, r.away_score, r.home_score, -r.spread_line)):
            L.append(dict(t=t, s=int(r.week), r=o, c=c, pf=int(pf), pc=int(pc), sp=-s, ats=(pf - pc > s) - (pf - pc < s), ou=(pf + pc > r.total_line) - (pf + pc < r.total_line), tl=r.total_line))
    L = pd.DataFrame(L); T = L.groupby("t").agg(pf=("pf", "mean"), pc=("pc", "mean"))
    c = {"passing_yards": "yp", "rushing_yards": "yc", "passing_tds": "tp", "rushing_tds": "tc", "passing_interceptions": "it", "sacks_suffered": "sk"}
    for k, pre in (("team", ""), ("opponent_team", "d")):
        T = T.join((d.groupby(k)[list(c)].sum().div(d.groupby(k).week.nunique(), axis=0)).rename(columns=lambda x: pre + c[x]))
    R = _rangos(T, [("Puntos a favor", "pf", 1, 1), ("Puntos en contra", "pc", 0, 1), ("Yardas de pase", "yp", 1, 0), ("Yardas de carrera", "yc", 1, 0), ("TD de pase", "tp", 1, 2), ("TD de carrera", "tc", 1, 2), ("Yardas de pase concedidas", "dyp", 0, 0), ("Yardas de carrera concedidas", "dyc", 0, 0),
                    ("TD de pase concedidos", "dtp", 0, 2), ("TD de carrera concedidos", "dtc", 0, 2), ("Intercepciones lanzadas", "it", 0, 2), ("Intercepciones logradas", "dit", 1, 2), ("Sacks recibidos", "sk", 0, 1), ("Sacks logrados", "dsk", 1, 1)])
    # que concede cada defensa por posicion
    pos = d.position.replace("FB", "RB"); td = d.assign(p=pos, td=d.rushing_tds + d.receiving_tds, y=d.rushing_yards + d.receiving_yards); nw = d.groupby("opponent_team").week.nunique()
    P = {q: (td[td.p == q].groupby("opponent_team")[["td", "y"]].sum().div(nw, axis=0).fillna(0)) for q in ("RB", "WR", "TE")}; E = {}
    for m in ms:
        for k in ("local", "visita"):
            t = nfl.ALIAS.get(m[k]["abr"], m[k]["abr"]); x = L[L.t == t].sort_values("s"); w = lambda z: f"{int((z > 0).sum())}-{int((z < 0).sum())}" + (f"-{int((z == 0).sum())}" if (z == 0).any() else ""); m[k]["ek"] = "N" + t
            E["N" + t] = dict(n=m[k]["nombre"], l="NFL", de=32, rec=w(x.pf - x.pc), ats=w(x.ats), ou=w(x.ou), casa=w((x.pf - x.pc)[x.c == 1]), fuera=w((x.pf - x.pc)[x.c == 0]), f=R[t], res=x[["s", "r", "c", "pf", "pc", "sp", "tl", "ats", "ou"]].values.tolist(),
                              pos=[[q, n2(P[q].td[t]), int(P[q].td.rank(ascending=False, method="min")[t]), round(float(P[q].y[t]))] for q in P])
    return J, E


def epl_fichas(d, H, fpl, ms, fecha, FD, PJ=None):
    ab = {t["id"]: t["short_name"] for t in fpl["teams"]}; J = {}; hoy = pd.Timestamp(fecha); AL = {}
    # la casa de apuestas y la Premier numeran distinto a cada jugador: se unen por nombre para que sea uno solo
    EL = [(p, premier.norm(p["first_name"] + " " + p["second_name"]), premier.norm(p["web_name"])) for p in fpl["elements"] if str(p["id"]) in H]; de = {t["name"]: t["id"] for t in fpl["teams"]}
    for m in ms:
        eq = {i for n, i in de.items() for k in ("local", "visita") if {FN.get(n, n), n} & {FD.get(m[k]["nombre"], m[k]["nombre"]), m[k]["nombre"], m[k]["corto"]}}; ju = [x for x in EL if x[0]["team"] in eq]; hechos = {j["id"] for j in m["jug"]}; X = []
        for i, n in {a["k"][3]: a["jugador"] for a in m["apuestas"] if a.get("solo") and a["k"][3]}.items():
            q = premier.norm(n); u = set(q.split())
            for f in (lambda z, w: z == q or w == q, lambda z, w: q in z or z in q or u <= set(z.split()), lambda z, w: w.split(".")[-1].strip() == q.split()[-1] or set(w.split()) <= u):
                r = [p for p, z, w in ju if f(z, w)]
                if r: break
            if len(r) == 1:
                AL[str(i)] = "f" + str(r[0]["id"])
                if r[0]["id"] not in hechos: hechos.add(r[0]["id"]); X.append(dict(id=r[0]["id"]))
        AT = {}
        for a in m["apuestas"]:
            i = str(a["k"][3] or "")
            if i[:1] == "f" and i[1:].isdigit(): AT[int(i[1:])] = a.get("at") or AT.get(int(i[1:]))
        X += [dict(id=i) for i in AT if i not in hechos and str(i) in H]; X = list({x["id"]: x for x in X}.values())
        for j in m["jug"] + X:
            h = H[str(j["id"])]; F = []; es = {x[0]: x[3] for x in (PJ or {}).get(str(AT.get(j["id"])), [])}      # tiros, faltas y fueras de juego de ESPN, por fecha
            for x in h["history"]:
                if x["kickoff_time"][:10] >= str(fecha) or not x["minutes"]: continue
                a, b = x["team_h_score"], x["team_a_score"]; c = int(x["was_home"])
                F.append(dict(s=x["round"], r=ab[x["opponent_team"]], c=c, m=f"{a}-{b}" if c else f"{b}-{a}", mi=x["minutes"], g=x["goals_scored"], xg=n2(x["expected_goals"]), a=x["assists"], xa=n2(x["expected_assists"]), am=x["yellow_cards"], en=x.get("tackles"), pa=x.get("saves")))
                if x["kickoff_time"][:10] in es: F[-1].update(zip(("ti", "tp", "fc", "fr", "fj"), es[x["kickoff_time"][:10]]))
            q = h["history_past"][-1:]; J["f" + str(j["id"])] = dict(log=F, ant=dict(t=q[0]["season_name"], mi=q[0]["minutes"], g=q[0]["goals_scored"], a=q[0]["assists"], xg=n1(q[0]["expected_goals"]), am=q[0]["yellow_cards"]) if q else None); j["id"] = "f" + str(j["id"])
    x = d[(d["div"] == "e0") & (d.Date < hoy)]; ini = pd.Timestamp(year=hoy.year if hoy.month >= 8 else hoy.year - 1, month=8, day=1); x = x[x.Date >= ini]; L = []
    for r in x.itertuples():
        for t, o, c, s in ((r.HomeTeam, r.AwayTeam, 1, ("FTHG", "FTAG", "xH", "xA", "HS", "HST", "AST", "HC", "AC", "HY")), (r.AwayTeam, r.HomeTeam, 0, ("FTAG", "FTHG", "xA", "xH", "AS", "AST", "HST", "AC", "HC", "AY"))):
            v = [getattr(r, k) for k in s]; L.append(dict(zip(("gf", "gc", "xf", "xc", "ti", "tp", "tpc", "co", "coc", "am"), v), t=t, r=o, c=c, f=r.Date.strftime("%d/%m"), d=r.Date))
    L = pd.DataFrame(L); L["pt"] = (L.gf > L.gc) * 3 + (L.gf == L.gc); L["cero"] = (L.gc == 0) * 100; L["amb"] = ((L.gf > 0) & (L.gc > 0)) * 100; L["ov"] = (L.gf + L.gc > 2.5) * 100
    T = L.groupby("t")[["pt", "gf", "gc", "xf", "xc", "ti", "tp", "tpc", "co", "coc", "am", "cero", "amb", "ov"]].mean()
    R = _rangos(T, [("Puntos por partido", "pt", 1, 2), ("Goles a favor", "gf", 1, 2), ("Goles en contra", "gc", 0, 2), ("Goles esperados (xG)", "xf", 1, 2), ("xG concedido", "xc", 0, 2), ("Tiros", "ti", 1, 1), ("Tiros a puerta", "tp", 1, 1), ("Tiros a puerta concedidos", "tpc", 0, 1), ("Córners a favor", "co", 1, 1),
                    ("Córners en contra", "coc", 0, 1), ("Tarjetas amarillas", "am", 0, 1), ("% con portería a cero", "cero", 1, 0), ("% en que marcan los dos", "amb", 1, 0), ("% con más de 2,5 goles", "ov", 1, 0)]); E = {}
    for m in ms:
        for k in ("local", "visita"):
            t = FD.get(m[k]["nombre"], m[k]["nombre"]); y = L[L.t == t].sort_values("d"); w = lambda z: f"{int((z.gf > z.gc).sum())}-{int((z.gf == z.gc).sum())}-{int((z.gf < z.gc).sum())}"; m[k]["ek"] = "P" + t; nn = {x["id"]: FN.get(x["name"], x["name"]) for x in fpl["teams"]}; ti = next((x["id"] for x in fpl["teams"] if FN.get(x["name"], x["name"]) == t), None)
            hs = max((H[str(p["id"])]["history"] for p in fpl["elements"] if p["team"] == ti and str(p["id"]) in H), key=lambda h: len(h) * (len({z["was_home"] for z in h[-6:]}) > 0), default=[]); extra = []
            for z in hs:
                if z["kickoff_time"][:10] < str(fecha) and z["team_h_score"] is not None:
                    m[k]["descanso"] = (hoy - pd.Timestamp(z["kickoff_time"][:10])).days; c = int(z["was_home"]); ag = (z["team_h_score"], z["team_a_score"])
                    if pd.Timestamp(z["kickoff_time"][:10]) > y.d.iloc[-1]: extra.append([pd.Timestamp(z["kickoff_time"]).strftime("%d/%m"), nn[z["opponent_team"]], c, *(ag if c else ag[::-1]), None, None])
            E["P" + t] = dict(n=m[k]["nombre"], l="Premier", de=20, rec=w(y), casa=w(y[y.c == 1]), fuera=w(y[y.c == 0]), hasta=y.f.iloc[-1], f=R[t], res=[[a.f, a.r, a.c, int(a.gf), int(a.gc), n2(a.xf), n2(a.xc)] for a in y.itertuples()] + extra)
    return J, E, AL
