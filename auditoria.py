"""Revision diaria de las bases de datos: que esten al dia, completas, sin repetidos y que las fuentes coincidan entre si.
Uso:  python auditoria.py"""
import datetime as dt, json, re
import numpy as np, pandas as pd
from datos import HIST, RAIZ, bajar, SITE

F = RAIZ / "datos" / "auditoria.json"
FPL = {"Man City": "Man City", "Man Utd": "Man United", "Spurs": "Tottenham"}


def revisar(fecha=None):
    fecha = fecha or dt.date.today(); C, S = [], []; ant = json.loads(F.read_text(encoding="utf-8")) if F.exists() else {}
    def c(n, e, d): C.append(dict(n=n, e=e, d=re.sub(r"(?<=\d),(?=\d{3})", ".", d)))
    def fuente(n, que, filas, ult): S.append(dict(n=n, que=que, filas=int(filas), hasta=str(ult)[:10]))
    leer = lambda f: pd.read_csv(HIST / f, low_memory=False, encoding="utf-8-sig", encoding_errors="replace")
    g = leer("nfl_games.csv"); j = g[g.home_score.notna()]; T = int(g.season.max()); fuente("nflverse, partidos", "Resultados, cuotas de cierre, clima y descanso desde 1999", len(j), j.gameday.max())
    # 1 completos
    p = g[(g.season == T) & (pd.to_datetime(g.gameday) < pd.Timestamp(fecha) - pd.Timedelta(days=2)) & g.home_score.isna()]; c("NFL: partidos sin resultado", "bien" if p.empty else "aviso", "Todos los partidos de hace más de dos días tienen marcador." if p.empty else f"Faltan {len(p)}: {', '.join(p.game_id.head(4))}.")
    r = int(g.game_id.duplicated().sum()); c("NFL: partidos repetidos", "bien" if not r else "error", f"{r} repetidos en {len(g):,}.")
    m = j[(j.season >= 2006) & j.home_moneyline.notna()]; f = lambda a: np.where(a > 0, 100 / (a + 100), a.abs() / (a.abs() + 100)); q = f(m.home_moneyline) + f(m.away_moneyline); x = int(((q < .99) | (q > 1.15)).sum()); s = int(((np.sign(m.spread_line) * (f(m.home_moneyline) - f(m.away_moneyline))) < -.1).sum())
    c("NFL: cuotas imposibles", "bien" if x + s <= 5 else "aviso", f"{x} con un margen fuera de lo normal y {s} donde el favorito no coincide con el hándicap, de {len(m):,}.")
    # 2 jugadores
    w = pd.concat([leer(f"nfl_pw{i}.csv") for i in (0, 1)]); fuente("nflverse, jugadores", "Estadísticas de cada jugador por partido, dos temporadas", len(w), f"semana {int(w[w.season == T].week.max())}")
    r = int(w.duplicated(["player_id", "season", "week"]).sum()); c("NFL: jugadores repetidos", "bien" if not r else "error", f"{r} filas repetidas de {len(w):,}.")
    h = set(zip(j[j.season == T].week, j[j.season == T].home_team)) | set(zip(j[j.season == T].week, j[j.season == T].away_team)); k = h - set(zip(w[w.season == T].week, w[w.season == T].team)); reciente = {z for z in k if z[0] >= j[j.season == T].week.max()}
    c("NFL: partidos sin estadísticas de jugadores", "bien" if not k else "aviso" if k == reciente else "error", "Todos los partidos jugados tienen estadísticas." if not k else f"Faltan {len(k)} equipos{' de la última semana: la fuente tarda un día en publicarlas' if k == reciente else ''}.")
    pt = w.assign(p=6 * (w.rushing_tds.fillna(0) + w.receiving_tds.fillna(0))).groupby(["season", "week", "team"]).p.sum(); y = pd.concat([j.set_index(["season", "week", t + "_team"])[t + "_score"] for t in ("home", "away")]); z = pt.to_frame().join(y.rename("s").rename_axis(["season", "week", "team"])).dropna(); b = int((z.p > z.s).sum())
    c("NFL: touchdowns frente al marcador", "bien" if not b else "error", f"{b} equipos con más puntos en touchdowns que en el marcador, de {len(z)}.")
    # 3 dos fuentes independientes
    R = RAIZ / "datos" / "historial.json"; R = json.loads(R.read_text(encoding="utf-8")) if R.exists() else {}; e = j.dropna(subset=["espn"]).copy(); e["espn"] = e.espn.astype(float).astype(int).astype(str); e = e.set_index("espn"); n = mal = 0
    for i, f_ in R.items():
        if f_.get("liga") == "nfl" and f_["marcador"] and i in e.index: n += 1; mal += [int(e.home_score[i]), int(e.away_score[i])] != f_["marcador"]
    c("ESPN frente a nflverse", "bien" if not mal else "error", f"{n - mal} de {n} marcadores coinciden en las dos fuentes.")
    d = leer("e0_0.csv"); d = d[d.FTHG.notna()].copy(); d["d"] = pd.to_datetime(d.Date, format="mixed", dayfirst=True); fuente("football-data", "Premier: resultados, tiros, córners, tarjetas y cuotas de Bet365", len(d) + 760, d.d.max())
    fpl = json.loads((HIST / "fpl.json").read_text(encoding="utf-8")); fuente("Fantasy Premier League", "Minutos, xG, lesiones y sanciones oficiales", len(fpl["elements"]), fecha)
    try:
        X = [x for x in json.loads(bajar("https://fantasy.premierleague.com/api/fixtures/", 2)) if x["finished"]]; nm = {t["id"]: FPL.get(t["name"], t["name"].replace(" City", "").replace(" Town", "")) for t in fpl["teams"]}; o = {(nm[x["team_h"]], nm[x["team_a"]]): (x["team_h_score"], x["team_a_score"]) for x in X}; k = {(r.HomeTeam, r.AwayTeam): (int(r.FTHG), int(r.FTAG)) for r in d.itertuples()}; co = [z for z in k if z in o]; b = [z for z in co if k[z] != o[z]]; fa = [z for z in o if z not in k]
        c("football-data frente a la Premier oficial", "error" if b else "aviso" if len(fa) > 25 or len(co) < .95 * len(k) else "bien", f"{len(co) - len(b)} de {len(co)} marcadores coinciden. {len(fa)} partidos jugados aún no están en football-data, que se actualiza dos veces por semana.")
    except Exception as x_: c("football-data frente a la Premier oficial", "aviso", f"No se pudo comparar hoy ({type(x_).__name__}).")
    q = (1 / d[["B365H", "B365D", "B365A"]].astype(float)).sum(1); b = int(((q < 1) | (q > 1.12)).sum()); v = int(d[["HS", "AS", "HC", "AC", "HY", "AY"]].isna().any(axis=1).sum()); c("Premier: cuotas y huecos", "bien" if b + v == 0 else "aviso", f"{b} cuotas de Bet365 fuera de lo normal y {v} partidos con datos incompletos, de {len(d)}.")
    # 4 hoy
    D = RAIZ / "datos" / str(fecha); pl = set(leer("players.csv").espn_id.dropna().astype(float).astype(int).astype(str)); n = mal = 0; props = 0
    if (D / "indice.json").exists():
        for i in json.loads((D / "indice.json").read_text()).get("nfl", []):
            P = json.loads((D / f"props_{i}.json").read_text(encoding="utf-8")) if (D / f"props_{i}.json").exists() else []; props += len(P); A = {x["athlete"]["$ref"].split("/")[-1].split("?")[0] for x in P if x.get("athlete")}; n += len(A); mal += len(A - pl)
        c("Jugadores de hoy identificados", "bien" if mal <= .05 * max(n, 1) else "aviso", f"{n - mal} de {n} jugadores de NFL casan por número de identificación, no por nombre." if n else "Hoy no hay jugadores de NFL que identificar."); fuente("ESPN", "Calendario, lesiones, alineaciones, noticias y líneas del día", props, fecha)
    # 5 frente a ayer
    a = {x["n"]: x["filas"] for x in ant.get("fuentes", [])}; b = [x["n"] for x in S if x["n"] in a and x["n"] != "ESPN" and x["filas"] < .98 * a[x["n"]]]; c("Comparación con la revisión anterior", "bien" if not b else "aviso", "Ninguna fuente ha perdido datos." if not b else f"Han perdido filas: {', '.join(b)}.")
    sal = dict(fecha=str(fecha), hora=dt.datetime.now(dt.timezone.utc).isoformat(timespec="minutes"), controles=C, fuentes=S, historia=([dict(f=ant["fecha"], mal=sum(x["e"] != "bien" for x in ant["controles"]), n=len(ant["controles"]))] if ant.get("fecha") not in (None, str(fecha)) else []) + ant.get("historia", [])[:29])
    F.write_text(json.dumps(sal, ensure_ascii=False), encoding="utf-8"); return sal


if __name__ == "__main__":
    r = revisar()
    for x in r["controles"]: print(f"{x['e']:6} {x['n']}: {x['d']}")
    for x in r["fuentes"]: print("   ", x)
