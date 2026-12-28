"""Cazador de ventajas: el metodo de «Identify Edges with AI» (@carsonszeder) aplicado a NFL y Premier.
Busca ideas en el pasado, esconde las dos ultimas temporadas, las empuja, les quita lo mejor y repite todo en 100 historias
inventadas donde no existe ninguna ventaja. Lo que sobrevive solo vale si supera a lo que deja la suerte.
Uso:  python cazador.py nfl | epl      (escribe datos/historico/cazador_<liga>.json)"""
import io, json, sys, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd
from datos import HIST, bajar

MIN_N, MIN_ROI, MIN_N2, FALSAS = 150, .05, 30, 100


def desmargen(C):
    """Probabilidades sin margen, fila a fila (metodo potencia)."""
    q = 1 / C; lo, hi = np.full(len(C), .3), np.full(len(C), 4.)
    for _ in range(45):
        k = (lo + hi) / 2; m = (q ** k[:, None]).sum(1) > 1; lo = np.where(m, k, lo); hi = np.where(m, hi, k)
    p = q ** ((lo + hi) / 2)[:, None]; return p / p.sum(1, keepdims=True)


def am(x):
    x = pd.to_numeric(x, errors="coerce"); return np.where(x > 0, 1 + x / 100, 1 + 100 / x.abs())


def nfl(futuro=False):
    g = pd.read_csv(HIST / "nfl_games.csv", low_memory=False); g = g[(g.season >= 2006) & (g.home_score.notna() | futuro) & g.total_line.notna() & g.spread_line.notna()].copy()
    g["f"] = pd.to_datetime(g.gameday); g = g.sort_values(["f", "game_id"]).reset_index(drop=True)
    L = pd.concat([pd.DataFrame(dict(i=g.index, t=g[a + "_team"], f=g.f, s=g.season, pf=g[a + "_score"], pc=g[b + "_score"], ats=(g.result - g.spread_line) * z, ou=g.total - g.total_line, l=a)) for a, b, z in (("home", "away", 1), ("away", "home", -1))]).sort_values(["f", "i"])
    G = L.groupby(["t", "s"])
    for c in ("pf", "pc", "ats", "ou"): L["m" + c] = G[c].transform(lambda x: x.shift().rolling(4, min_periods=3).mean())
    L["ult"] = G.ats.shift()
    for a in ("home", "away"): g = g.join(L[L.l == a].set_index("i")[["mpf", "mpc", "mats", "mou", "ult"]].add_suffix("_" + a[0]))
    X = pd.DataFrame(dict(handicap=g.spread_line, total=g.total_line, descanso=g.home_rest - g.away_rest, semana=g.week, viento=pd.to_numeric(g.wind, errors="coerce"), frio=pd.to_numeric(g.temp, errors="coerce"),
        ataque=g.mpf_h + g.mpf_a, defensa=g.mpc_h + g.mpc_a, racha_local=g.mats_h, racha_visita=g.mats_a, racha_total=g.mou_h + g.mou_a, ultimo_local=g.ult_h, ultimo_visita=g.ult_a, division=g.div_game, cubierto=g.roof.isin(["dome", "closed"]) * 1., noche=(g.gametime.str[:2].astype(float) >= 19) * 1.))
    C = [("handicap", ">", 7, 1, "local favorito por más de 7"), ("handicap", ">", 3, 1, "local favorito por más de 3"), ("handicap", "<", 0, 1, "visitante favorito"), ("handicap", "<", -3.5, 1, "visitante favorito por más de 3,5"), ("handicap", "<", -7, 1, "visitante favorito por más de 7"),
         ("total", ">", 48, 1, "línea de puntos por encima de 48"), ("total", ">", 45, 1, "línea de puntos por encima de 45"), ("total", "<", 42, 1, "línea de puntos por debajo de 42"), ("total", "<", 39, 1, "línea de puntos por debajo de 39"),
         ("descanso", ">", 2, 1, "local con más descanso"), ("descanso", "<", -2, 1, "visitante con más descanso"), ("semana", "<", 5, 1, "primeras 4 semanas"), ("semana", ">", 13, 1, "semana 14 en adelante"), ("viento", ">", 12, 2, "viento de más de 12 mph"), ("frio", "<", 35, 3, "menos de 35 °F"), ("frio", ">", 75, 3, "más de 75 °F"),
         ("ataque", ">", 50, 2, "ataques en racha"), ("ataque", "<", 40, 2, "ataques fríos"), ("defensa", ">", 50, 2, "defensas que encajan mucho"), ("defensa", "<", 40, 2, "defensas en forma"),
         ("racha_local", ">", 5, 1, "local superando la línea"), ("racha_local", "<", -5, 1, "local por debajo de la línea"), ("racha_visita", ">", 5, 1, "visitante superando la línea"), ("racha_visita", "<", -5, 1, "visitante por debajo de la línea"), ("racha_total", ">", 8, 2, "partidos recientes con más puntos de lo previsto"), ("racha_total", "<", -8, 2, "partidos recientes con menos puntos de lo previsto"),
         ("ultimo_local", "<", -14, 2, "local viene de una paliza"), ("ultimo_visita", "<", -14, 2, "visitante viene de una paliza"), ("ultimo_local", ">", 14, 2, "local viene de arrasar"), ("ultimo_visita", ">", 14, 2, "visitante viene de arrasar"),
         ("division", ">", .5, 0, "duelo de división"), ("cubierto", ">", .5, 0, "estadio cubierto"), ("noche", ">", .5, 0, "partido de noche")]
    if futuro: return X, C, g
    d, t = g.result - g.spread_line, g.total - g.total_line
    M = [(["Local con hándicap", "Visitante con hándicap"], np.c_[am(g.home_spread_odds), am(g.away_spread_odds)], np.c_[np.sign(d), -np.sign(d)]), (["Más puntos", "Menos puntos"], np.c_[am(g.over_odds), am(g.under_odds)], np.c_[np.sign(t), -np.sign(t)]),
         (["Gana el local", "Gana el visitante"], np.c_[am(g.home_moneyline), am(g.away_moneyline)], np.c_[np.sign(g.result), -np.sign(g.result)])]
    return X, C, M, g.season.values, g.home_team.values, g.away_team.values, g.f.dt.strftime("%Y%U").values


def epl():
    A = range(2012, 2027); url = lambda y: f"https://www.football-data.co.uk/mmz4281/{y % 100:02d}{(y + 1) % 100:02d}/E0.csv"
    def uno(y):
        f = HIST / f"caza_E0_{y}.csv"
        if not f.exists() or y >= 2026: f.write_bytes(bajar(url(y)))
        d = pd.read_csv(f, encoding="utf-8-sig", encoding_errors="replace", on_bad_lines="skip"); d["season"] = y; return d.rename(columns={"BbAv>2.5": "Avg>2.5", "BbAv<2.5": "Avg<2.5"})
    with ThreadPoolExecutor(5) as ex: d = pd.concat(ex.map(uno, A), ignore_index=True)
    d = d[d.FTHG.notna() & d.B365H.notna()].copy(); d["f"] = pd.to_datetime(d.Date, format="mixed", dayfirst=True); d = d.sort_values("f").reset_index(drop=True)
    d["mas"] = d["B365>2.5"].fillna(d["Avg>2.5"]); d["menos"] = d["B365<2.5"].fillna(d["Avg<2.5"])      # antes de 2019 no hay Bet365 en goles: media del mercado
    pt = np.sign(d.FTHG - d.FTAG)
    L = pd.concat([pd.DataFrame(dict(i=d.index, t=d[a], s=d.season, f=d.f, gf=d[p], gc=d[q], tp=d[u], tc=d[v], pt=np.select([pt * z > 0, pt == 0], [3, 1], 0), l=a[0])) for a, p, q, u, v, z in (("HomeTeam", "FTHG", "FTAG", "HST", "AST", 1), ("AwayTeam", "FTAG", "FTHG", "AST", "HST", -1))]).sort_values(["f", "i"])
    G = L.groupby(["t", "s"])
    for c in ("gf", "gc", "tp", "tc", "pt"): L["m" + c] = G[c].transform(lambda x: x.shift().rolling(5, min_periods=4).mean())
    L["dias"] = L.groupby("t").f.diff().dt.days.clip(upper=15); L["n"] = G.cumcount()
    for a in ("H", "A"): d = d.join(L[L.l == a].set_index("i")[["mgf", "mgc", "mtp", "mtc", "mpt", "dias", "n"]].add_suffix("_" + a))
    X = pd.DataFrame(dict(cl=d.B365H, cv=d.B365A, cm=d.mas, forma=d.mpt_H - d.mpt_A, goles=d.mgf_H + d.mgf_A + d.mgc_H + d.mgc_A, tiros_l=d.mtp_H - d.mtc_H, tiros_v=d.mtp_A - d.mtc_A, suerte_l=(d.mgf_H - d.mgc_H) - .3 * (d.mtp_H - d.mtc_H), suerte_v=(d.mgf_A - d.mgc_A) - .3 * (d.mtp_A - d.mtc_A), descanso=d.dias_H - d.dias_A, jornada=d.n_H))
    C = [("cl", "<", 1.5, .07, "local muy favorito"), ("cl", "<", 2, .1, "local favorito"), ("cl", ">", 3.5, .2, "local no favorito"), ("cv", "<", 2, .1, "visitante favorito"), ("cv", ">", 5, .4, "visitante con cuota de más de 5"), ("cm", "<", 1.7, .05, "se esperan muchos goles"), ("cm", ">", 2.05, .05, "se esperan pocos goles"),
         ("forma", ">", .8, .1, "local en mejor racha"), ("forma", "<", -.8, .1, "visitante en mejor racha"), ("goles", ">", 6.4, .3, "partidos recientes con muchos goles"), ("goles", "<", 4.8, .3, "partidos recientes con pocos goles"), ("tiros_l", ">", 1.5, .3, "local domina en tiros"), ("tiros_l", "<", -1.5, .3, "local sufre en tiros"), ("tiros_v", ">", 1.5, .3, "visitante domina en tiros"), ("tiros_v", "<", -1.5, .3, "visitante sufre en tiros"),
         ("suerte_l", ">", .5, .1, "local con más goles de los que merece"), ("suerte_l", "<", -.5, .1, "local con menos goles de los que merece"), ("suerte_v", ">", .5, .1, "visitante con más goles de los que merece"), ("suerte_v", "<", -.5, .1, "visitante con menos goles de los que merece"), ("descanso", ">", 1.5, .5, "local más descansado"), ("descanso", "<", -1.5, .5, "visitante más descansado"), ("jornada", "<", 9, 1, "primeras jornadas"), ("jornada", ">", 28, 1, "final de temporada")]
    t = d.FTHG + d.FTAG; M = [(["Gana el local", "Empate", "Gana el visitante"], d[["B365H", "B365D", "B365A"]].values.astype(float), np.c_[np.where(pt > 0, 1, -1), np.where(pt == 0, 1, -1), np.where(pt < 0, 1, -1)]), (["Más de 2,5 goles", "Menos de 2,5 goles"], d[["mas", "menos"]].values.astype(float), np.c_[np.where(t > 2.5, 1, -1), np.where(t < 2.5, 1, -1)])]
    return X, C, M, d.season.values, d.HomeTeam.values, d.AwayTeam.values, d.f.dt.strftime("%Y%U").values


def cazar(liga):
    t0 = time.time(); X, C, M, S, loc, vis, sem = dict(nfl=nfl, epl=epl)[liga](); ult = sorted(set(S))[-2:]; nuevo = np.isin(S, ult); viejo = ~nuevo
    def mas(j): c, op, u, e, _ = C[j]; x = X[c].values; h = lambda v: np.nan_to_num(x > v if op == ">" else x < v).astype(bool); return h(u), h(u - e), h(u + e)
    B = [mas(j) for j in range(len(C))]; I = [(j,) for j in range(len(C))] + [(a, b) for a in range(len(C)) for b in range(a + 1, len(C)) if C[a][0] != C[b][0]]
    base = np.array([np.logical_and.reduce([B[j][0] for j in i]) for i in I]).astype(np.float32)
    emp = [np.array([np.logical_and.reduce([B[j][v if n == q else 0] for n, j in enumerate(i)]) for i in I]).astype(np.float32) for q in (0, 1) for v in (1, 2)]
    nom, cu, re, pr = [], [], [], []; cor = []
    for n, c, r in M:
        ok = np.isfinite(c).all(1) & (c > 1).all(1); c = np.where(ok[:, None], c, 2.); p = desmargen(c); p[~ok] = np.nan; cor.append((len(nom), len(n), ok, c)); nom += n; cu.append(c); re.append(np.where(ok[:, None], r, 0)); pr.append(p)
    cu, re, pr = np.hstack(cu), np.hstack(re), np.hstack(pr); hay = np.isfinite(pr); gan = lambda r: np.where(r > 0, cu - 1, np.where(r < 0, -1., 0.)).astype(np.float32)
    grupos = lambda v: [np.where(v == x)[0] for x in np.unique(v)]
    eq = [np.where((loc == t) | (vis == t))[0] for t in np.unique(loc)]; ns = grupos(sem)
    H = hay.astype(np.float32); V, W = viejo[:, None], nuevo[:, None]
    n1, n2 = base @ (H * V), base @ (H * W); ne = [(m @ (H * V), m @ (H * W)) for m in emp]
    def pasa(r):
        P = gan(r) * H; g1, g2 = base @ (P * V), base @ (P * W); r1, r2 = g1 / np.maximum(n1, 1), g2 / np.maximum(n2, 1)
        a = (n1 >= MIN_N) & (r1 >= MIN_ROI); b = a & (n2 >= MIN_N2) & (r2 > 0); c = b.copy()
        if b.any():
            for m, (k1, k2) in zip(emp, ne): c &= ((m @ (P * V)) / np.maximum(k1, 1) > 0) & ((m @ (P * W)) / np.maximum(k2, 1) > 0)
        d = c.copy()
        for i, k in zip(*np.where(c)):
            q = base[i] * P[:, k]; tot = q.sum(); d[i, k] = tot - max(q[x].sum() for x in eq) > 0 and tot - max(q[x].sum() for x in ns) > 0
        return a, b, c, d, r1, r2
    R = pasa(re); real = [int(x.sum()) for x in R[:4]]
    rng = np.random.default_rng(7); F = []      # historias inventadas: cada precio es justo (salvo el margen), asi que no hay nada que encontrar
    for _ in range(FALSAS):
        f = np.zeros_like(re)
        for o, k, ok, c in cor:
            u = rng.random(len(re)); ac = np.cumsum(np.nan_to_num(pr[:, o:o + k], nan=1 / k), 1); g = np.minimum((u[:, None] > ac).sum(1), k - 1); f[:, o:o + k] = -1; f[np.arange(len(f)), o + g] = 1
            nula = (re[:, o:o + k] == 0).all(1); f[nula, o:o + k] = 0
        F.append([int(x.sum()) for x in pasa(f)[:4]])
    F = np.array(F); sup = [dict(apuesta=nom[k], cuando=" y ".join(C[j][4] for j in I[i]), conds=[[C[j][0], C[j][1], C[j][2]] for j in I[i]], roi=round(float(R[4][i, k]), 4), n=int(n1[i, k]), roi2=round(float(R[5][i, k]), 4), n2=int(n2[i, k])) for i, k in zip(*np.where(R[3]))]
    lado = [dict(apuesta=n, roi=round(float((gan(re)[:, k] * H[:, k]).sum() / H[:, k].sum()), 4), n=int(H[:, k].sum())) for k, n in enumerate(nom)]
    mar = [dict(mercado=" / ".join(n), margen=round(float(((1 / c[ok]).sum(1) - 1).mean()), 4)) for (o, k, ok, c), (n, _, _) in zip(cor, M)]
    sal = dict(liga=liga, partidos=len(S), desde=int(min(S)), ocultas=[int(x) for x in ult], ideas=int(base.shape[0] * len(nom)), real=real, suerte=[round(float(x), 1) for x in F.mean(0)], p=round(float((F[:, 3] >= real[3]).mean()), 3), supervivientes=sorted(sup, key=lambda x: -x["roi2"])[:12], lados=lado, margenes=mar, seg=round(time.time() - t0))
    sal["veredicto"] = "real" if sal["p"] <= .05 and real[3] else "suerte"
    (HIST / f"cazador_{liga}.json").write_text(json.dumps(sal, ensure_ascii=False), encoding="utf-8"); return sal


def pistas(ids):
    """Ideas supervivientes que se cumplen hoy. {id de ESPN: [pista]}. Si la caceria no supera a la suerte, ninguna."""
    f = HIST / "cazador_nfl.json"
    if not f.exists() or not ids: return {}
    z = json.loads(f.read_text(encoding="utf-8"))
    if z["veredicto"] != "real": return {}
    X, _, g = nfl(True); out = {}
    for i, r in enumerate(g.espn):
        k = str(int(float(r))) if r == r else ""
        if k not in ids or g.home_score.notna()[i]: continue
        for s in z["supervivientes"]:
            if all((X[c][i] > v) if op == ">" else (X[c][i] < v) for c, op, v in s["conds"]): out.setdefault(k, []).append({q: s[q] for q in ("apuesta", "cuando", "roi", "n", "roi2", "n2")})
    return out


if __name__ == "__main__":
    r = cazar(sys.argv[1]); print(json.dumps({k: v for k, v in r.items()}, ensure_ascii=False, indent=1))
