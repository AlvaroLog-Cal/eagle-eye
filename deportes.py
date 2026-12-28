"""Otros deportes: mide en cual se acierta mas y saca candidatos para la apuesta del dia.
Uso:  python deportes.py estudio     (partidos pasados con su cuota real; se guarda y solo pide lo que falte)"""
import datetime as dt, json, re, sys
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd
from datos import HIST, SITE, bajar

DEP = {"NBA": "basketball/nba", "NHL": "hockey/nhl", "NCAA baloncesto": "basketball/mens-college-basketball", "NCAA fútbol": "football/college-football", "NFL": "football/nfl"}
FUT = {"E0": "Premier League", "SP1": "LaLiga", "I1": "Serie A", "D1": "Bundesliga", "F1": "Ligue 1", "N1": "Eredivisie", "P1": "Liga Portugal", "E1": "Championship", "SC0": "Premiership escocesa", "B1": "Liga belga", "T1": "Superliga turca", "G1": "Superliga griega", "E2": "League One", "E3": "League Two", "EC": "National League", "D2": "2. Bundesliga", "I2": "Serie B", "SP2": "LaLiga 2", "F2": "Ligue 2", "SC1": "Championship escocés", "SC2": "League One escocesa", "SC3": "League Two escocesa"}
CACHE = HIST / "deportes.json"
dec = lambda a: None if a in (None, 0, "") else round(1 + (a / 100 if a > 0 else 100 / -a), 3)


def marcador(ruta, f):
    x = "&groups=50&limit=400" if "college-b" in ruta else "&groups=80&limit=200" if "college-f" in ruta else ""
    return json.loads(bajar(f"{SITE}{ruta}/scoreboard?dates={f:%Y%m%d}{x}", 3))["events"]


def _am(x):
    if x is None: return None
    m = re.match(r"[+-]?\d+", str(x).replace("EVEN", "+100")); return int(m.group()) if m else None


def cuotas(q):
    """(cuota local, cuota visita, handicap, total) en cualquiera de los dos formatos que publica ESPN."""
    h, a = q.get("homeTeamOdds") or {}, q.get("awayTeamOdds") or {}; h, a = h.get("moneyLine"), a.get("moneyLine"); m = q.get("moneyline") or {}
    if h is None: h, a = (_am(((m.get(k) or {}).get("close") or {}).get("odds")) for k in ("home", "away"))
    return dec(h), dec(a), q.get("spread"), q.get("overUnder")


def estudio(dias=45, tope=260):
    """Aciertos del favorito y resultado de apostarle siempre, por deporte, con el precio de cierre real."""
    C = json.loads(CACHE.read_text(encoding="utf-8")) if CACHE.exists() else {}; hoy = dt.date.today()
    for n, ruta in DEP.items():
        if n == "NFL": continue
        G = C.setdefault(n, {}); F = [hoy - dt.timedelta(days=k) for k in range(1, dias + 1)]
        with ThreadPoolExecutor(8) as ex: E = [e for L in ex.map(lambda f: marcador(ruta, f), F) for e in L if e["status"]["type"]["completed"]]
        falta = [e for e in E if e["id"] not in G]
        if len(falta) > tope: falta = [falta[i] for i in np.linspace(0, len(falta) - 1, tope).astype(int)]
        def uno(e):
            try: P = json.loads(bajar(f"{SITE}{ruta}/summary?event={e['id']}", 2)).get("pickcenter") or []
            except Exception: return None
            c = {t["homeAway"]: t for t in e["competitions"][0]["competitors"]}; h, a, s, t = cuotas(P[0]) if P else (None,) * 4
            return e["id"], dict(f=e["date"][:10], h=c["home"]["team"]["id"], a=c["away"]["team"]["id"], ph=int(c["home"]["score"]), pa=int(c["away"]["score"]), ch=h, ca=a, s=s, t=t)
        with ThreadPoolExecutor(8) as ex: G.update(dict(x for x in ex.map(uno, falta) if x))
    CACHE.write_text(json.dumps(C), encoding="utf-8"); return tabla(C)


def tabla(C):
    F = []
    def fila(n, p, ok, cu):
        p, ok, cu = map(np.asarray, (p, ok, cu)); F.append(dict(deporte=n, n=len(p), favorito=round(float(ok.mean()), 4), previsto=round(float(p.mean()), 4), roi=round(float((ok * cu - 1).mean()), 4), cuota=round(float(cu.mean()), 2), error=round(float(1.96 * (ok * cu).std() / len(p) ** .5), 4)))
    for n, G in C.items():
        x = pd.DataFrame([g for g in G.values() if g["ch"] and g["ca"] and g["ph"] != g["pa"]])
        if len(x) < 40: continue
        fh = x.ch <= x.ca; cu = np.minimum(x.ch, x.ca); q = 1 / x.ch + 1 / x.ca; fila(n, 1 / cu / q, np.where(fh, x.ph > x.pa, x.pa > x.ph).astype(float), cu)
    g = pd.read_csv(HIST / "nfl_games.csv", low_memory=False); g = g[(g.season >= 2021) & g.home_moneyline.notna() & g.home_score.notna() & (g.result != 0)]; h, a = (g[c].map(dec) for c in ("home_moneyline", "away_moneyline")); cu = np.minimum(h, a); fila("NFL", 1 / cu / (1 / h + 1 / a), np.where(h <= a, g.result > 0, g.result < 0).astype(float), cu)
    e = pd.concat([pd.read_csv(f, encoding="utf-8-sig", encoding_errors="replace", on_bad_lines="skip") for f in sorted(HIST.glob("caza_E0_*.csv"))[-6:]]); e = e[e.B365H.notna() & e.FTR.notna()]; c = e[["B365H", "B365D", "B365A"]].values.astype(float); k = c.argmin(1); i = np.arange(len(c))
    fila("Premier League", 1 / c[i, k] / (1 / c).sum(1), (e.FTR.map("HDA".index).values == k).astype(float), c[i, k]); return sorted(F, key=lambda x: -x["favorito"])


def candidatos(fecha):
    """Partidos del dia en todos los deportes con cuota: probabilidad del mercado sin margen, contrastada entre casas cuando las hay."""
    from premier import desmargen; out = []; ahora = dt.datetime.now(dt.timezone.utc)
    for n, ruta in DEP.items():
        if n == "NFL": continue
        try: E = marcador(ruta, fecha)
        except Exception: continue
        for e in E:
            c = e["competitions"][0]; O = c.get("odds") or []
            if e["status"]["type"]["state"] != "pre" or not O or not O[0] or dt.datetime.fromisoformat(e["date"].replace("Z", "+00:00")) < ahora: continue
            h, a, s, t = cuotas(O[0])
            if not h or not a: continue
            T = {x["homeAway"]: x["team"] for x in c["competitors"]}; p = desmargen([h, a]); rec = {x["homeAway"]: next((r["summary"] for r in x.get("records", []) if r.get("name") in ("overall", "YTD") or r.get("type") == "total"), None) for x in c["competitors"]}
            for k, q, cu, riv in (("home", p[0], h, "away"), ("away", p[1], a, "home")):
                out.append(dict(id=e["id"], ruta=ruta, deporte=n, hora=e["date"], partido=f"{T['away']['displayName']} en {T['home']['displayName']}", texto=f"Gana {T[k]['displayName']}", lado=k, p=round(float(q), 4), cuota=cu, casa=O[0]["provider"]["name"], margen=round(1 / h + 1 / a - 1, 4), casas=1, handicap=s, total=t, balance=rec.get(k), balance_rival=rec.get(riv), rival=T[riv]["displayName"]))
    try:      # futbol europeo: Bet365 frente a la media del mercado y a la bolsa Betfair
        import io; d = pd.read_csv(io.BytesIO(bajar("https://www.football-data.co.uk/fixtures.csv", 2)), encoding="utf-8-sig"); d["d"] = pd.to_datetime(d.Date, format="mixed", dayfirst=True).dt.date
        for r in d[(d.d == fecha) & d.B365H.notna()].to_dict("records"):
            ho = pd.Timestamp(f"{r['d']} {r['Time']}", tz="Europe/London")
            if ho < pd.Timestamp(ahora) or r["Div"] == "E0": continue
            ref = [r[k] for k in ("BFEH", "BFED", "BFEA")]; ref = ref if all(x == x and x > 1 for x in ref) else [r[k] for k in ("AvgH", "AvgD", "AvgA")]
            if not all(x == x and x > 1 for x in ref): continue
            p = desmargen(ref); b = [r["B365H"], r["B365D"], r["B365A"]]
            for k, q, cu, tx in (("home", p[0], b[0], f"Gana {r['HomeTeam']}"), ("away", p[2], b[2], f"Gana {r['AwayTeam']}"), ("1X", p[0] + p[1], None, f"{r['HomeTeam']} o empate"), ("X2", p[1] + p[2], None, f"{r['AwayTeam']} o empate")):
                if cu: out.append(dict(id=f"fd-{r['Div']}-{r['HomeTeam']}-{r['d']}", ruta="fd", deporte="Fútbol", liga=FUT.get(r["Div"], r["Div"]), hora=ho.tz_convert("UTC").isoformat(), partido=f"{r['HomeTeam']} – {r['AwayTeam']}", texto=tx, lado=k, p=round(float(q), 4), cuota=cu, casa="Bet365", margen=round(sum(1 / x for x in b) - 1, 4), casas=6, media=r["Avg" + ("H" if k == "home" else "A")]))
    except Exception as x: print("   futbol europeo sin datos:", x)
    return out


if __name__ == "__main__":
    if sys.argv[1:] == ["estudio"]: T = estudio(); (HIST / "deportes_tabla.json").write_text(json.dumps(T, ensure_ascii=False), encoding="utf-8"); print(pd.DataFrame(T).to_string())
    else: L = candidatos(dt.date.today()); print(len(L)); print(pd.DataFrame(L).sort_values("p").tail(25)[["deporte", "partido", "texto", "p", "cuota", "margen", "casa"]].to_string())
