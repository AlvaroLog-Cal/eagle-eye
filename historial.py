"""Historial: guarda cada pronostico ANTES del partido, lo congela al empezar y lo compara con el resultado real.
Uso:  python historial.py   (busca resultados pendientes y rehace la web)"""
import datetime as dt, json, re
from concurrent.futures import ThreadPoolExecutor
import datos
from datos import RAIZ, SITE, LIGAS, bajar
from premier import norm

F = RAIZ / "datos" / "historial.json"
ts = lambda s: dt.datetime.fromisoformat(s.replace("Z", "+00:00"))
clave = lambda s: re.sub(r"\s+(jr|sr|ii|iii|iv|v)$", "", norm(s).replace(".", ""))   # ESPN y nflverse difieren en Jr./Sr.
num = lambda s: float(s.replace(",", "."))


def cargar(): return json.loads(F.read_text(encoding="utf-8")) if F.exists() else {}


def guardar(R):
    t = F.with_suffix(".tmp"); t.write_text(json.dumps(R, ensure_ascii=False), encoding="utf-8"); t.replace(F)


def sola(a):
    """Apuestas que no tienen lado contrario en la lista: cuentan aunque su probabilidad sea menor del 50 %."""
    return bool(a.get("k")) and ((a["k"][0] in ("td", "asi", "tar") or str(a["k"][3])[:1] == "f") or a["k"][1] == "=" and a["k"][0] == "dif")


def ficha(m, liga, fecha, hecho, vale=True):
    P = m["principal"]["texto"]; K = set(m["picks"])
    ap = [dict(tipo=a["tipo"], texto=a["texto"], p=a["p"], pa=a["pa"], pm=a["pm"], cuota=a["cuota"], casa=a["casa"], jugador=a["jugador"], jid=a["k"][3] if a["jugador"] else None, k=a["k"], principal=a["texto"] == P, pick=a["texto"] in K, r=None, **({"solo": 1} if a.get("solo") else {}), **({"uso": a["uso"]} if a.get("uso") else {}), **({"at": a["at"]} if a.get("at") else {})) for a in m["apuestas"] if a["texto"] in K or not a.get("solo") and (a["p"] >= .5 or sola(a))]
    return dict(mod=2, res=[m["prob"], m.get("mercado")], pre=m["esperado"], fecha=fecha, liga=liga, hora=m["hora"], hecho=hecho, vale=vale, local=m["local"]["corto"], visita=m["visita"]["corto"], marcador=None, apuestas=ap)


def registrar(out):
    """Guarda o actualiza los partidos que aun no han empezado; los empezados ya no se tocan."""
    R = cargar(); ahora = dt.datetime.now(dt.timezone.utc)
    for l in ("nfl", "epl"):
        for m in out[l]:
            if m["estado"] == "pre" and max(ahora, ts(out["generado"])) < ts(m["hora"]): 
                vis = {a["texto"]: a["vista"] for a in R.get(m["id"], {}).get("apuestas", []) if a.get("vista")}; R[m["id"]] = n = ficha(m, l, out["fecha"], out["generado"])
                for a in n["apuestas"]:
                    if a["texto"] in vis: a["vista"] = vis[a["texto"]]
    D = [d for d in (out.get("dia") or [])[:1] if d["compensa"]]; k0 = "dia-" + out["fecha"]
    if not D and k0 in R and ts(R[k0]["hora"]) > ahora: del R[k0]        # aun no ha empezado y ya no compensa: deja de ser la apuesta del dia
    for n, d in [(0, d) for d in D] + [(1, d) for d in out.get("otros") or []]:
        k = k0 if n == 0 else "otro-" + str(d["id"])
        if ahora >= ts(d["hora"]) or (k in R and ts(R[k]["hora"]) <= ahora): continue
        R[k] = dict(mod=2, liga="otro", fecha=out["fecha"], hora=d["hora"], hecho=out["generado"], vale=True, partido=d["partido"], deporte=d["deporte"], ref=d["id"], ruta=d.get("ruta"), local=d["partido"], visita="", marcador=None, apuestas=[dict(tipo="Apuesta del día", texto=d["texto"], p=d["pa"], pa=d["pa"], pm=d["pm"], cuota=d["cuota"], casa=d["casa"], jugador=d["jugador"], jid=None, k=d["k"], principal=n == 0, pick=n == 0, r=None)])
    guardar(R)


def nfl_stats(j):
    J = {}
    for t in j["boxscore"].get("players", []):
        for s in t["statistics"]:
            for a in s["athletes"]:
                x = J.setdefault(clave(a["athlete"]["displayName"]), dict(td=0, tp=0)); v = dict(zip(s["labels"], a["stats"])); x["id"] = str(a["athlete"]["id"]); g = lambda k: int(re.match(r"-?\d+", v.get(k, "0")).group()) if re.match(r"-?\d+", v.get(k, "0")) else 0
                if s["name"] == "passing": x["tp"] = g("TD"); x["pase"] = x["yp"] = g("YDS"); x["it"] = g("INT"); q = v.get("C/ATT", "0/0").split("/"); x["cp"], x["at"] = int(q[0]), int(q[-1])
                elif s["name"] in ("rushing", "receiving"): x["td"] += g("TD"); x["carrera" if s["name"] == "rushing" else "recepción"] = g("YDS"); x.update(dict(yc=g("YDS"), ca=g("CAR"), lc=g("LONG")) if s["name"] == "rushing" else dict(yr=g("YDS"), re=g("REC"), tg=g("TGTS"), lr=g("LONG")))
                elif s["name"] in ("kickReturns", "puntReturns", "defensive"):
                    x["td"] += g("TD")
                    if s["name"] == "defensive": x["ta"], x["tk"] = g("TOT"), g("SOLO"); x["as"] = x["ta"] - x["tk"]; x["sk"] = float(v.get("SACKS") or 0)
                elif s["name"] == "kicking": q = lambda k: int(v.get(k, "0/0").split("/")[0]); x["fg"], x["xp"] = q("FG"), q("XP"); x["pk"] = 3 * x["fg"] + x["xp"]
    return J


def por_clave(a, f, h, v, J, E):
    """Comprueba una apuesta con su clave k. None: nula, sin datos o el jugador no participo."""
    c, o, L, q = a["k"]; b, _, s = c.partition("_"); par = E.get("partes")
    if c.startswith("td_"): x = E.get(c)
    elif b in ("dif", "tot", "gl", "gv"):
        if s:
            if not par: return None
            i = {"1": [0] if f["liga"] == "epl" else [0, 1], "2": [1] if f["liga"] == "epl" else [2, 3], "q1": [0], "q2": [1], "q3": [2], "q4": [3]}[s]; h, v = sum(par[0][j] for j in i), sum(par[1][j] for j in i)
        x = {"dif": h - v, "tot": h + v, "gl": h, "gv": v}[b]
    elif c == "marcador": return int(f"{h}-{v}" == L)
    elif c == "ambos": x = int(h > 0 and v > 0)
    elif c == "par": x = int((h + v) % 2 == 0)
    elif c == "pro": x = int(len((par or [[]])[0]) > 4) if par else None
    elif c in ("corners", "tarjetas"): x = E.get("Córners" if c == "corners" else "Tarjetas")
    else:
        if s: return None
        j = J.get(q) or J.get(clave(a["jugador"] or ""))
        if j is None: return None
        x = j.get("yc", 0) + j.get("yr", 0) if c == "yrc" else j.get("yp", 0) + j.get("yc", 0) if c == "ypc" else j.get(c, 0) if c in ("td", "yp", "yc", "yr", "re", "ca", "tp", "it", "at", "cp", "asi", "tar", "lr", "lc", "ta", "tk", "as", "sk", "fg", "xp", "pk", "en", "pa", "ti", "fc", "fr", "fj") else None
    if c in ("ti", "tp", "fc", "fr", "fj") and str(q)[:1] == "f" and c not in j: return None
    if x is None: return None
    if o == "=": return int(x == L)
    if x == L: return 0 if q == "3" else None
    return int((x > L) == (o == ">"))


def comprobar(a, f, h, v, J, E):
    """1 acierto, 0 fallo, None nula (empate con la linea o jugador que no participo)."""
    if a.get("solo"): return None
    if a.get("k"): return por_clave(a, f, h, v, J, E)
    t, x = a["tipo"], a["texto"]; L, V = f["local"], f["visita"]; s = h + v; b = lambda c: int(bool(c)); q = J.get(a["jid"]) or J.get(clave(a["jugador"] or "")); mas = "ás de" in x
    if t in ("Total", "Goles", "Córners", "Tarjetas"):
        k = num(re.search(r"de ([\d,]+)", x).group(1)); s = s if t in ("Total", "Goles") else E.get(t); return None if s is None or s == k else b((s > k) == x.startswith("Más"))
    if t == "Ganador": return None if h == v and f["liga"] == "nfl" else b(h > v if x.endswith(" " + L) else v > h)
    if t == "Hándicap":
        n, k = x.rsplit(" ", 1); d = (h - v if n == L else v - h) + num(k); return None if d == 0 else b(d > 0)
    if t == "Empate": return b(h == v)
    if t == "Doble oportunidad": return b(h >= v if x.startswith(L + " o") else v >= h)
    if t == "Ambos marcan": return b((h > 0 and v > 0) == x.startswith("Marcan"))
    if q is None: return None
    if t in ("Touchdown", "Goleador"): return b(q["td"] > 0)
    if t == "Pases de TD": return b(q["tp"] >= 2)
    if t == "Yardas":
        n, k = re.search(r"(más|menos) de ([\d,]+)", x).groups(); y = q.get(x.rsplit(" ", 1)[1], 0); return None if y == num(k) else b((y > num(k)) == (n == "más"))
    raise ValueError(t)


def otro(f):
    """Resultado de la apuesta del dia cuando es de otro deporte."""
    if f["ruta"] in ("fd", None):
        if not f["ref"].startswith("fd-"): return f"{f['partido']}: se comprueba con su liga"
        import io, pandas as pd; _, d, eq = f["ref"].split("-", 2); eq, y, m, z = eq.rsplit("-", 3); a = int(y) - (int(m) < 8); X = pd.read_csv(io.BytesIO(bajar(f"https://www.football-data.co.uk/mmz4281/{a % 100:02d}{(a + 1) % 100:02d}/{d}.csv")), encoding="utf-8-sig", encoding_errors="replace"); X = X[(X.HomeTeam == eq) & (pd.to_datetime(X.Date, format="mixed", dayfirst=True) == pd.Timestamp(f"{y}-{m}-{z}")) & X.FTHG.notna()]
        if X.empty: return f"{f['partido']}: sin resultado todavía"
        h, v = int(X.FTHG.iloc[0]), int(X.FTAG.iloc[0]); nula = 0
    else:
        c = json.loads(bajar(f"{SITE}{f['ruta']}/summary?event={f['ref']}"))["header"]["competitions"][0]
        if not c["status"]["type"]["completed"]: return f"{f['partido']}: {c['status']['type']['description']}"
        g = {t["homeAway"]: int(t["score"]) for t in c["competitors"]}; h, v = g["home"], g["away"]; nula = None
    for a in f["apuestas"]: a["r"] = nula if h == v else int((h > v) == (a["k"][1] == ">"))
    f["marcador"] = [h, v]; return f"{f['partido']}: comprobado {h}-{v}"


def resolver():
    R = cargar(); ahora = dt.datetime.now(dt.timezone.utc); pend = [i for i, f in R.items() if f["marcador"] is None and ts(f["hora"]) < ahora]
    def uno(i):
        f = R[i]
        if f["liga"] == "otro": return otro(f)
        j = json.loads(bajar(f"{SITE}{LIGAS[f['liga']][0]}/summary?event={i}")); c = j["header"]["competitions"][0]; st = c["status"]["type"]
        if not st["completed"] or st["name"] in ("STATUS_POSTPONED", "STATUS_CANCELED"): return f"{f['visita']} - {f['local']}: {st['description']}"
        g = {t["homeAway"]: int(t["score"]) for t in c["competitors"]}; E = {}
        ls = {t["homeAway"]: [int(float(x.get("displayValue") or x.get("value") or 0)) for x in t.get("linescores", [])] for t in c["competitors"]}
        if all(len(x) >= 2 for x in ls.values()): E["partes"] = [ls["home"], ls["away"]]
        if f["liga"] == "nfl":
            J = nfl_stats(j)
            for z in j.get("scoringPlays", []):
                if "ouchdown" in z["type"]["text"] or z.get("scoringType", {}).get("name") == "touchdown": q = "td_l" if str(z["team"]["id"]) == str(next(t["team"]["id"] for t in c["competitors"] if t["homeAway"] == "home")) else "td_v"; E[q] = E.get(q, 0) + 1
            if j.get("scoringPlays"): E.setdefault("td_l", 0); E.setdefault("td_v", 0)
            if not J: return f"{f['visita']} - {f['local']}: sin estadísticas todavía"
        else:
            T = [{s["name"]: s["displayValue"] for s in t["statistics"]} for t in j["boxscore"]["teams"]]
            if len(T) == 2 and all("wonCorners" in t and "yellowCards" in t for t in T): E = {"Córners": sum(int(t["wonCorners"]) for t in T), "Tarjetas": sum(int(t["yellowCards"]) for t in T), **({"partes": E["partes"]} if "partes" in E else {})}
            J = {}
            for k in {a["jid"] for a in f["apuestas"] if a["jid"] and str(a["jid"])[0] == "f"}:
                y = [z for z in json.loads(bajar(f"https://fantasy.premierleague.com/api/element-summary/{k[1:]}/"))["history"] if z["kickoff_time"][:10] == f["hora"][:10]]
                if not y: return f"{f['visita']} - {f['local']}: goleadores sin publicar"
                if y[0]["minutes"]: J[k] = dict(td=y[0]["goals_scored"], asi=y[0]["assists"], tar=int(y[0]["yellow_cards"] + y[0]["red_cards"] > 0), en=y[0]["tackles"], pa=y[0]["saves"])
            S = {str(p["athlete"]["id"]): {s["name"]: s.get("value") or 0 for s in p.get("stats", [])} for t in j.get("rosters", []) for p in t.get("roster", [])}
            for a in f["apuestas"]:
                if a.get("at") in S and a["jid"] in J: J[a["jid"]] |= {c: int(S[a["at"]].get(n, 0)) for c, n in dict(ti="totalShots", tp="shotsOnTarget", fc="foulsCommitted", fr="foulsSuffered", fj="offsides").items()}
        for a in f["apuestas"]: a["r"] = comprobar(a, f, g["home"], g["away"], J, E)
        f["marcador"] = [g["home"], g["away"]]; f["extra"] = E; N = {a["jid"]: J.get(a["jid"]) or J.get(clave(a["jugador"] or "")) for a in f["apuestas"] if a["jid"]}; f["est"] = {k: {c: y for c, y in x.items() if c not in ("id", "pase", "carrera", "recepción")} for k, x in N.items() if x}
        import cerebro
        for a in f["apuestas"]:
            if a["r"] == 0 and (a.get("pick") or a["principal"]): a["lec"] = list(cerebro.leccion(a, f))
        if any(a.get("k") for a in f["apuestas"]):      # solo se guardan enteras las recomendadas; del resto, lo justo para aprender
            f["filas"] = [[a["tipo"], a["pa"] if f.get("mod") else a["p"], a["pm"], a["r"]] for a in f["apuestas"] if a["r"] is not None]; f["apuestas"] = [a for a in f["apuestas"] if a["pick"] or a["principal"]]
        return f"{f['visita']} - {f['local']}: comprobado {g['away']}-{g['home']}"
    with ThreadPoolExecutor(4) as ex:
        for x in ex.map(uno, pend): print("  ", x)
    for i in pend:          # la apuesta del dia puede ser de un partido de NFL o Premier: se comprueba con el
        f = R[i]; b = R.get(f.get("ref"))
        if f["liga"] == "otro" and b and b["marcador"]:
            f["marcador"] = b["marcador"]
            for a in f["apuestas"]:
                a["r"] = por_clave({**a, "k": a["k"]}, b, *b["marcador"], b.get("est", {}), b.get("extra", {}))
                if a["r"] == 0: import cerebro; a["lec"] = list(cerebro.leccion({**a, "jid": a["k"][3], "pick": 1}, b))
    guardar(R)


def resumen():
    """Lo que ve la web: principales, y aciertos frente a lo previsto por tipo de apuesta."""
    R = cargar(); L = sorted(R.items(), key=lambda x: (x[1]["hora"], x[0])); P = []; T = {}; Q = {}; lim = str(dt.date.today() - dt.timedelta(days=30))
    for i, f in L:
        if f["marcador"] and f["fecha"] >= lim: Q[f["ref"] if f["liga"] == "otro" else i] = dict(m=f["marcador"], l=f["liga"], e=f.get("extra", {}), j=f.get("est", {}))
        for t_, p_, _, r_ in f.get("filas", []) if f["vale"] and f.get("mod") else []: t = T.setdefault(t_, [0, 0, 0.]); t[0] += 1; t[1] += r_; t[2] += p_
        for a in f["apuestas"]:
            if a["principal"] or a.get("pick"): P.append(dict(pr=int(a["principal"]), tipo=a["tipo"], pa=a.get("pa"), lec=a.get("lec"), dep=f.get("deporte"), id=i, liga=f["liga"], fecha=f["fecha"], hora=f["hora"], partido=f["partido"] if f["liga"] == "otro" else f"{f['visita']} en {f['local']}" if f["liga"] == "nfl" else f"{f['local']} – {f['visita']}", marcador=f["marcador"], vale=f["vale"], mod=f.get("mod", 1), texto=a["texto"], p=a["p"], cuota=a["cuota"] if a.get("casa") != "Kalshi" else None, vista=a.get("vista"), r=a["r"], **({"k": a["k"], "nj": clave(a["jugador"] or "")} if a.get("k") and not f["marcador"] else {})))
            if f["vale"] and f.get("mod") and a["r"] is not None and "filas" not in f and f["liga"] != "otro":
                # de cada pareja si/no solo cuenta el lado mas probable, para no contar dos veces lo mismo
                if a["tipo"] in ("Total", "Goles", "Hándicap", "Ambos marcan", "Ganador") and a["p"] < .5 or a.get("k") and a["p"] < .5 and not sola(a): continue
                t = T.setdefault(a["tipo"], [0, 0, 0.]); t[0] += 1; t[1] += a["r"]; t[2] += a["p"]
    V = []      # duelo por el resultado de cada partido: modelo propio contra las casas
    for i, f in L:
        if f.get("mod") and f["marcador"] and f.get("res") and f["res"][1]:
            h, v = f["marcador"]; y = 0 if h > v else 1 if h == v else 2
            if f["liga"] == "nfl" and y == 1: continue
            V.append(dict(id=i, l=f["liga"], f=f["fecha"], t=f"{f['visita']} en {f['local']}" if f["liga"] == "nfl" else f"{f['local']} – {f['visita']}", y=y, m=f["res"][0], c=f["res"][1], r=[h, v]))
    return dict(duelo=V, resultados=Q, principales=P, tipos=[[k, v[0], v[1], round(v[2], 2)] for k, v in sorted(T.items(), key=lambda x: -x[1][0])], marcadores={i: f["marcador"] for i, f in L if f["marcador"]})


if __name__ == "__main__":
    import web
    resolver(); D = sorted(x.parent for x in (RAIZ / "datos").glob("20*/resultado.json"))[-1]; web.crear(json.loads((D / "resultado.json").read_text(encoding="utf-8")))
