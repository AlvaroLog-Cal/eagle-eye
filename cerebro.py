"""Decide sobre las probabilidades: aprende de los aciertos y fallos, descarta trampas de las casas, elige y calcula el importe."""
import json, math
import numpy as np
from datos import RAIZ, HIST

EST = RAIZ / "datos" / "aprendizaje.json"
MIN_PRUEBA = 100     # partidos comprobados antes de poder decir que el modelo gana a las casas en un tipo de apuesta
KELLY, TOPE = .25, .02          # un cuarto de Kelly y nunca mas del 2 % del saldo
JUG = {"Yardas", "Recepciones", "Carreras", "Pases", "Pases de TD", "Intercepciones", "Touchdown", "Jugada más larga", "Defensas", "Pateadores", "Goleador", "Asistencias", "Tarjetas"}
lg = lambda p: math.log(min(max(p, .001), .999) / (1 - min(max(p, .001), .999)))
sg = lambda x: 1 / (1 + math.exp(-x))
TR = dict(margen="La casa se queda más de un 8% en este mercado", largo="Cuota muy larga: es donde más margen cobran las casas", popular="Apuesta popular: el público paga de más por ella", fino="Mercado con poco dinero: el precio puede ser viejo o tener límites bajos", bonito="El modelo y las casas no están nada de acuerdo: puede ser que el modelo no sepa algo, como una baja o una rotación",
          duda="El jugador es duda: puede no jugar o jugar poco", corta="Cuota tan baja que un solo fallo borra muchos aciertos", movida="La línea se ha movido en contra desde que se abrió", lejos="Bet365 paga claramente menos que la media del mercado", aprox="Estimación aproximada, sin comprobar con partidos pasados")


# ------------------------------------------------------------ aprendizaje
def _filas(R):
    F = []
    for i, f in R.items():
        if not f.get("vale", True) or f["marcador"] is None or not f.get("mod"): continue      # lo anterior mezclaba cuotas: no sirve para aprender
        if "filas" in f:
            n = {}
            for x in f["filas"]: n[x[0]] = n.get(x[0], 0) + 1
            F += [(i, t, p, pm, r, 1 / n[t] ** .5) for t, p, pm, r in f["filas"] if .02 < p < .98]; continue
        if f["liga"] == "otro": continue
        G = {}
        for a in f["apuestas"]:
            if a["r"] is None or a.get("solo") or not .02 < a["p"] < .98: continue
            k = a.get("k"); d = (a["tipo"], a.get("jid"), k[0], k[2]) if k else (a["tipo"], a["texto"])
            if d in G and G[d]["p"] >= a["p"]: continue        # de cada pareja mas/menos solo cuenta un lado
            G[d] = a
        n = {}
        for a in G.values(): n[a["tipo"]] = n.get(a["tipo"], 0) + 1
        F += [(i, a["tipo"], a["p"], a.get("pm"), a["r"], 1 / n[a["tipo"]] ** .5) for a in G.values()]
    return F


def _sesgo(x, y, w, s=.3):
    """Correccion en logit con prior normal(0, s): con pocos datos se queda cerca de cero."""
    b = 0.
    for _ in range(20):
        p = 1 / (1 + np.exp(-(x + b))); b -= (float((w * (p - y)).sum()) + b / s ** 2) / (float((w * p * (1 - p)).sum()) + 1 / s ** 2)
    return b


def aprender(R):
    """Una correccion por tipo de apuesta. Solo se activa si mejora partidos que NO ha visto (dejando uno fuera cada vez)."""
    F = _filas(R); T = {}; L = lambda p, y, w: float((w * -(y * np.log(p) + (1 - y) * np.log(1 - p))).sum() / w.sum())
    for t in sorted({f[1] for f in F}):
        G = [f for f in F if f[1] == t]; x = np.array([lg(f[2]) for f in G]); y = np.array([f[4] for f in G], float); w = np.array([f[5] for f in G]); g = np.array([f[0] for f in G]); ps = 1 / (1 + np.exp(-x)); U = np.unique(g)
        d = dict(n=len(G), partidos=len(U), aciertos=int(y.sum()), esperados=round(float(ps.sum()), 1), sesgo=0., activo=False)
        if len(U) >= 5:
            q = np.zeros(len(x))
            for i in U: m = g != i; q[g == i] = 1 / (1 + np.exp(-(x[~m] + _sesgo(x[m], y[m], w[m]))))
            a, b = L(ps, y, w), L(q, y, w); d.update(antes=round(a, 4), despues=round(b, 4), sesgo=round(_sesgo(x, y, w), 3), activo=bool(b < a - .001 and len(U) >= 12))
        M = [f for f in G if f[3] and .01 < f[3] < .99]; d["probado"] = False      # duelo con las casas, partido a partido
        if M:
            e = lambda p, r: -math.log(p if r else 1 - p); W = {}
            for f in M: W.setdefault(f[0], []).append(e(f[3], f[4]) - e(min(max(f[2], .01), .99), f[4]))
            v = np.array([np.mean(x) for x in W.values()]); d["duelo"] = [len(v), len(M), round(float(np.mean([e(min(max(f[2], .01), .99), f[4]) for f in M])), 4), round(float(np.mean([e(f[3], f[4]) for f in M])), 4)]
            d["probado"] = bool(len(v) >= MIN_PRUEBA and v.mean() > 1.64 * v.std(ddof=1) / len(v) ** .5)
        T[t] = d
    ps, y = np.array([f[2] for f in F]), np.array([f[4] for f in F], float); cal = [dict(p=round(float(ps[m].mean()), 3), real=round(float(y[m].mean()), 3), n=int(m.sum())) for a in np.arange(0, 1, .1) for m in [(ps >= a) & (ps < a + .1)] if m.sum() >= 10]
    E = dict(tipos=T, calibracion=cal, n=len(F), partidos=len({f[0] for f in F})); EST.write_text(json.dumps(E, ensure_ascii=False), encoding="utf-8"); return E


def estado(): return json.loads(EST.read_text(encoding="utf-8")) if EST.exists() else dict(tipos={}, calibracion=[], n=0, partidos=0)


# ------------------------------------------------------------ valor, trampas e importe
def importe(p, c):
    """Fraccion del saldo: un cuarto de Kelly con tope. Cero si a esa cuota no compensa."""
    return 0. if not c or p * c <= 1 else round(min(KELLY * (p * c - 1) / (c - 1), TOPE), 4)


def valorar(a, E, dudas=()):
    """La probabilidad es la del modelo, mas lo aprendido de sus fallos. La cuota y el precio de las casas (pm) solo se comparan despues."""
    t = E["tipos"].get(a["tipo"], {}); x = lg(a["p"]) + (t.get("sesgo", 0) if t.get("activo") else 0); pm = a.get("pm"); T = []
    q = sg(x); c = a.get("cuota"); a["pa"] = round(q, 4); a["justa"] = round(1 / max(q, 1e-4), 2); a["ev"] = round(q * c - 1, 4) if c else None
    if pm and abs(a["p"] - pm) > .12: T.append("bonito")
    elif a["ev"] is not None and a["ev"] > .08: T.append("bonito")
    if c and pm and 1 - pm * c > .08: T.append("margen")
    if (c and c > 6) or q < .12: T.append("largo")
    if q > .87: T.append("corta")
    if a["tipo"] in ("Touchdown", "Goleador") or (a["k"][1] == ">" and a["tipo"] in ("Yardas", "Recepciones", "Total", "Goles")): T.append("popular")
    if a.get("vol") is not None and a["vol"] < 200: T.append("fino")
    if a["jugador"] in dudas: T.append("duda")
    if a.get("mov") and a["mov"] < -.02: T.append("movida")
    if a.get("apr"): T.append("aprox")
    a["tr"] = T; return a


GRAVES = {"bonito", "duda", "largo", "corta", "aprox", "margen", "lejos"}


def nota(a):
    """Orden de los pronosticos: ni tan facil que no diga nada ni tan dificil que sea una loteria. No mira la cuota."""
    return -abs(a["pa"] - .68) - .04 * len({"duda", "aprox", "largo", "corta"} & set(a["tr"]))


HABITUAL = {"Ganador", "Hándicap", "Total", "Touchdown", "Goles", "Doble oportunidad", "Ambos marcan", "Goleador"}


def habitual(a):
    """Mercados que casi todas las casas ofrecen."""
    return a["tipo"] in HABITUAL or a["tipo"] == "Yardas" and a["k"][0] in ("yp", "yr", "yc")


def ordenar(L, piso=.5, techo=.82):
    """Todas las que podrian recomendarse: solo lineas abiertas en una casa, primero quien gana y luego las demas habituales."""
    return sorted([a for a in L if a.get("dk") and piso <= a["pa"] <= techo and not a.get("solo") and not {"duda", "aprox"} & set(a["tr"])], key=lambda a: (a["tipo"] in ("Ganador", "Doble oportunidad"), habitual(a), nota(a)), reverse=True)


def elegir(L, n=5, piso=.5, techo=.82):
    """Las mejores de un partido, sin repetir jugador ni mercado."""
    out, vis = [], set()
    for a in ordenar(L, piso, techo):
        v = a["jugador"] or a["k"][0]
        if v in vis: continue
        vis.add(v); out.append(a)
        if len(out) == n: break
    return out


# ------------------------------------------------------------ apuesta del dia (NFL y Premier) y otros deportes
MINIMO = .02        # ventaja minima: por debajo es ruido. Corners y tarjetas no entran: en la validacion no mejoran al azar


l_prob = lambda E, a: (E["tipos"].get(a["tipo"]) or {}).get("probado", False)


def del_dia(propios, E):
    """Solo NFL y Premier, y solo con cuota real de una casa. En prueba (sin importe) hasta que el modelo gane a las casas en ese tipo. La primera es la apuesta del dia si compensa; si no, la que mas cerca se queda."""
    X = []
    for m, l, a in propios:
        if a["cuota"] and a["tipo"] not in ("Córners", "Tarjetas") and not a.get("solo") and .5 <= a["pa"] <= .85 and a["cuota"] >= 1.2 and not GRAVES & set(a["tr"]):
            X.append({**a, "id": m["id"], "deporte": "NFL" if l == "nfl" else "Premier League", "hora": m["hora"], "partido": f"{m['visita']['corto']} en {m['local']['corto']}" if l == "nfl" else f"{m['local']['corto']} – {m['visita']['corto']}", "propio": 1, "compensa": int(a["ev"] >= MINIMO), "probado": int(l_prob(E, a)), "importe": importe(a["pa"], a["cuota"]) if l_prob(E, a) else 0.})
    return sorted(X, key=lambda a: (a["compensa"], a["compensa"] and habitual(a), min(a["ev"], .08) + a["pa"] / 4 if a["compensa"] else a["ev"]), reverse=True)[:10]


def otros(C, tabla):
    """El favorito de cada partido de los demas deportes, con su cuota real. Sin modelo propio: van en su pestaña y no se recomiendan."""
    T = {t["deporte"]: t for t in tabla}; X = []
    for c in C:
        t = T.get(c["deporte"]); aj = (t["favorito"] - t["previsto"]) * t["n"] / (t["n"] + 1500) if t and c["p"] > .5 else 0.
        q = min(max(c["p"] + aj, .02), .98); a = {**c, "tipo": "Ganador", "k": ["dif", ">" if c["lado"] == "home" else "<", 0, None], "jugador": None, "pm": c["p"], "pa": round(q, 4), "ajuste": round(aj, 4), "ev": round(q * c["cuota"] - 1, 4), "justa": round(1 / q, 2), "tr": []}
        if c["cuota"] and c.get("media") and c["cuota"] < c["media"] * .97: a["tr"].append("lejos")
        if a["ev"] > .08: a["tr"].append("bonito")
        if c["margen"] > .08: a["tr"].append("margen")
        X.append(a)
    F = {}
    for a in X:
        if a["id"] not in F or a["pa"] > F[a["id"]]["pa"]: F[a["id"]] = a
    return sorted(F.values(), key=lambda a: (a["deporte"], a["hora"], a["partido"]))[:150]


# ------------------------------------------------------------ que se aprende de cada fallo
def leccion(a, f):
    """Compara lo ocurrido con lo previsto y dice si fue mala suerte o un error de datos."""
    k = a.get("k"); s = (f.get("est") or {}).get(a.get("jid") or ""); h, v = f["marcador"]; T = a["tipo"]
    if k and k[0] in ("td", "yr", "yc", "re", "yrc", "ca") and s:
        u = s.get("tg", 0) + s.get("ca", 0); pre = a.get("uso"); n1 = lambda x: f"{x:g}".replace(".", ",")
        if pre and not .6 * pre <= u <= 1.5 * pre: return ("uso", f"Le dieron el balón {n1(u)} veces y el modelo esperaba unas {n1(pre)}. El error estuvo en el papel del jugador.")
        if pre: return ("suerte", f"Tuvo {n1(u)} oportunidades y lo previsto eran unas {n1(pre)}. El análisis era razonable y no salió.")
    if f.get("pre"):
        e = (h - v) - (f["pre"][0] - f["pre"][1]); g = "puntos" if f["liga"] == "nfl" else "goles"; lim = 14 if f["liga"] == "nfl" else 2
        if abs(e) >= lim: return ("partido", f"El marcador se alejó {abs(e):.0f} {g} de lo previsto: el partido fue muy distinto al esperado.")
    if a["p"] >= .5: return ("suerte", f"Con un {a['p']:.0%} de probabilidad, falla {round((1 - a['p']) * 10)} de cada 10 veces. Un fallo suelto no indica un error.")
    return ("riesgo", "Era una apuesta con menos del 50% de opciones: fallar era lo más probable.")
