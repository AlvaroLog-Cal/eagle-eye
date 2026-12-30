"""Todos los mercados de un partido con su probabilidad. Cada apuesta lleva una clave k = [campo, signo, linea, jugador]
que sirve igual para simular, para comprobar el resultado y para combinarla en la app.
Campos de equipo: dif (local-visita), tot, gl, gv, ambos, marcador, td_l, td_v, corners, tarjetas; con sufijo _1, _2 (mitades) o _q1.._q4 (cuartos)."""
import json, re, time
import numpy as np
from datos import bajar

es = lambda x: f"{x:g}".replace(".", ",")
NFL_TOT = {"Total Passing Yards": "yp", "Total Pass Completions": "cp", "Total Passing Touchdowns": "tp", "Total Carries": "ca", "Total Rushing Yards": "yc", "Total Receiving Yards": "yr", "Total Receptions": "re", "Total Passing Interceptions": "it", "Total Passing Attempts": "at",
           "Total Passing Plus Rushing Yards": "ypc", "Total Rushing Plus Receiving Yards": "yrc", "Longest Passing Completion": "lp", "Longest Reception": "lr", "Longest Rush": "lc", "Total Kicking Points": "pk", "Total Extra Points Made": "xp", "Total Field Goals Made": "fg", "Total Assists": "as", "Total Tackles Plus Assists": "ta", "Total Tackles": "tk", "Total Sacks": "sk"}
NFL_MIL = {"Passing Yards Milestones": "yp", "Receiving Yards Milestones": "yr", "Rushing Yards Milestones": "yc", "Rushing + Receiving Yards Milestones": "yrc", "Passing Touchdown Milestones": "tp", "Interceptions Thrown Milestones": "it", "Passing Attempts Milestones": "at", "Rushing Attempts Milestones": "ca", "Receptions Milestones": "re",
           "Kicking Points Milestones": "pk", "Field Goals Made Milestones": "fg", "Tackles + Assists Milestones": "ta", "Passing Completions Milestones": "cp", "Tackles Milestones": "tk", "Passing + Rushing Yards Milestones": "ypc", "Sacks Milestones": "sk", "Assists Milestones (Football)": "as"}
NOM = dict(yp="yardas de pase", cp="pases completados", tp="pases de touchdown", ca="carreras", yc="yardas de carrera", yr="yardas de recepción", re="recepciones", it="intercepciones lanzadas", at="pases intentados", ypc="yardas de pase y carrera", yrc="yardas de carrera y recepción", lp="yardas en su pase más largo", lr="yardas en su recepción más larga", lc="yardas en su carrera más larga",
           pk="puntos del pateador", xp="puntos extra", fg="field goals", tk="placajes", ta="placajes y asistencias", sk="sacks", td="touchdowns", **{"as": "asistencias en placaje"})
TIPO = dict(yp="Yardas", yc="Yardas", yr="Yardas", ypc="Yardas", yrc="Yardas", lp="Jugada más larga", lr="Jugada más larga", lc="Jugada más larga", cp="Pases", at="Pases", tp="Pases de TD", it="Intercepciones", ca="Carreras", re="Recepciones", pk="Pateadores", xp="Pateadores", fg="Pateadores", tk="Defensas", ta="Defensas", sk="Defensas", **{"as": "Defensas"})
KAL = {"KXNFLTD": "td", "KXNFLANYTD": "td", "KXNFLPASSCOMP": "cp", "KXNFLRECYDS": "yr", "KXNFLRSHYDS": "yc", "KXNFLPASSYDS": "yp", "KXNFLREC": "re", "KXNFLRSHATT": "ca", "KXNFLPASSTDS": "tp", "KXNFLPASSATT": "at", "KXNFLPASSCMP": "cp", "KXNFLRRYDS": "yrc", "KXNFLPASSINT": "it", "KXNFL2TD": "td"}


# ------------------------------------------------------------ Kalshi: precio real de los mercados de jugador
def kalshi(fecha_us):
    """{partido: [(campo, linea, nombre, compra, venta, volumen)]} de los mercados abiertos ese dia (hora de EE. UU.)."""
    dia = f"{fecha_us:%y%b%d}".upper(); out = {}
    for s, c in KAL.items():
        cur = ""
        for _ in range(12):
            try: j = json.loads(bajar(f"https://api.elections.kalshi.com/trade-api/v2/markets?limit=1000&status=open&series_ticker={s}{cur}", 3))
            except Exception: break
            for m in j.get("markets", []):
                ev = m["event_ticker"].split("-")[1]
                if not ev.startswith(dia): continue
                n = (m.get("yes_sub_title") or m["title"]).split(":")[0].strip(); L = m.get("floor_strike")
                if L is None: q = re.search(r"(\d+)\+", m.get("yes_sub_title") or m["title"]); L = float(q.group(1)) - .5 if q else 1.5 if s == "KXNFL2TD" else .5
                b, a = float(m.get("yes_bid_dollars") or 0), float(m.get("yes_ask_dollars") or 0)
                if 0 < b < a < 1 and a - b <= .12: out.setdefault(ev[7:], []).append((c, float(L), n, b, a, float(m.get("volume_fp") or 0)))
            if not j.get("cursor"): break
            cur = "&cursor=" + j["cursor"]
        time.sleep(.25)
    return out


# ------------------------------------------------------------ Kalshi: precio de los mercados de equipo, para contrastar cada cuota
EQK = {"nfl": ("KXNFLGAME", "KXNFLSPREAD", "KXNFLTOTAL", "KXNFLTEAMTOTAL"), "epl": ("KXEPLGAME", "KXEPLSPREAD", "KXEPLTOTAL", "KXEPLBTTS")}


def kalshi_equipos(fecha):
    """{liga: {partido: [[serie, final del codigo, nombre, linea, compra, venta, volumen]]}}"""
    dia = f"{fecha:%y%b%d}".upper(); out = {}
    for liga, S in EQK.items():
        for s in S:
            cur = ""
            for _ in range(8):
                try: j = json.loads(bajar(f"https://api.elections.kalshi.com/trade-api/v2/markets?limit=1000&status=open&series_ticker={s}{cur}", 3))
                except Exception: break
                for m in j.get("markets", []):
                    p = m["ticker"].split("-"); b, a = float(m.get("yes_bid_dollars") or 0), float(m.get("yes_ask_dollars") or 0)
                    if len(p) > 2 and p[1].startswith(dia) and 0 < b < a < 1 and a - b <= .05: out.setdefault(liga, {}).setdefault(p[1][7:], []).append([s[5:], p[-1], m.get("yes_sub_title") or "", m.get("floor_strike"), b, a, float(m.get("volume_fp") or 0)])
                if not j.get("cursor"): break
                cur = "&cursor=" + j["cursor"]
            time.sleep(.25)
    return out


def _igual(n, T):
    from premier import norm
    from difflib import SequenceMatcher
    n = norm(n); return max((1. if n == norm(t) or norm(t).startswith(n + " ") and n != "manchester" else SequenceMatcher(None, n, norm(t)).ratio() for t in T if t), default=0)


def evento(E, liga, m, alias=()):
    """Codigo del partido en Kalshi y de sus equipos, o None si no se reconoce con seguridad."""
    KA = {"JAX": "JAC", "LAR": "LA", "WSH": "WAS"}; L, V = m["local"], m["visita"]
    if liga == "nfl": h, a = KA.get(L["abr"], L["abr"]), KA.get(V["abr"], V["abr"]); return (a + h, h, a) if a + h in E else None
    for e, F in E.items():
        n = {f[1]: f[2] for f in F if f[0] == "GAME" and f[1] != "TIE"}
        if len(n) != 2: continue
        for h, a in (tuple(n), tuple(n)[::-1]):
            if min(_igual(n[h], [L["nombre"], L["corto"], *alias[:1]]), _igual(n[a], [V["nombre"], V["corto"], *alias[1:]])) > .8: return e, h, a


def referencia(K, liga, m, alias=()):
    """{(campo, linea): (P(campo > linea), volumen)} mas («gana», «h» | «x» | «a»). Vacio si no se reconoce el partido con seguridad."""
    E = K.get(liga, {}); z = evento(E, liga, m, alias)
    if not z: return {}
    ev, h, a = z; R, G = {}, {}
    for s, c, _, x, b, v, vol in E[ev]:
        q = (b + v) / 2; t = c.rstrip("0123456789")
        if s == "GAME": G["x" if c == "TIE" else "h" if c == h else "a"] = (q, vol)
        elif s == "SPREAD" and x is not None and t in (h, a): R[("dif", x) if t == h else ("dif", -x)] = (q if t == h else 1 - q, vol)
        elif s == "TOTAL" and x is not None: R["tot", x] = (q, vol)
        elif s == "TEAMTOTAL" and x is not None and t in (h, a): R["gl" if t == h else "gv", x] = (q, vol)
        elif s == "BTTS": R["ambos", .5] = (q, vol)
    if set(G) >= ({"h", "a"} if liga == "nfl" else {"h", "x", "a"}):
        t = sum(q for q, _ in G.values())
        if .94 < t < 1.06:
            for k, (q, vol) in G.items(): R["gana", k] = (q / t, vol)
    return R


def contrasta(c, R, liga):
    """Pone en cada apuesta de equipo la media entre el precio de la casa sin margen y el de Kalshi."""
    if not R: return
    g = lambda k, x: R.get((k, x)); W = {k: R.get(("gana", k)) for k in "hxa"}
    for a in c:
        k, op, L, e = a["k"]; z = None
        if a["jugador"]: continue
        if k == "dif" and op == "=": z = W["x"]
        elif k == "dif" and L == 0 and (liga == "nfl" or e == "3"): z = W["h" if op == ">" else "a"]
        elif k == "dif" and liga == "epl" and L in (-.5, .5) and W["x"]: q = W["h" if L < 0 else "a"]; z = (q[0] + W["x"][0], q[1])
        elif k == "ambos": q = g("ambos", .5); z = q and (q[0] if L == 1 else 1 - q[0], q[1])
        elif k in ("dif", "tot", "gl", "gv") and isinstance(L, (int, float)):
            if L % 1: q = g(k, L); z = q and (q[0] if op == ">" else 1 - q[0], q[1])
            else:       # linea entera: se descuentan las nulas
                s, b = g(k, L + .5), g(k, L - .5)
                if s and b and s[0] + 1 - b[0] > .5: q = s[0] / (s[0] + 1 - b[0]); z = (q if op == ">" else 1 - q, min(s[1], b[1]))
        if z and .01 < z[0] < .99: a["pm"] = round((a["pm"] + z[0]) / 2 if a["pm"] else z[0], 4); a["ref"] = 1


# ------------------------------------------------------------ constructores
def ap(tipo, texto, p, k, cuota=None, casa=None, pm=None, jugador=None, apr=0, dk=None):
    """dk = 1 si la casa tiene abierta esa linea y ese lado. Una cuota real ya lo demuestra."""
    return dict(dk=int(bool(cuota)) if dk is None else int(dk), tipo=tipo, texto=texto, p=round(float(p), 4), k=k, cuota=cuota, casa=casa, pm=None if pm is None else round(float(pm), 4), jugador=jugador, apr=apr)


def lados(arr, L):
    """Probabilidad de mas y de menos quitando las nulas."""
    g, m = float((arr > L).mean()), float((arr < L).mean()); s = max(g + m, 1e-9); return g / s, m / s


def larga(rng, n, media, forma, L, sd=None):
    x = rng.gamma(forma, media / forma, 20000) if sd is None else rng.normal(media, sd, 20000); return float(1 - ((x <= L).mean() ** n).mean())


def jugador_nfl(P, KM, atleta, jid, nombre, norm, A, rng, extra):
    """Todas las apuestas de un jugador que publica la casa o Kalshi. A: {campo: simulaciones}; extra: datos de jugada mas larga."""
    out, vis = [], set(); Q = P[P.atleta == str(atleta)] if atleta else P.iloc[:0]; km = {(c, L): (b, a, v) for c, L, n, b, a, v in KM if norm(n) == norm(nombre)}
    tn = {r.tipo.replace(" (incl. overtime)", "") for r in Q.itertuples()}; ABT = {.5: "Anytime Touchdown Scorer", 1.5: "Player to score 2 or more touchdowns", 2.5: "Player to score 3 or more touchdowns"}
    PR = {(NFL_TOT[r.tipo.replace(" (incl. overtime)", "")], float(r.linea)) for r in Q.itertuples() if r.tipo.replace(" (incl. overtime)", "") in NFL_TOT and r.linea is not None}      # lineas con «mas» y «menos»
    HI = {(NFL_MIL[r.tipo], float(r.linea) - .5) for r in Q.itertuples() if r.tipo in NFL_MIL and r.linea is not None}      # solo «X o mas»
    def mete(c, L, mitad=""):
        if (c, L, mitad) in vis or (c not in A and c not in extra): return
        vis.add((c, L, mitad))
        if c in extra: g = extra[c](L); m = 1 - g
        else:
            x = A[c]
            if mitad: x = x * rng.beta(*((4, 4) if mitad == "_1" else (2.1, 6.9)), len(x))
            g, m = lados(x, L)
        if max(g, m) > .985: return
        z = None if mitad else km.get((c, L)); q = " en la 1.ª parte" if mitad == "_1" else " en el 1.er cuarto" if mitad else ""; t = TIPO.get(c, "Touchdown"); entero = L % 1 != 0
        for op, p in ((">", g), ("<", m)):
            if c == "td":
                if op == "<": continue
                tx = f"{nombre} anota " + ("un touchdown" if L < 1 else f"{int(L + .5)} o más touchdowns")
            elif op == ">" and not mitad and (c, L) not in PR: tx = f"{nombre}: {es(L + .5)} o más {NOM[c]}"
            else: tx = f"{nombre}: {'más' if op == '>' else 'menos'} de {es(L)} {NOM[c]}{q}"
            pm = None      # Kalshi es una bolsa: su precio solo sirve para comparar
            if z: pm = (z[0] + z[1]) / 2; pm = pm if op == ">" else 1 - pm
            dk = bool(mitad) or (ABT.get(L) in tn if c == "td" else (c, L) in PR or op == ">" and (c, L) in HI)
            out.append(ap(t, tx, p, [c + mitad, op, L, jid], None, None, pm, nombre, int(bool(mitad) or c in extra), dk)); out[-1]["bolsa"] = int(z is not None)
    if "td" in A: mete("td", .5); mete("td", 1.5); mete("td", 2.5)
    for r in Q.itertuples():
        t = r.tipo.replace(" (incl. overtime)", ""); mi = "_1" if "1st Half" in t else "_q1" if "1st Quarter" in t else ""; b = re.sub(r"^1st (Half|Quarter) | - 1st (Half|Quarter)$", "", t)
        if b in NFL_TOT and r.linea is not None: mete(NFL_TOT[b], float(r.linea), mi)
        elif b in NFL_MIL and r.linea is not None and not mi: mete(NFL_MIL[b], float(r.linea) - .5)
    for (c, L) in km: mete(c, L)
    return out


def defensas_nfl(P, D, espn, nombres, sim, rng):
    """Placajes, sacks y patadas: media reciente del jugador, con dispersion real."""
    out = []; T = set(NFL_TOT) | set(NFL_MIL)
    for at in P.atleta.unique():
        q = espn.get(at); d = D.get(q)
        if d is None: continue
        Q = P[P.atleta == at]
        vis = set(); PR = {(NFL_TOT[t], float(r.linea)) for r in Q.itertuples() for t in [r.tipo.replace(" (incl. overtime)", "")] if t in NFL_TOT and r.linea is not None}
        for r in Q.itertuples():
            t = r.tipo.replace(" (incl. overtime)", ""); c = NFL_TOT.get(t) or NFL_MIL.get(t)
            if c not in ("tk", "as", "ta", "sk", "fg", "xp", "pk") or r.linea is None: continue
            L = float(r.linea) - (.5 if t in NFL_MIL else 0)
            if (c, L) in vis: continue
            vis.add((c, L)); mu = d[c]
            mu = max(mu, .05); ph = {"tk": 1.35, "as": 1.4, "ta": 1.5, "sk": 1.15, "fg": 1.0, "xp": 1.05, "pk": 1.9}[c]; sim.setdefault(q, {})[c] = [round(mu, 3), ph]
            x = rng.poisson(mu, 40000) if ph <= 1.01 else rng.negative_binomial(mu / (ph - 1), 1 / ph, 40000); g, m = lados(x, L)
            for op, p in ((">", g), ("<", m)):
                if .03 < p < .985: j_ = nombres.get(q, d["n"]); out.append(ap(TIPO[c], f"{j_}: {es(L + .5)} o más {NOM[c]}" if op == ">" and (c, L) not in PR else f"{j_}: {'más' if op == '>' else 'menos'} de {es(L)} {NOM[c]}", p, [c, op, L, q], jugador=j_, apr=1, dk=op == ">" or (c, L) in PR))
    return out


def equipo_nfl(P, L, H, V, idl, sh, sa, th, ta, dh, da, ot, rng):
    """Totales de equipo, cuartos, mitades, lineas alternativas y prorroga."""
    out = []; N = len(sh); dif, tot = sh - sa, sh + sa; f = lambda v: f"{v:+g}".replace(".", ","); vis = set()
    def ou(c, arr, x, tx, tipo, a=0, dk=1):
        if (c, x) in vis: return
        vis.add((c, x)); g, m = lados(arr, x)
        for op, p in ((">", g), ("<", m)):
            if .03 < p < .97: out.append(ap(tipo, f"{tx}: {'más' if op == '>' else 'menos'} de {es(x)} puntos" if "touchdowns" not in tx else tx.replace("touchdowns", f"{'más' if op == '>' else 'menos'} de {es(x)} touchdowns"), p, [c, op, x, None], apr=a, dk=dk))
    for r in P[P.tipo == "Team Total Points"].itertuples(): ou(*(("gl", sh, r.linea, f"Los {H}") if r.equipo == idl else ("gv", sa, r.linea, f"Los {V}")), "Puntos de equipo")
    for r in P[P.tipo == "Team Total Touchdowns"].itertuples(): ou(*(("td_l", th + dh, r.linea, f"Los {H}: touchdowns") if r.equipo == idl else ("td_v", ta + da, r.linea, f"Los {V}: touchdowns")), "Puntos de equipo")
    s0, t0 = (L["spread"], L["total"]) if L and L["spread"] is not None else (round(-dif.mean() * 2) / 2, round(tot.mean() * 2) / 2)
    for e in (x / 2 for x in range(-20, 21) if x):
        for h, n, op, lim in ((s0 + e, H, ">", -(s0 + e)), (-s0 + e, V, "<", -s0 + e)):
            g, m = lados(dif, lim); p = g if op == ">" else m
            if .08 < p < .95 and h: out.append(ap("Hándicap alternativo", f"{n} {f(h)}", p, ["dif", op, lim, None]))
    for e in (x / 2 for x in range(-20, 21) if x): ou("tot", tot, t0 + e, "Partido", "Total alternativo", dk=0)
    fg = lambda s, t, d: np.maximum(np.rint((s - 6.96 * (t + d)) / 3), 0).astype(int); fh, fa = fg(sh, th, dh), fg(sa, ta, da); w = [.215, .30, .205, .28]; R = [th + dh, fh, ta + da, fa]; z = []; resto = 1.
    for j in range(3): B = [rng.binomial(x, w[j] / resto) for x in R]; R = [x - b for x, b in zip(R, B)]; resto -= w[j]; z.append(B)
    z.append(R); Z = [(7 * a + 3 * b, 7 * c + 3 * d) for a, b, c, d in z]; per = [("_1", "1.ª parte", (Z[0][0] + Z[1][0], Z[0][1] + Z[1][1]), "1st Half")] + [(f"_q{j + 1}", f"{j + 1}.º cuarto", Z[j], ("1st", "2nd", "3rd", "4th")[j] + " Quarter") for j in range(4)]
    for suf, nom, (h, v), dk in per:
        d = h - v; pe = float((d == 0).mean())
        for n, op, p in ((H, ">", (d > 0).mean()), (V, "<", (d < 0).mean())): out.append(ap("Mitades y cuartos", f"{nom}: ganan los {n} (empate, nula)", p / (1 - pe), ["dif" + suf, op, 0, None], apr=1, dk=bool((P.tipo == dk + " Moneyline").any())))
        for r in P[P.tipo == dk + " Total"].itertuples():
            if r.linea: ou("tot" + suf, h + v, r.linea, nom, "Mitades y cuartos", 1)
    po = bool((P.tipo == "Will There Be Overtime?").any()); out += [ap("Prórroga", "Hay prórroga", ot.mean(), ["pro", ">", .5, None], dk=po), ap("Prórroga", "No hay prórroga", 1 - ot.mean(), ["pro", "<", .5, None], dk=po)]; return out


# ------------------------------------------------------------ Premier
def sinmargen(c, k=1.09):
    """Precio de un solo lado: probabilidad aproximada sin el margen de la casa (mas margen cuanto mas improbable)."""
    return float((1 / c) ** k)


def equipo_epl(P, H, V, idl, gh, ga, rng, corners, mu):
    out = []; N = len(gh); dif, tot = gh - ga, gh + ga; h1, a1 = rng.binomial(gh, .45), rng.binomial(ga, .45); h2, a2 = gh - h1, ga - a1; S = {"dif": dif, "tot": tot, "gl": gh, "gv": ga, "dif_1": h1 - a1, "tot_1": h1 + a1, "gl_1": h1, "gv_1": a1, "dif_2": h2 - a2, "tot_2": h2 + a2, "gl_2": h2, "gv_2": a2}
    pr = {}
    def pareja(L):      # dos filas con la misma linea: la casa publica primero el «mas» o el «si»
        return [(x, L[j + 1]) for j, x in enumerate(L[:-1]) if j % 2 == 0]
    from premier import desmargen
    def ou(tipo, filas, c, tx, grupo, uni):
        G = {}
        for r in filas: G.setdefault(r.linea, []).append(r.cuota)
        for L, q in G.items():
            if L is None: continue
            g, m = lados(S[c], L); d = desmargen(q[:2]) if len(q) >= 2 and .98 < 1 / q[0] + 1 / q[1] < 1.2 else None
            if d is not None and abs(d[0] - g) > abs(d[1] - g): q = q[1::-1]; d = d[::-1]
            for j, (op, p) in enumerate(((">", g), ("<", m))):
                cu = q[j] if d is not None else (q[0] if op == ">" and len(q) == 1 else None)
                if .03 < p < .98: out.append(ap(grupo, f"{tx}: {'más' if op == '>' else 'menos'} de {es(L)} {uni}", p, [c, op, L, None], cu, "DraftKings" if cu else None, d[j] if d is not None else sinmargen(cu) if cu else None))
    sel = lambda t: [r for r in P[P.tipo == t].itertuples() if r.cuota]
    for t, s, n in (("Team Total Goals", "", ""), ("1st Half Team Total Goals", "_1", ", 1.ª parte")):
        for lado, c, e in ((1, "gl", H), (0, "gv", V)): ou(t, [r for r in sel(t) if (r.equipo == idl) == bool(lado)], c + s, e + n, "Goles de equipo", "goles")
    ou("", sel("1st Half Total"), "tot_1", "1.ª parte", "Mitades", "goles")
    for t, s, n in (("1st Half Moneyline", "_1", "1.ª parte"), ("2nd Half Moneyline", "_2", "2.ª parte")):
        R = sel(t); q = {("h" if r.equipo == idl else "a" if r.equipo else "x"): r.cuota for r in R}; d = S["dif" + s]; D = desmargen([q[k] for k in "hxa"]) if len(q) == 3 else [None] * 3
        for k, tx, op, p, j in (("h", f"{n}: gana {H}", ">", (d > 0).mean(), 0), ("x", f"{n}: empate", "=", (d == 0).mean(), 1), ("a", f"{n}: gana {V}", "<", (d < 0).mean(), 2)): out.append(ap("Mitades", tx, p, ["dif" + s, op, 0, None if op == "=" else "3"], q.get(k), "DraftKings" if q.get(k) else None, D[j]))
    un = lambda t, m: next((r.cuota for r in sel(t) if (r.equipo == idl) == m), None)
    for m, e, g, c in ((True, H, dif, ">"), (False, V, -dif, "<")):
        cu = un("To Win by 2 Goals or More", m); out.append(ap("Hándicap", f"{e} -1,5", (g > 1.5).mean(), ["dif", c, 1.5 if m else -1.5, None], cu, "DraftKings" if cu else None, sinmargen(cu) if cu else None)); out.append(ap("Hándicap", f"{V if m else H} +1,5", (g < 1.5).mean(), ["dif", "<" if m else ">", 1.5 if m else -1.5, None]))
    out += [ap("Portería a cero", f"{H} no encaja", (ga == 0).mean(), ["gv", "<", .5, None]), ap("Portería a cero", f"{V} no encaja", (gh == 0).mean(), ["gl", "<", .5, None]), ap("Goles pares o impares", "Goles pares", (tot % 2 == 0).mean(), ["par", "=", 1, None]), ap("Goles pares o impares", "Goles impares", (tot % 2 == 1).mean(), ["par", "=", 0, None])]
    M = np.bincount(np.minimum(gh, 9) * 10 + np.minimum(ga, 9), minlength=100) / N
    for j in np.argsort(-M)[:14]: out.append(ap("Marcador exacto", f"{H} {j // 10} – {j % 10} {V}", M[j], ["marcador", "=", f"{j // 10}-{j % 10}", None]))
    for l in (7.5, 8.5, 9.5, 10.5, 11.5, 12.5):
        q = [r.cuota for r in sel("Total Corners") if r.linea == l]; g, m = lados(corners, l)
        d = desmargen(q[:2]) if len(q) == 2 else None
        if d is not None and abs(d[0] - g) > abs(d[1] - g): q, d = q[::-1], d[::-1]
        for j, (op, p) in enumerate(((">", g), ("<", m))):
            if .04 < p < .97: cu = q[j] if d is not None else q[0] if q and op == ">" else None; out.append(ap("Córners", f"{'Más' if op == '>' else 'Menos'} de {es(l)} córners", p, ["corners", op, l, None], cu, "DraftKings" if cu else None, d[j] if d is not None else sinmargen(cu) if cu else None))
    return out


SOLO = {"Shots Milestones": ("Tiros", "{n}: {l} o más tiros", "ti"), "Shots on Target Milestones": ("Tiros", "{n}: {l} o más tiros a puerta", "tp"), "Tackles Milestones": ("Entradas y faltas", "{n}: {l} o más entradas", "en"), "Fouls Committed Milestones": ("Entradas y faltas", "{n}: {l} o más faltas cometidas", "fc"), "Fouls Milestones": ("Entradas y faltas", "{n}: {l} o más faltas recibidas", "fr"),
        "Offsides Milestones": ("Entradas y faltas", "{n}: {l} o más fueras de juego", "fj"), "Goalkeeper Saves Milestones": ("Paradas", "{n}: {l} o más paradas", "pa"),
        "First Goalscorer": ("Goleador", "{n} marca el primer gol", "pg"), "To Score in Both Halves": ("Goleador", "{n} marca en las dos partes", "g2")}


PROPIAS = dict(ti=(1, 2, 3), tp=(1, 2), fc=(1, 2), fr=(1, 2), fj=(1,), en=(1, 2, 3), pa=(2, 3, 4))


def jugador_epl(c, z, filas, at, ritmo, ES, H, fecha, goles, tot):
    """Tiros, faltas, fueras de juego, entradas y paradas con el ritmo real del jugador. La casa solo dice que lineas ofrece y a que cuota."""
    import propio
    Q = {}; h = [x for x in H.get(str(z.id), {}).get("history", []) if x["kickoff_time"][:10] < str(fecha) and x["minutes"]][::-1]; w = [.5 ** (k / 12) for k in range(len(h))]; md = ES.get(z.pos, [1., 0.]); K = 4.
    if ritmo is not None: Q |= dict(zip(propio.CE, ritmo))
    for n, f, v in (("en", "tackles", md[0]), ("pa", "saves", md[1])): Q[n] = (K * v + sum(a * x[f] for a, x in zip(w, h))) / (K + sum(a * x["minutes"] / 90 for a, x in zip(w, h)))
    if z.pos == 1: Q = dict(pa=Q["pa"])
    else: Q.pop("pa")
    L = {(SOLO[r.tipo][2], int(r.linea or 1)): r.cuota for r in filas if r.cuota}; T = {v[2]: v[:2] for v in SOLO.values()}; m90, ms = min(z.mt, 90), z.ms
    for n, mu in Q.items():
        for k in sorted(set(PROPIAS[n]) | {l for a, l in L if a == n}):
            p = propio.mezcla(mu, k, z.tit, z.pj, m90, ms); cu = L.get((n, k))
            if .06 < p < .97 and (cu or z.pj > .5): x = ap(T[n][0], T[n][1].format(n=z.nombre, l=k), p, [n, ">", k - .5, f"f{z.id}"], cu, "DraftKings" if cu else None, sinmargen(cu, 1.12) if cu else None, z.nombre); x["at"] = at; c.append(x)
    X = goles.astype(float)
    for n, p in (("pg", (X / np.maximum(tot, 1)).mean()), ("g2", np.where(X > 0, 1 - .45 ** X - .55 ** X, 0).mean())):
        if (n, 1) in L and p > .01: c.append(ap(T[n][0], T[n][1].format(n=z.nombre), p, [n, ">", .5, f"f{z.id}"], L[n, 1], "DraftKings", sinmargen(L[n, 1], 1.12), z.nombre))
