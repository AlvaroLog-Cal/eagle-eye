"""Simulador de apuestas NFL + Premier.  Uso:  python simular.py [--fecha AAAA-MM-DD] [--n 200000] [--sin-historico] [--sin-descarga] [--validar]"""
import argparse, datetime as dt, json, shutil, zlib
from concurrent.futures import ThreadPoolExecutor
from statistics import NormalDist
import numpy as np, pandas as pd
import afinar, auditoria, cazador, cerebro, datos, deportes, fichas, historial, mercados, nfl, premier
from datos import HIST, RAIZ

FD = {"Manchester United": "Man United", "Manchester City": "Man City", "Nottingham Forest": "Nott'm Forest", "Tottenham Hotspur": "Tottenham", "Newcastle United": "Newcastle", "Leeds United": "Leeds",
      "AFC Bournemouth": "Bournemouth", "Brighton & Hove Albion": "Brighton", "Ipswich Town": "Ipswich", "Hull City": "Hull", "Coventry City": "Coventry", "West Ham United": "West Ham", "Wolverhampton Wanderers": "Wolves", "Leicester City": "Leicester"}
MIN_MB = 150   # espacio libre minimo antes de escribir
dec = lambda a: None if a in (None, 0) else round(1 + (a / 100 if a > 0 else 100 / -a), 3)
r3 = lambda x: round(float(x), 4)


def apuesta(tipo, texto, p, k, cuota=None, pm=None, jugador=None, casa=None):
    return mercados.ap(tipo, texto, p, k, cuota, casa or ("DraftKings" if cuota else None), pm, jugador)


def sinm(*c):
    """Probabilidades sin margen, o None si falta algun precio."""
    return premier.desmargen(c) if all(c) else [None] * len(c)


def entero(rng, x, s):
    """Escala un recuento sin perder que es un numero entero."""
    return x if abs(s - 1) < .01 else np.floor(x * s + rng.random(len(x)))


def margen_mercado(L):
    """Margen esperado: media entre el handicap y el que implica la cuota de ganador (SD 12,5 puntos)."""
    if not (L["h"] and L["a"]): return -L["spread"]
    q = premier.desmargen([L["h"], L["a"]])[0]
    return (-L["spread"] + 12.5 * NormalDist().inv_cdf(float(q))) / 2


def leer(D, i, n):
    f = D / f"{n}_{i}.json"
    return json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}


def leer_k(D):
    f = D / "kalshi_eq.json"; return json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}


def cabecera(D, i, S):
    c = S["header"]["competitions"][0]; e = leer(D, i, "estado"); L = {}
    for x in c["competitors"]:
        t = x["team"]; L[x["homeAway"]] = dict(nombre=t["displayName"], corto=t.get("shortDisplayName") or t.get("name") or t["displayName"], abr=t["abbreviation"], color=t.get("color"), espn=str(t["id"]))
    return dict(noticias=leer(D, i, "noticias"), id=i, hora=c["date"], local=L["home"], visita=L["away"], estadio=S["gameInfo"].get("venue", {}).get("fullName"), estado=e.get("estado", "pre"), marcador=e.get("marcador"))


def linea(S):
    P = S.get("pickcenter") or []
    if not P: return None
    q = P[0]; h, a = q["homeTeamOdds"], q["awayTeamOdds"]
    return dict(casa=q["provider"]["name"], spread=q.get("spread"), total=q.get("overUnder"), over=dec(q.get("overOdds")), under=dec(q.get("underOdds")), h=dec(h.get("moneyLine")), a=dec(a.get("moneyLine")),
                x=dec((q.get("drawOdds") or {}).get("moneyLine")), sh=dec(h.get("spreadOdds")), sa=dec(a.get("spreadOdds")))


def props(D, i):
    F = []
    for x in leer(D, i, "props") or []:
        a = x.get("athlete", {}).get("$ref", ""); c = x.get("current") or {}
        F.append(dict(tipo=x["type"]["name"], atleta=a.split("/")[-1].split("?")[0], linea=(c.get("target") or {}).get("value"), cuota=(c.get("over") or {}).get("decimal"), equipo=(x.get("team") or {}).get("$ref", "").split("?")[0].split("/")[-1]))
    return pd.DataFrame(F, columns=["tipo", "atleta", "linea", "cuota", "equipo"]).astype(object).pipe(lambda x: x.where(x.notna(), None))


# ---------------------------------------------------------------- NFL
def partido_nfl(i, D, N, K):
    g, pw, R, uso, A, DEF, pl, ros, t0, DD, KK, E = K; S = leer(D, i, "sum"); m = cabecera(D, i, S); L = linea(S); P = props(D, i); rng = np.random.default_rng(zlib.crc32(i.encode()))
    ab = {k: nfl.ALIAS.get(m[k]["abr"], m[k]["abr"]) for k in ("local", "visita")}; z = g[(g.home_team == ab["local"]) & (g.away_team == ab["visita"]) & ((g.gameday - pd.Timestamp(m["hora"][:10])).abs() <= pd.Timedelta(days=2))]
    if len(z): z = z.iloc[0]; m["local"]["descanso"], m["visita"]["descanso"] = int(z.home_rest), int(z.away_rest); m["techo"] = z.roof if isinstance(z.roof, str) else None
    les = {}; m["bajas"] = {}
    for t in S.get("injuries", []):
        k = "local" if t["team"]["abbreviation"] == m["local"]["abr"] else "visita"; z = []
        for x in t["injuries"]:
            q = pl["espn"].get(str(x["athlete"].get("id") or "")); les[q or x["athlete"]["displayName"]] = x["status"]
            z.append(dict(n=x["athlete"]["displayName"], pos=x["athlete"]["position"]["abbreviation"], e=x["status"], d=(x.get("details") or {}).get("type")))
        m["bajas"][k] = z
    fuera = {q for q, e in les.items() if e in ("Out", "Injured Reserve", "Doubtful")}
    con = lambda pre: [pl["espn"].get(a) for a in P[P.tipo.str.startswith(pre)].atleta.unique()]
    lin = lambda pre: {pl["espn"].get(r.atleta): r.linea for r in P[P.tipo.str.startswith(pre)].itertuples() if r.linea}
    esp = {v: k for k, v in pl["espn"].items()}; KA = {"JAX": "JAC", "LAR": "LA", "WSH": "WAS"}; KM = KK.get("".join(KA.get(m[k]["abr"], m[k]["abr"]) for k in ("visita", "local")), [])
    LCO, LCA, LCP, LAT = lin("Total Receptions"), lin("Total Carries"), lin("Total Pass Completions"), lin("Total Passing Attempts"); LP, LR, LC, LTD = lin("Total Passing Yards"), lin("Total Rushing Yards"), lin("Total Receiving Yards"), con("Anytime Touchdown")
    equipo = lambda q: ros.get(q) or (uso.team.get(q))
    lados = {}
    for k in ("local", "visita"):
        qb = [q for q in LP if q and equipo(q) == ab[k] and q not in fuera]
        if not qb:
            c = uso[(uso.position == "QB") & (uso.index.map(equipo) == ab[k]) & ~uso.index.isin(fuera)].sort_values(["t", "att"]); qb = [c.index[-1]]
        qb = qb[0]; act = {q for q in LTD + list(LR) + list(LC) if q and equipo(q) == ab[k]}
        if len(act) < 5: act = {q for q in uso.index[(uso.t >= t0 - 3)] if equipo(q) == ab[k]}
        act = [q for q in act if q not in fuera and q in uso.index and uso.position[q] != "QB"]; U = uso
        if qb not in uso.index:
            b = uso[uso.position == "QB"].median(numeric_only=True); U = pd.concat([uso, pd.DataFrame([{**b, "player_display_name": pl["nombre"].get(qb, "QB"), "position": "QB", "team": ab[k], "ypa": 6.5}], index=[qb])])
        a = nfl.pesos_td(U, act + [qb], qb); lados[k] = dict(qb=qb, a=a)
        m[k]["qb"] = a.player_display_name[qb]; m[k]["qbid"] = qb
    mh, ma = nfl.esperado(R, ab["local"], ab["visita"], lados["local"]["qb"], lados["visita"]["qb"]); m["modelo_puro"] = [r3(mh), r3(ma)]
    w = nfl.PESO_MODELO if L and L["spread"] is not None else 1
    mg, tt = mh - ma, mh + ma
    if w < 1: mg, tt = w * mg + (1 - w) * margen_mercado(L), w * tt + (1 - w) * L["total"]
    ph, pa = max(7, (tt + mg) / 2), max(7, (tt - mg) / 2)
    m["sim"] = dict(l="nfl", ph=r3(ph), pa=r3(pa), km=nfl.MARGEN, eq=[]); sh, sa, th, ta, dh, da, ot = nfl.simular(rng, N, ph, pa); dif = sh - sa; tot = sh + sa
    c = []; m["jug"] = []; m["yardas"] = []
    lig = uso[(uso.position == "QB") & (uso.att > 15)].ypa.mean(); todos = np.maximum(th + ta + dh + da, 1)
    for k, td, sg, riv in (("local", th, 1, "visita"), ("visita", ta, -1, "local")):
        a = lados[k]["a"]; qb = lados[k]["qb"]; T, V = ab[k], ab[riv]; md = np.clip(sg * dif, -21, 21)
        att = rng.poisson(.75 * A.attempts[T] * np.exp(-.006 * md) + .25 * DEF.attempts[V]); car = rng.poisson((.75 * A.carries[T] + .25 * DEF.carries[V]) * np.exp(.010 * md))
        tg = nfl.repartir(rng, np.rint(att * .95), np.r_[a.st, .03], 12); cc = nfl.repartir(rng, car, np.r_[a.sc, .015], 12); fq = (a.ypa[qb] / lig) ** .5 * DEF.fy[V]
        clima = rng.normal(1, .10, N); yq = np.zeros(N, np.float32); fac = {}; filas = []; Z = {}; cq = np.zeros(N, np.int32); PJ = []; anc = lambda L, arr: float(np.clip((L / max(np.median(arr), 1)) ** .8, .6, 1.6)) if L else 1.; ys = np.zeros(N, np.float32)
        for j, (q, z) in enumerate(a.iterrows()):
            rec = rng.binomial(tg[:, j], min(z.cr, .95)); y = rng.gamma(np.maximum(1.3 * rec, 1e-6), z.ypr * fq / 1.3).astype(np.float32) * clima; y[rec == 0] = 0; yq += y; cq += rec
            x = rng.normal(cc[:, j] * z.ypc * DEF.fr[V], 5.6 * np.sqrt(cc[:, j])).astype(np.float32); f = []
            for nom, arr, LL in (("recepción", y, LC), ("carrera", x, LR)):
                if LL.get(q): 
                    med = max(np.median(arr), 1); s = float(np.clip((LL[q] / med) ** .8, .5, 2)); f.append(s); filas.append((q, nom, arr * s, LL[q]))
            fac[q] = float(np.mean(f)) if f else 1.
            s1, s2 = (float(np.clip((LL[q] / max(np.median(arr), 1)) ** .8, .5, 2)) if LL.get(q) else 1. for arr, LL in ((y, LC), (x, LR))); s3, s4 = anc(LCO.get(q), rec), anc(LCA.get(q), cc[:, j])
            Z[q] = dict(yr=y * s1, yc=x * s2, re=entero(rng, rec, s3), ca=entero(rng, cc[:, j], s4)); Z[q]["yrc"] = Z[q]["yr"] + Z[q]["yc"]
            PJ.append(dict(id=q, st=r3(z.st), sc=r3(z.sc), cr=r3(min(z.cr, .95)), ypr=r3(z.ypr * fq), ypc=r3(z.ypc * DEF.fr[V]), s=[r3(v) for v in (s1, s2, s3, s4)], u=r3(tg[:, j].mean() + cc[:, j].mean())))
        y = yq + rng.gamma(1.2, 6, N)
        sq = float(np.clip((LP[qb] / np.median(y)) ** .8, .7, 1.4)) if LP.get(qb) else 1.
        if LP.get(qb): y = y * sq; filas.append((qb, "pase", y, LP[qb]))
        ff = a.index.map(fac).values; ptd = float(np.clip(A.ptd[T], .35, .8))
        tp = rng.binomial(td, np.clip(rng.normal(ptd, .06, N), .1, .95)); tr = td - tp
        wp, wr = (v.values * ff for v in nfl.reparto(a))
        X = nfl.repartir(rng, tp, np.r_[wp / wp.sum() * .97, .03], 9)[:, :-1] + nfl.repartir(rng, tr, np.r_[wr / wr.sum() * .97, .03], 9)[:, :-1]
        s5, s6 = anc(LCP.get(qb), cq), anc(LAT.get(qb), att); pi = float(np.clip(a.int[qb], .008, .045)); Z[qb] |= dict(yp=y, cp=entero(rng, cq, s5), at=entero(rng, att, s6), tp=tp, it=rng.binomial(att, pi)); Z[qb]["ypc"] = y + Z[qb]["yc"]
        for d_, p1, p2 in zip(PJ, wp / wp.sum(), wr / wr.sum()): d_["wp"], d_["wr"] = r3(p1), r3(p2)
        m["sim"]["eq"].append(dict(at=[r3(.75 * A.attempts[T] + .25 * DEF.attempts[V])], ca=[r3(.75 * A.carries[T] + .25 * DEF.carries[V])], ptd=r3(ptd), qb=qb, sq=r3(sq), s5=r3(s5), s6=r3(s6), it=r3(pi), j=PJ))
        for j, q in enumerate(a.index):
            pr = (X[:, j] > 0).mean(); z = a.loc[q]; Q = Z.pop(q); Q["td"] = X[:, j]; n_ = a.player_display_name[q]; ex = {}
            ex["lr"] = lambda L_, re_=Q["re"], mu=z.ypr * fq * PJ[j]["s"][0]: mercados.larga(rng, re_, mu, 1.3, L_)
            ex["lc"] = lambda L_, ca_=Q["ca"], mu=z.ypc * DEF.fr[V]: mercados.larga(rng, ca_, mu, 0, L_, 5.6)
            if q == qb: ex["lp"] = lambda L_, cp_=Q["cp"], mu=float((a.ypr * a.st).sum() / max(a.st.sum(), .1)) * fq: mercados.larga(rng, cp_, mu, 1.3, L_)
            for b_ in mercados.jugador_nfl(P, KM, esp.get(q), q, n_, historial.clave, Q, rng, ex): b_["uso"] = round(PJ[j]["u"], 1); c.append(b_)
            if pr > .04 or q == qb: m["jug"].append(dict(id=q, n=a.player_display_name[q], pos=a.position[q], eq=m[k]["abr"], p=r3(pr), p2=r3((X[:, j] > 1).mean()), primero=r3((X[:, j] / todos).mean()), duda=les.get(q)))
        for q, nom, arr, ln in filas:
            po = (arr > ln).mean(); n = a.player_display_name[q]
            m["yardas"].append(dict(id=q, n=n, eq=m[k]["abr"], tipo=nom, linea=ln, media=round(float(arr.mean()), 1), over=r3(po)))
        m[k]["ptspase"] = dict(tdpase2=r3((tp >= 2).mean()), tdpase1=r3((tp >= 1).mean())); m[k]["yardas_qb"] = round(float(y.mean()))
    pe = (dif == 0).mean(); H, V = m["local"]["corto"], m["visita"]["corto"]
    m["prob"] = [r3((dif > 0).mean()), r3(pe), r3((dif < 0).mean())]; m["esperado"] = [round(float(sh.mean()), 1), round(float(sa.mean()), 1)]
    np2 = lambda b: b.mean() / max(1 - pe, .5)
    q1 = sinm(L and L["h"], L and L["a"]); c += [apuesta("Ganador", f"Ganan los {H}", np2(dif > 0), ["dif", ">", 0, None], L and L["h"], q1[0]), apuesta("Ganador", f"Ganan los {V}", np2(dif < 0), ["dif", "<", 0, None], L and L["a"], q1[1])]
    if L and L["spread"] is not None:
        s, t = L["spread"], L["total"]; fm = lambda v: f"{v:+g}".replace(".", ","); em, et = (dif == -s).mean(), (tot == t).mean()
        c += [apuesta("Hándicap", f"{H} {fm(s)}", (dif > -s).mean() / (1 - em), ["dif", ">", -s, None], L["sh"], sinm(L["sh"], L["sa"])[0]), apuesta("Hándicap", f"{V} {fm(-s)}", (dif < -s).mean() / (1 - em), ["dif", "<", -s, None], L["sa"], sinm(L["sh"], L["sa"])[1]),
              apuesta("Total", f"Más de {str(t).replace('.', ',')} puntos", (tot > t).mean() / (1 - et), ["tot", ">", t, None], L["over"], sinm(L["over"], L["under"])[0]), apuesta("Total", f"Menos de {str(t).replace('.', ',')} puntos", (tot < t).mean() / (1 - et), ["tot", "<", t, None], L["under"], sinm(L["over"], L["under"])[1])]
    c += mercados.equipo_nfl(P, L, H, V, m["local"]["espn"], sh, sa, th, ta, dh, da, ot, rng) + mercados.defensas_nfl(P, DD, pl["espn"], pl["nombre"], m["sim"].setdefault("def", {}), rng)
    mercados.contrasta(c, mercados.referencia(leer_k(D), "nfl", m), "nfl"); cod = pd.Series(sh * 100 + sa).value_counts(); m["marcadores"] = [[int(x // 100), int(x % 100), r3(v / N)] for x, v in cod.head(5).items()]
    bins = np.arange(-31.5, 32, 3); h, _ = np.histogram(np.clip(dif, -31, 31), bins); m["hist"] = [[int(bins[j] + 1.5), r3(v / N)] for j, v in enumerate(h)]
    m["jug"].sort(key=lambda x: -x["p"]); m["linea"] = L; vol = {(v[0], v[1], historial.clave(v[2])): v[5] for v in KM}
    for a_ in c:
        if a_.pop("bolsa", 0): a_["vol"] = vol.get((a_["k"][0], a_["k"][2], historial.clave(a_["jugador"])))
    dud = {a_["jugador"] for a_ in c if a_["jugador"] and les.get(a_["k"][3]) == "Questionable"}; return fin(m, c, N, E, dud)


# ---------------------------------------------------------------- Premier
def partido_epl(i, D, N, K):
    d, R, RC, RT, fpl, H, fecha, aj, base, E = K; S = leer(D, i, "sum"); m = cabecera(D, i, S); L = linea(S); P = props(D, i); rng = np.random.default_rng(zlib.crc32(i.encode()))
    a, b = (FD.get(m[k]["nombre"], m[k]["nombre"]) for k in ("local", "visita")); lh, la = premier.medias(R, a, b); m["modelo_puro"] = [r3(lh), r3(la)]
    if L and L["x"]:
        p3 = premier.desmargen([L["h"], L["x"], L["a"]]); po = premier.desmargen([L["over"], L["under"]])[0]; kh, ka = premier.del_mercado(p3, po, L["total"]); w = premier.PESO_MODELO
        lh, la = np.exp(w * np.log(lh) + (1 - w) * np.log(kh)), np.exp(w * np.log(la) + (1 - w) * np.log(ka)); m["mercado"] = [r3(v) for v in p3]
    m["sim"] = dict(l="epl", lh=r3(lh), la=r3(la), eq=[]); M = premier.matriz(lh, la); s = rng.choice(M.size, N, p=M.ravel()); gh, ga = s // M.shape[1], s % M.shape[1]; tot = gh + ga
    m["prob"] = [r3((gh > ga).mean()), r3((gh == ga).mean()), r3((gh < ga).mean())]; m["esperado"] = [round(float(gh.mean()), 2), round(float(ga.mean()), 2)]
    idf = {t["name"]: t["id"] for t in fpl["teams"]}; ali = {"Man United": "Man Utd", "Tottenham": "Spurs"}; idf |= {v["name"].replace(" City", "").replace(" Town", ""): v["id"] for v in fpl["teams"] if v["name"] != "Man City"}
    nom = {}; onces = {r["team"]["displayName"]: r.get("roster", []) for r in S.get("rosters", [])}; m["jug"] = []; m["bajas"] = {}; m["once"] = {}; c = []
    prec = lambda t: {r.atleta: r.cuota for r in P[P.tipo == t].itertuples() if r.cuota}
    PG, PT = prec("Anytime Goalscorer"), prec("To Receive a Card")
    for k, go, fdn in (("local", gh, a), ("visita", ga, b)):
        eid = idf.get(ali.get(fdn, fdn)); ro = onces.get(m[k]["nombre"], []); on = {p["athlete"]["displayName"]: p["starter"] for p in ro}
        j, sin = premier.jugadores(fpl, H, eid, on, fecha, aj.get("titular", {})); m["once"][k] = bool(on); cu = {}
        for pid, nm in ([(str(p["athlete"]["id"]), p["athlete"]["displayName"]) for p in ro] or list(leer(D, i, "plantilla").items())):
            q = premier.norm(nm)
            for z in j.itertuples():
                if z.completo == q or q in z.completo or z.completo in q or (ro and z.corto.split(".")[-1].strip() == q.split()[-1]): cu.setdefault(z.id, pid); break
        lam = go.mean(); wg = j.wg / j.wg.sum() * .97
        for n, z in j.iterrows():       # ancla suave al precio de goleador cuando existe
            o = PG.get(cu.get(z.id)); 
            if o: wg[n] *= np.clip((-np.log(1 - min(.9, .87 / o)) / lam / wg[n]) ** .5, .6, 1.6)
        wg = wg / wg.sum() * .97; X = nfl.repartir(rng, go, np.r_[wg, .03], 40)[:, :-1]
        as_ = nfl.repartir(rng, rng.binomial(go, .74), np.r_[j.wa / j.wa.sum() * .98, .02], 40)[:, :-1]
        PJ = []; m["sim"]["eq"].append(dict(j=PJ))
        for n, z in enumerate(j.itertuples()):
            p = (X[:, n] > 0).mean(); o = PG.get(cu.get(z.id))
            if p > .03: m["jug"].append(dict(id=int(z.id), n=z.nombre, pos=["", "POR", "DEF", "MED", "DEL"][z.pos], eq=m[k]["abr"], p=r3(p), p2=r3((X[:, n] > 1).mean()), asist=r3((as_[:, n] > 0).mean()), tarjeta=r3(1 - np.exp(-z.ry * z.min / 90)), titular=r3(z.tit), cuota=o, pen=z.pen == 1))
            if z.pos == 1 or p < .02: continue
            J_, pt = f"f{z.id}", 1 - np.exp(-z.ry * z.min / 90); PJ.append(dict(id=J_, w=r3(wg.iloc[n]), a=r3(j.wa.iloc[n] / j.wa.sum() * .98), t=r3(z.ry * z.min / 90)))
            def ju(tipo, tx, pp, k_, dk, L_=None):
                o_ = next((r.cuota for r in P[(P.tipo == dk) & (P.atleta == cu.get(z.id))].itertuples() if r.cuota and (L_ is None or r.linea == L_)), None); c.append(apuesta(tipo, tx, pp, [*k_, J_], o_, mercados.sinmargen(o_, 1.1) if o_ else None, z.nombre))
            ju("Goleador", f"{z.nombre} marca", p, ["td", ">", .5], "Anytime Goalscorer"); ju("Goleador", f"{z.nombre} marca 2 o más", (X[:, n] > 1).mean(), ["td", ">", 1.5], "To Score 2+ Goals"); ju("Asistencias", f"{z.nombre} da una asistencia", (as_[:, n] > 0).mean(), ["asi", ">", .5], "Assists Milestones", 1)
            if pt > .04: ju("Tarjetas", f"{z.nombre} ve una tarjeta", pt, ["tar", ">", .5], "To Receive a Card")
        ba = [p for p in fpl["elements"] if p["team"] == eid and p["status"] in ("i", "s", "d") and not str(p["news_added"] or "").startswith(str(fecha))]
        es = {p["athlete"]["displayName"] for p in ro}; tr = {"i": "Lesión", "s": "Sanción", "d": "Duda"}
        m["bajas"][k] = [dict(n=p["web_name"], e=tr[p["status"]], d=p["news"]) for p in ba if not any(premier.norm(p["second_name"]) in premier.norm(x) for x in es)]
    # corners y tarjetas (sobredispersion binomial negativa)
    for et, RR, key, lins in (("córners", RC, "corners", (7.5, 8.5, 9.5, 10.5)), ("tarjetas amarillas", RT, "tarjetas", (2.5, 3.5, 4.5))):
        x, y = premier.medias(RR, a, b); mu = x + y; ph = base[key]; r = mu / max(ph - 1, .05); T = rng.negative_binomial(r, r / (r + mu), N)
        m[key] = dict(media=round(mu, 1), over=[[l, r3((T > l).mean())] for l in lins]); m["sim"][key] = [r3(mu), r3(r)]
        if key == "corners": CO = T
        else:
            for l, q in m[key]["over"]: c += [apuesta("Tarjetas", f"{t_} de {str(l).replace('.', ',')} {et}", p_, [key, o_, l, None]) for t_, o_, p_ in (("Más", ">", q), ("Menos", "<", 1 - q))]
    HN, VN = m["local"]["corto"], m["visita"]["corto"]; pr = m["prob"]; am = ((gh > 0) & (ga > 0)).mean(); Q = P[(P.tipo == "Both Teams To Score") & P.cuota.notna()].cuota.tolist(); oy = on_ = None
    if len(Q) == 2: oy, on_ = Q      # el proveedor publica primero el 'si'
    q1 = m.get("mercado") or [None] * 3; qa = sinm(oy, on_); D2 = {("h" if r.equipo == m["local"]["espn"] else "a" if r.equipo else "x"): r.cuota for r in P[P.tipo == "Double Chance"].itertuples()}; s2 = lambda a_, b_: a_ + b_ if a_ else None
    c += [apuesta("Ganador", f"Gana {HN}", pr[0], ["dif", ">", 0, "3"], L and L["h"], q1[0]), apuesta("Ganador", f"Gana {VN}", pr[2], ["dif", "<", 0, "3"], L and L["a"], q1[2]), apuesta("Empate", "Empate", pr[1], ["dif", "=", 0, None], L and L["x"], q1[1]),
          apuesta("Doble oportunidad", f"{HN} o empate", pr[0] + pr[1], ["dif", ">", -.5, None], D2.get("h"), s2(q1[0], q1[1])), apuesta("Doble oportunidad", f"{VN} o empate", pr[2] + pr[1], ["dif", "<", .5, None], D2.get("a"), s2(q1[2], q1[1])), apuesta("Ambos marcan", "Marcan los dos equipos", am, ["ambos", "=", 1, None], oy, qa[0]), apuesta("Ambos marcan", "Alguno se queda sin marcar", 1 - am, ["ambos", "=", 0, None], on_, qa[1])]
    c += mercados.equipo_epl(P, HN, VN, m["local"]["espn"], gh, ga, rng, CO, None) + mercados.solo_precio(P, leer(D, i, "plantilla") or {str(p["athlete"]["id"]): p["athlete"]["displayName"] for x in onces.values() for p in x})
    m["goles"] = []
    qg = sinm(L and L["over"], L and L["under"])
    for l in (.5, 1.5, 2.5, 3.5, 4.5):
        q = (tot > l).mean(); m["goles"].append([l, r3(q)]); u = L and L["total"] == l; T = str(l).replace(".", ",")
        c += [apuesta("Goles", f"Más de {T} goles", q, ["tot", ">", l, None], L["over"] if u else None, qg[0] if u else None), apuesta("Goles", f"Menos de {T} goles", 1 - q, ["tot", "<", l, None], L["under"] if u else None, qg[1] if u else None)]
    mercados.contrasta(c, mercados.referencia(leer_k(D), "epl", m, (a, b)), "epl"); m["ambos"] = r3(am); cod = pd.Series(gh * 100 + ga).value_counts(); m["marcadores"] = [[int(x // 100), int(x % 100), r3(v / N)] for x, v in cod.head(5).items()]
    m["rejilla"] = [[r3(((gh == x) & (ga == y)).mean()) for y in range(6)] for x in range(6)]
    m["jug"].sort(key=lambda x: -x["p"]); m["linea"] = L; return fin(m, c, N, E, {p["web_name"] for p in fpl["elements"] if p["status"] == "d"})


def fin(m, c, N, E, dudas):
    for a in c: cerebro.valorar(a, E, dudas)
    G = {a["k"][1]: a["pa"] for a in c if a["tipo"] in ("Ganador", "Empate")}; pe = G.get("=", m["prob"][1]); s = G[">"] + G["<"]; m["prob"] = [r3(G[">"] / s * (1 - pe)), r3(pe), r3(G["<"] / s * (1 - pe))]      # la cabecera dice lo mismo que la apuesta
    m["n"] = N; m["apuestas"] = sorted(c, key=lambda x: (x["tipo"], -x["pa"])); pk = cerebro.elegir(c) or [min(c, key=lambda x: abs(x["pa"] - .65))]
    m["picks"] = [a["texto"] for a in pk]; m["principal"] = pk[0]; m["seleccion"] = pk; P = {id(a): i for i, a in enumerate(m["apuestas"])}; m["orden"] = [P[id(a)] for a in cerebro.ordenar(c)][:80]; return m


def cambios(out):
    """Compara las bajas con las de la ultima vez y apunta lo que ha cambiado."""
    F = RAIZ / "datos" / "bajas.json"; A = json.loads(F.read_text(encoding="utf-8")) if F.exists() else {}
    for m in out["nfl"] + out["epl"]:
        m["cambios"] = []
        for k in ("local", "visita"):
            t = m[k]["nombre"]; n = {b["n"]: b["e"] for b in m["bajas"].get(k, [])}; v = A.get(t)
            if v is not None: m["cambios"] += [dict(eq=m[k]["corto"], n=x, a=v.get(x), b=n.get(x)) for x in sorted(set(n) | set(v)) if n.get(x) != v.get(x)]
            A[t] = n
    F.write_text(json.dumps(A, ensure_ascii=False), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(description=__doc__); ap.add_argument("--fecha", default=str(dt.date.today())); ap.add_argument("--n", type=int, default=200000)
    for f in ("--sin-historico", "--sin-descarga", "--validar"): ap.add_argument(f, action="store_true")
    o = ap.parse_args(); fecha = dt.date.fromisoformat(o.fecha); D = RAIZ / "datos" / str(fecha)
    if o.n < 200000: ap.error("el minimo son 200000 simulaciones")
    libre = shutil.disk_usage(RAIZ).free // 2**20
    if libre < MIN_MB: raise SystemExit(f"DISCO LLENO: quedan {libre} MB libres y hacen falta {MIN_MB}. No se ha modificado nada.")
    if not o.sin_descarga:
        print("Descargando datos...")
        if not o.sin_historico: datos.historico(fecha)
        datos.dia(fecha)
    idx = json.loads((D / "indice.json").read_text()); aj = json.loads((RAIZ / "ajustes.json").read_text(encoding="utf-8-sig")).get(str(fecha), {})
    out = dict(fecha=str(fecha), generado=dt.datetime.now(dt.timezone.utc).isoformat(timespec="minutes"), n=o.n, nfl=[], epl=[]); hoy = pd.Timestamp(fecha); fv = HIST / "validacion.json"
    historial.resolver(); E = cerebro.aprender(historial.cargar()); g, pw = nfl.cargar(); d = premier.cargar()
    if o.validar or not fv.exists():
        print("Validando con partidos pasados..."); fv.write_text(json.dumps(dict(nfl=nfl.validar(g, pw, int(pw.season.max())), epl=premier.validar(d) | afinar.valida_gol())))
    out["validacion"] = json.loads(fv.read_text())
    if idx["nfl"]:
        x = g[(g.gameday >= hoy - pd.Timedelta(days=2)) & (g.gameday <= hoy + pd.Timedelta(days=2))]; t0 = int(x.season.max() * 100 + x.week.min()); A, DEF = nfl.equipo_pw(pw, t0)
        pl = pd.read_csv(HIST / "players.csv", low_memory=False); e = pl[pl.espn_id.notna() & pl.gsis_id.notna()]
        pp = dict(espn={str(int(float(k))): v for k, v in zip(e.espn_id, e.gsis_id)}, nombre=dict(zip(pl.gsis_id, pl.display_name))); ro = pd.read_csv(HIST / "roster.csv", low_memory=False)
        K = (g, pw, nfl.ratings(g, hoy), nfl.uso(pw, t0), A, DEF, pp, dict(zip(ro.gsis_id, ro.team)), t0, nfl.defensores(), json.loads((D / "kalshi.json").read_text(encoding="utf-8")) if (D / "kalshi.json").exists() else {}, E)
        K_NFL = K
        with ThreadPoolExecutor(4) as ex: out["nfl"] = list(ex.map(lambda i: partido_nfl(i, D, o.n, K), idx["nfl"]))
    if idx["epl"]:
        fpl = json.loads((HIST / "fpl.json").read_text(encoding="utf-8")); H = json.loads((D / "fpl_hist.json").read_text()); z = d[(d["div"] == "e0") & (d.Date < hoy)]; f = lambda a, b: float((z[a] + z[b]).var() / (z[a] + z[b]).mean())
        K = (d, premier.ajustar(d, hoy, "mH", "mA"), premier.ajustar(d, hoy, "HC", "AC", 25), premier.ajustar(d, hoy, "HY", "AY", 40), fpl, H, fecha, aj, dict(corners=max(1.02, f("HC", "AC") * .97), tarjetas=max(1.02, f("HY", "AY") * .97)), E)
        with ThreadPoolExecutor(4) as ex: out["epl"] = list(ex.map(lambda i: partido_epl(i, D, o.n, K), idx["epl"]))
    J, EQ = fichas.nfl_fichas(pw, g, out["nfl"], fecha) if out["nfl"] else ({}, {})
    if out["epl"]: j, e, out["alias"] = fichas.epl_fichas(d, H, fpl, out["epl"], fecha, FD); J |= j; EQ |= e
    out["jugadores"], out["equipos"] = J, EQ; pis = cazador.pistas(idx["nfl"]); cambios(out)
    for m in out["nfl"]: m["pistas"] = sorted(pis.get(m["id"], []), key=lambda x: -x["n"])[:3]
    if out["nfl"]:
        for i in {a["k"][3] for m in out["nfl"] for a in m["apuestas"] if a["tipo"] in ("Defensas", "Pateadores")}:
            if i in K_NFL[9]: J.setdefault(i, dict(log=[], ant=None))["def"] = K_NFL[9][i]["log"]
    tb = HIST / "deportes_tabla.json"; tb = json.loads(tb.read_text(encoding="utf-8")) if tb.exists() else []; ahora = pd.Timestamp.now("UTC")
    try: cand = [] if o.sin_descarga else deportes.candidatos(fecha)
    except Exception as x: cand = []; print("   Otros deportes sin datos:", x)
    out["dia"] = cerebro.del_dia([(m, l, a) for l in ("nfl", "epl") for m in out[l] if m["estado"] == "pre" and pd.Timestamp(m["hora"]) > ahora for a in m["apuestas"]]); out["otros"] = cerebro.otros(cand, tb); out["deportes"] = tb
    out["cazador"] = [json.loads((HIST / f"cazador_{l}.json").read_text(encoding="utf-8")) for l in ("nfl", "epl") if (HIST / f"cazador_{l}.json").exists()]; out["trampas"] = cerebro.TR
    try: out["auditoria"] = auditoria.revisar(fecha)
    except Exception as x: print("   Auditoria incompleta:", x); out["auditoria"] = json.loads(auditoria.F.read_text(encoding="utf-8")) if auditoria.F.exists() else None
    for m in out["nfl"] + out["epl"]: m["notas"] = aj.get("notas", {}).get(m["id"], [])
    (D / "resultado.json").write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    for m in out["nfl"] + out["epl"]:
        q = m["principal"]; print(f"{m['visita']['abr']:>4} @ {m['local']['abr']:<4} {m['prob']} {m['esperado']} linea {m['linea'] and (m['linea']['spread'], m['linea']['total'], m['linea']['h'], m['linea']['a'])} | {q['texto']} {q['pa']:.1%} | {len(m['apuestas'])} apuestas")
    historial.registrar(out)
    try:
        import web; web.crear(out)
    except ImportError: pass


if __name__ == "__main__": main()
