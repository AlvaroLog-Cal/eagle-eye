"""Descarga de datos publicos: historico (nflverse, football-data, FPL) y dia (ESPN: calendario, cuotas, lesiones, alineaciones)."""
import json, time, urllib.request, datetime as dt
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

RAIZ = Path(__file__).parent
HIST = RAIZ / "datos" / "historico"
SITE = "https://site.api.espn.com/apis/site/v2/sports/"
CORE = "https://sports.core.api.espn.com/v2/sports/"
LIGAS = {"nfl": ("football/nfl", "football/leagues/nfl"), "epl": ("soccer/eng.1", "soccer/leagues/eng.1")}


def bajar(url, intentos=4):
    for k in range(intentos):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            return urllib.request.urlopen(req, timeout=120).read()
        except Exception:
            if k == intentos - 1:
                raise
            time.sleep(2 * (k + 1))


def temporadas(fecha):
    a = fecha.year if fecha.month >= 8 else fecha.year - 1
    return a


def historico(fecha):
    HIST.mkdir(parents=True, exist_ok=True)
    a = temporadas(fecha)
    nv = "https://github.com/nflverse/nflverse-data/releases/download/"
    fd = "https://www.football-data.co.uk/mmz4281/"
    s = lambda y: f"{y % 100:02d}{(y + 1) % 100:02d}"
    urls = {"nfl_games.csv": "https://github.com/nflverse/nfldata/raw/master/data/games.csv",
            "players.csv": nv + "players/players.csv", "roster.csv": nv + f"rosters/roster_{a}.csv",
            "fpl.json": "https://fantasy.premierleague.com/api/bootstrap-static/"}
    for i, y in enumerate((a, a - 1)):
        urls[f"nfl_pw{i}.csv"] = nv + f"stats_player/stats_player_week_{y}.csv"
        urls[f"nfl_tm{i}.csv"] = nv + f"stats_team/stats_team_week_{y}.csv"
        urls[f"pbp{i}.csv.gz"] = nv + f"pbp/play_by_play_{y}.csv.gz"
    for i, y in enumerate((a, a - 1, a - 2)):
        urls[f"e0_{i}.csv"] = fd + s(y) + "/E0.csv"
    urls["e1_1.csv"] = fd + s(a - 1) + "/E1.csv"
    with ThreadPoolExecutor(5) as ex:      # primero todo en memoria: si algo falla, el historico anterior queda intacto
        d = list(ex.map(bajar, urls.values()))
    for n, b in zip(urls, d): (HIST / n).write_bytes(b)
    print("  ", len(d), "archivos de historico")


def calendario(liga, fecha):
    j = json.loads(bajar(f"{SITE}{LIGAS[liga][0]}/scoreboard?dates={fecha:%Y%m%d}"))
    return [e["id"] for e in j["events"]]


def props(liga, i):
    out, pg = [], 1
    while True:
        try:
            p = json.loads(bajar(f"{CORE}{LIGAS[liga][1]}/events/{i}/competitions/{i}/odds/100/propBets?limit=1000&page={pg}", 2))
        except Exception:
            return out
        out += p["items"]
        if pg >= p.get("pageCount", 1):
            return out
        pg += 1


def noticias(liga, equipo):
    """Titulares de los ultimos cinco dias de un equipo, en español, con su enlace."""
    try: A = json.loads(bajar(f"{SITE}{LIGAS[liga][0]}/news?limit=30&team={equipo}&lang=es&region=es", 2))["articles"]
    except Exception: return []
    lim = (dt.datetime.now(dt.timezone.utc) - dt.timedelta(days=5)).isoformat()
    return [dict(f=a["published"], t=a["headline"], d=(a.get("description") or "")[:220], u=((a.get("links") or {}).get("web") or {}).get("href")) for a in A if a["published"] > lim and a.get("type") != "Media"][:8]


def _empezados(d, ids, liga, E):
    """Partidos ya en juego: su precio en directo no sirve, se conserva el de antes de empezar."""
    import mercados; out = set()
    for i in ids:
        if json.loads((d / f"estado_{i}.json").read_text())["estado"] == "pre": continue
        T = {x["homeAway"]: x["team"] for x in json.loads((d / f"sum_{i}.json").read_text(encoding="utf-8"))["header"]["competitions"][0]["competitors"]}
        z = mercados.evento(E, liga, {k: dict(nombre=T[h]["displayName"], corto=T[h].get("shortDisplayName") or "", abr=T[h]["abbreviation"]) for k, h in (("local", "home"), ("visita", "away"))})
        if z: out.add(z[0])
    return out


def extra(fecha, d, idx):
    """Noticias de cada equipo, nombres de la plantilla (Premier) y precios de jugador de Kalshi (NFL)."""
    def uno(x):
        liga, i = x; S = json.loads((d / f"sum_{i}.json").read_text(encoding="utf-8")); T = {c["homeAway"]: c["team"]["id"] for c in S["header"]["competitions"][0]["competitors"]}
        (d / f"noticias_{i}.json").write_text(json.dumps({"local": noticias(liga, T["home"]), "visita": noticias(liga, T["away"])}, ensure_ascii=False), encoding="utf-8")
        if liga == "nfl":      # quien es el quarterback titular segun el cuadro del equipo
            q = {}
            for k, t in T.items():
                try: q["local" if k == "home" else "visita"] = next([str(a["id"]) for a in x["positions"]["qb"]["athletes"]] for x in json.loads(bajar(f"{SITE}{LIGAS[liga][0]}/teams/{t}/depthcharts", 2))["depthchart"] if "qb" in x["positions"])
                except Exception: pass
            if q: (d / f"qb_{i}.json").write_text(json.dumps(q), encoding="utf-8")
        if liga == "epl":
            n = {}
            for t in T.values():
                try: n |= {str(a["id"]): a["displayName"] for a in json.loads(bajar(f"{SITE}{LIGAS[liga][0]}/teams/{t}/roster", 2))["athletes"]}
                except Exception: pass
            (d / f"plantilla_{i}.json").write_text(json.dumps(n, ensure_ascii=False), encoding="utf-8")
    with ThreadPoolExecutor(5) as ex: list(ex.map(uno, [(l, i) for l in idx for i in idx[l]]))
    import mercados
    try:
        K = mercados.kalshi_equipos(fecha); f = d / "kalshi_eq.json"; A = json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}      # lo ya cerrado conserva su ultimo precio previo
        f.write_text(json.dumps({l: A.get(l, {}) | {e: v for e, v in K.get(l, {}).items() if e not in _empezados(d, idx[l], l, K.get(l, {}))} for l in LIGAS}, ensure_ascii=False), encoding="utf-8")
    except Exception as x: print("   Kalshi (equipos) no disponible:", x)
    if idx["nfl"]:
        try:
            K = mercados.kalshi(fecha); f = d / "kalshi.json"
            if K or not f.exists(): f.write_text(json.dumps((json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}) | K, ensure_ascii=False), encoding="utf-8")
        except Exception as x: print("   Kalshi no disponible:", x)


def dia(fecha):
    """Guarda una foto por partido. Si el partido ya empezo y hay foto previa, conserva las cuotas prepartido."""
    d = RAIZ / "datos" / f"{fecha}"
    d.mkdir(parents=True, exist_ok=True)
    idx = {}
    for liga in LIGAS:
        idx[liga] = calendario(liga, fecha)
        def uno(i):
            j = json.loads(bajar(f"{SITE}{LIGAS[liga][0]}/summary?event={i}"))
            f = d / f"sum_{i}.json"
            st = j["header"]["competitions"][0]["status"]["type"]
            if st["state"] == "pre" or not f.exists():
                f.write_text(json.dumps(j), encoding="utf-8")
                (d / f"props_{i}.json").write_text(json.dumps(props(liga, i)), encoding="utf-8")
            (d / f"estado_{i}.json").write_text(json.dumps(
                {"estado": st["state"], "marcador": {c["homeAway"]: c.get("score") for c in j["header"]["competitions"][0]["competitors"]}}))
            print("  ", liga, i, st["description"])
        with ThreadPoolExecutor(5) as ex: list(ex.map(uno, idx[liga]))
    (d / "indice.json").write_text(json.dumps(idx))
    extra(fecha, d, idx)
    if idx["epl"]:
        import propio; propio.baja_jugadores(fecha)
    # historial individual FPL de los equipos que juegan hoy
    fpl = json.loads((HIST / "fpl.json").read_text(encoding="utf-8"))
    fx = json.loads(bajar(f"https://fantasy.premierleague.com/api/fixtures/"))
    eq = {t for x in fx if (x["kickoff_time"] or "")[:10] == f"{fecha}" for t in (x["team_h"], x["team_a"])}
    ids = [p["id"] for p in fpl["elements"] if p["team"] in eq and p["status"] != "u"]
    with ThreadPoolExecutor(5) as ex:
        h = dict(zip(ids, ex.map(lambda k: json.loads(bajar(f"https://fantasy.premierleague.com/api/element-summary/{k}/")), ids)))
    (d / "fpl_hist.json").write_text(json.dumps(h))
    return idx
