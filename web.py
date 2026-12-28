"""Genera web/index.html a partir del resultado de la simulacion."""
import json
from datos import RAIZ


CASAS = [None, "DraftKings", "Kalshi"]


def compacta(out):
    """La web lleva miles de apuestas: cada una va como lista corta en vez de como diccionario."""
    out = {**out}; TT, TX, NOM = [], list(cerebro_tr()), {}
    for l in ("nfl", "epl"):
        L = []
        for m in out[l]:
            B = []
            for a in m["apuestas"]:
                if a["tipo"] not in TT: TT.append(a["tipo"])
                k = a["k"]
                if a["jugador"]: NOM[k[3]] = a["jugador"]
                b = [TT.index(a["tipo"]), a["texto"], round(a["p"], 3), round(a["pa"], 3), k[0], k[1], k[2], k[3] or 0, a["cuota"] or 0, round(a["pm"], 3) if a["pm"] else 0, CASAS.index(a["casa"]), "".join(chr(97 + TX.index(x)) for x in a["tr"]), 1 if a.get("solo") else 0, 0 if a.get("dk") else 1]
                while b[-1] in (0, ""): b.pop()
                B.append(b)
            L.append({**{k: v for k, v in m.items() if k not in ("seleccion", "apuestas", "yardas", "notas") or (k == "notas" and v)}, "ap": B})
        out[l] = L
    out["tt"], out["trk"], out["nom"] = TT, TX, NOM; return out


def cerebro_tr():
    import cerebro
    return cerebro.TR


def crear(out):
    import historial
    out["historial"] = h = historial.resumen()
    for m in out["nfl"] + out["epl"]:      # resultados finales y acierto del pronostico
        if m["id"] in h["marcadores"]: m["estado"] = "post"; m["marcador"] = dict(zip(("home", "away"), h["marcadores"][m["id"]]))
        for x in h["principales"]:
            if x["id"] == m["id"] and x["texto"] == m["principal"]["texto"]: m["principal"]["r"] = x["r"]
    import cerebro
    out["aprendizaje"] = cerebro.aprender(historial.cargar()); out = compacta(out)
    t = (RAIZ / "plantilla.html").read_text(encoding="utf-8-sig")
    d = json.dumps(out, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c")
    (RAIZ / "web").mkdir(exist_ok=True); f = RAIZ / "web" / "index.html"
    f.write_text(t.replace("__DATOS__", d), encoding="utf-8"); (RAIZ / "web" / "version.json").write_text(json.dumps(dict(generado=out["generado"]))); print("Web:", f)


if __name__ == "__main__":
    import sys
    crear(json.loads((RAIZ / "datos" / sys.argv[1] / "resultado.json").read_text(encoding="utf-8")))
