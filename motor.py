"""Motor de la nube: recupera lo aprendido, simula y deja la web lista. Lo ejecuta GitHub varias veces al dia."""
import datetime as dt, shutil, subprocess, sys
from pathlib import Path

R = Path(__file__).parent; D = R / "datos"; H = D / "historico"
ESTADO = ("epl_jug.json", "cazador_epl.json", "cazador_nfl.json", "deportes.json", "deportes_tabla.json", "validacion.json")


def copiar(a, b):
    for f in list(a.glob("*.json")) + [a / "historico" / n for n in ESTADO]:
        if f.exists(): z = b / f.relative_to(a); z.parent.mkdir(parents=True, exist_ok=True); shutil.copy2(f, z)


def correr(*a, oblig=False):
    print("==>", *a, flush=True); c = subprocess.run([sys.executable, "-W", "ignore", *a], cwd=R).returncode
    if c and oblig: sys.exit(f"Ha fallado {' '.join(a)} (codigo {c}): la app se queda con los datos anteriores.")
    return c


def main():
    e = R / "estado"; copiar(e if (e / "historial.json").exists() else R / "semilla", D); hoy = dt.date.today()
    j = R / "semilla" / "historico" / "epl_jug.json"
    if j.exists() and not (H / j.name).exists(): H.mkdir(parents=True, exist_ok=True); shutil.copy2(j, H / j.name)      # tiros y faltas por jugador: se completa solo
    v = R / "web" / "index.html"; v.unlink(missing_ok=True)
    if correr("simular.py"): correr("simular.py", "--sin-historico", oblig=True)
    z = D / "estudios.json"
    if hoy.weekday() == 0 and not (z.exists() and str(hoy) in z.read_text()):      # los lunes, una sola vez, los estudios largos
        z.write_text(f'{{"fecha":"{hoy}"}}')
        for a in (("cazador.py", "nfl"), ("cazador.py", "epl"), ("deportes.py", "estudio")): correr(*a)
        correr("simular.py", "--sin-historico", oblig=True)
    if not v.read_text(encoding="utf-8").rstrip().endswith("</html>") or f'"fecha":"{hoy}"' not in v.read_text(encoding="utf-8"): sys.exit("La web no ha salido completa: no se actualiza.")
    for x in sorted(D.glob("20*"))[:-4]: shutil.rmtree(x)      # solo en la nube: quedan los ultimos cuatro dias
    shutil.rmtree(e, ignore_errors=True); copiar(D, e); print("Listo")


if __name__ == "__main__": main()