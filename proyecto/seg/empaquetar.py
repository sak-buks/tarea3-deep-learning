"""Último paso de la cola: regenera resumen.csv y comprime proyecto/outputs/seg/ (sin las carpetas de prueba)
en Tareas/3/salidas/outputs_seg.zip."""
from __future__ import annotations
import zipfile
import common as C


def main():
    C.summarize()
    dest = C.RAIZ / "salidas" / "outputs_seg.zip"; dest.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with zipfile.ZipFile(dest, "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(C.OUT.rglob("*")):
            rel = f.relative_to(C.OUT.parent)
            if f.is_file() and not any(p.startswith("_prueba_") for p in rel.parts) and f.suffix != ".db":
                z.write(f, rel.as_posix()); n += 1
        for extra in ("README.md", "cola_tareas.txt"):
            z.write(C.AQUI / extra, f"seg/_scripts/{extra}"); n += 1
        for f in sorted((C.AQUI / "logs").glob("*.log")):
            z.write(f, f"seg/_logs_cola/{f.name}"); n += 1
    print(f"{dest} ({n} archivos, {dest.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
