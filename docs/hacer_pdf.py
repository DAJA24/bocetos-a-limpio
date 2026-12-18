# -*- coding: utf-8 -*-
"""Pasa los tres documentos de Markdown a PDF (con Chrome sin ventana).
Uso:  python docs/hacer_pdf.py      (necesita: pip install markdown, y google-chrome)"""
import os
import shutil
import subprocess
import tempfile

import markdown

AQUI = os.path.dirname(os.path.abspath(__file__))
DOCUMENTOS = {"informe.md": "Alarcon_Daniel_FinEvalIA.pdf", "decisiones.md": "decisiones.pdf", "medicion.md": "medicion.pdf"}
AUTOR = ('<p class="autor">Daniel Alarcón · Modelos de IA y Sistemas de Aprendizaje Automático · '
         "Trabajo final de la 1.ª evaluación</p>")
CSS = """
@page { size: A4; margin: 18mm 16mm; }
body { font: 10.5pt/1.55 "Noto Sans", "DejaVu Sans", sans-serif; color: #1f2933; }
h1 { font-size: 21pt; line-height: 1.2; margin: 0 0 4pt; }
.autor { color: #6b7780; margin-top: 0; padding-bottom: 12pt; border-bottom: 1px solid #d9dee3; }
h2 { font-size: 14pt; color: #1a5fa8; margin: 20pt 0 6pt; break-after: avoid; }
h3 { font-size: 11.5pt; margin: 14pt 0 4pt; break-after: avoid; }
table { border-collapse: collapse; width: 100%; margin: 8pt 0; font-size: 9pt; }
th, td { border: 1px solid #d9dee3; padding: 4pt 6pt; text-align: left; vertical-align: top; }
th { background: #f3f5f7; }
tr { break-inside: avoid; }
code { font: 9pt "DejaVu Sans Mono", monospace; background: #f0f2f4; padding: 1pt 3pt; border-radius: 3px; }
pre { background: #f0f2f4; padding: 8pt; border-radius: 4px; font-size: 8.5pt; white-space: pre-wrap; }
pre code { background: none; padding: 0; }
img { max-width: 100%; display: block; margin: 8pt auto; }
"""


def main():
    chrome = shutil.which("google-chrome") or shutil.which("chromium") or shutil.which("chromium-browser")
    if not chrome:
        raise SystemExit("Hace falta Chrome o Chromium para sacar el PDF")
    for md, pdf in DOCUMENTOS.items():
        with open(os.path.join(AQUI, md), encoding="utf-8") as f:
            cuerpo = markdown.markdown(f.read(), extensions=["tables", "fenced_code", "sane_lists"])
        cuerpo = cuerpo.replace("</h1>", "</h1>\n" + AUTOR, 1)
        html = (f'<!doctype html><html lang="es"><meta charset="utf-8"><title>{pdf[:-4]}</title>'
                f"<style>{CSS}</style><body>{cuerpo}</body></html>")
        # el HTML va en docs/ para que las imágenes (rutas relativas) se encuentren
        with tempfile.NamedTemporaryFile("w", suffix=".html", dir=AQUI, delete=False, encoding="utf-8") as tmp:
            tmp.write(html)
        try:
            subprocess.run([chrome, "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                            f"--print-to-pdf={os.path.join(AQUI, pdf)}", "file://" + tmp.name],
                           check=True, capture_output=True, timeout=120)
        finally:
            os.unlink(tmp.name)
        print("->", pdf)


if __name__ == "__main__":
    main()
