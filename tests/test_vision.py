# -*- coding: utf-8 -*-
"""Pruebas de la comparación de dos lecturas (sin modelos ni red):  python -m unittest tests.test_vision"""
import unittest

import agente
import vision

A = """IGA: 4x40 A
DIF 2x40 A 30 mA
- 2x10 A Alumbrado escalera
- 2x16 A Enchufes
DIF 4x25 A 300 mA
- 4x16 A Grupo presión"""


def cuadro(texto):
    return agente.leer_boceto(texto)


class Comparar(unittest.TestCase):
    def test_si_coinciden_no_hay_dudas(self):
        texto, r = vision.comparar(cuadro(A), cuadro(A))
        self.assertEqual(texto, A)
        self.assertEqual((r["iguales"], r["datos"], r["notas"]), (8, 8, []))

    def test_sensibilidad_distinta_es_duda(self):
        texto, r = vision.comparar(cuadro(A), cuadro(A.replace("300 mA", "30 mA")))
        self.assertIn("DIF 4x25 A 300? mA", texto)
        self.assertEqual(r["iguales"], 7)
        dudas = agente.leer_boceto(texto)["dudas"]
        self.assertEqual(dudas, [{"campo": "ma", "dif": 1}])       # el agente la preguntará

    def test_calibre_distinto_es_duda_del_circuito(self):
        texto, _ = vision.comparar(cuadro(A), cuadro(A.replace("2x16 A Enchufes", "2x10 A Enchufes")))
        self.assertIn("- 2x16? A Enchufes", texto)
        self.assertEqual(agente.leer_boceto(texto)["dudas"], [{"campo": "calibre", "dif": 0, "circ": 1}])

    def test_circuito_que_solo_ve_uno(self):
        texto, r = vision.comparar(cuadro(A), cuadro(A.replace("- 2x16 A Enchufes\n", "")))
        self.assertIn("- 2x16? A Enchufes", texto)
        self.assertTrue(any("solo lo ve uno" in n for n in r["notas"]))

    def test_empareja_por_rotulo_aunque_cambie_el_orden(self):
        b = A.replace("- 2x10 A Alumbrado escalera\n- 2x16 A Enchufes", "- 2x16 A Enchufes\n- 2x10 A Alumbrado escalera")
        _, r = vision.comparar(cuadro(A), cuadro(b))
        self.assertEqual(r["iguales"], r["datos"])

    def test_diferenciales_en_otro_orden(self):
        b = "IGA: 4x40 A\nDIF 4x25 A 300 mA\n- 4x16 A Grupo presión\nDIF 2x40 A 30 mA\n- 2x10 A Alumbrado escalera\n- 2x16 A Enchufes"
        texto, r = vision.comparar(cuadro(A), cuadro(b))
        self.assertEqual(texto, A)
        self.assertEqual(r["iguales"], r["datos"])

    def test_si_los_dos_dudan_del_mismo_dato_sigue_siendo_duda(self):
        dudoso = A.replace("300 mA", "300? mA")
        texto, r = vision.comparar(cuadro(dudoso), cuadro(dudoso))
        self.assertIn("DIF 4x25 A 300? mA", texto)
        self.assertEqual(r["iguales"], 7)

    def test_si_solo_duda_uno_y_coinciden_es_firme(self):
        texto, _ = vision.comparar(cuadro(A.replace("300 mA", "300? mA")), cuadro(A))
        self.assertEqual(texto, A)

    def test_sensibilidad_de_relleno_en_los_dos_no_sale_firme(self):
        a = vision.limpiar("IGA: 4x40 A\nDIF 2x40 A\n- 2x10 A Alumbrado")
        texto, _ = vision.comparar(cuadro(a), cuadro(a))
        self.assertIn("DIF 2x40 A 30? mA", texto)

    def test_dos_circuitos_distintos_no_se_emparejan_por_posicion(self):
        texto, r = vision.comparar(cuadro("IGA: 4x40 A\nDIF 2x40 A 30 mA\n- 2x10 A Alumbrado"),
                                   cuadro("IGA: 4x40 A\nDIF 2x40 A 30 mA\n- 2x10 A Bomba"))
        self.assertIn("- 2x10? A Alumbrado", texto)
        self.assertIn("- 2x10? A Bomba", texto)

    def test_manda_el_local_en_calibres_pero_no_en_sensibilidades(self):
        b = A.replace("2x16 A Enchufes", "2x10 A Enchufes").replace("300 mA", "30 mA")
        texto, r = vision.comparar(cuadro(A), cuadro(b), manda_a=True)
        self.assertIn("- 2x16 A Enchufes", texto)              # calibre: vale el local
        self.assertIn("DIF 4x25 A 300? mA", texto)             # sensibilidad: sigue siendo duda
        self.assertTrue(any("me quedo con 2x16 A" in n for n in r["notas"]))

    def test_manda_el_local_solo_si_lo_ve_claro(self):
        texto, _ = vision.comparar(cuadro(A.replace("2x16 A Enchufes", "2x16? A Enchufes")),
                                   cuadro(A.replace("2x16 A Enchufes", "2x10 A Enchufes")), manda_a=True)
        self.assertIn("- 2x16? A Enchufes", texto)

    def test_manda_el_local_no_salva_el_iga(self):
        texto, _ = vision.comparar(cuadro(A), cuadro(A.replace("IGA: 4x40 A", "IGA: 4x25 A")), manda_a=True)
        self.assertIn("IGA: 4x40? A", texto)

    def test_lo_que_solo_ve_la_nube_sigue_siendo_duda(self):
        texto, _ = vision.comparar(cuadro(A.replace("- 2x16 A Enchufes\n", "")), cuadro(A), manda_a=True)
        self.assertIn("- 2x16? A Enchufes", texto)

    def test_si_agrupan_distinto_no_se_repiten_circuitos(self):
        # la nube parte el primer diferencial en dos: Enchufes no puede salir dos veces
        b = "IGA: 4x40 A\nDIF 2x40 A 30 mA\n- 2x10 A Alumbrado escalera\nDIF 2x25 A 30 mA\n- 2x16 A Enchufes\nDIF 4x25 A 300 mA\n- 4x16 A Grupo presión"
        texto, r = vision.comparar(cuadro(A), cuadro(b), manda_a=True)
        self.assertEqual(texto, A)
        self.assertTrue(any("diferencial distinto" in n for n in r["notas"]))

    def test_lo_que_solo_ve_el_local_tambien_es_duda(self):
        texto, _ = vision.comparar(cuadro(A), cuadro(A.replace("- 2x16 A Enchufes\n", "")), manda_a=True)
        self.assertIn("- 2x16? A Enchufes", texto)

    def test_circuito_movido_a_un_diferencial_de_otra_sensibilidad_es_duda(self):
        # el local cuelga Enchufes del de 30 mA; la nube, del de 300 mA
        b = "IGA: 4x40 A\nDIF 2x40 A 30 mA\n- 2x10 A Alumbrado escalera\nDIF 4x25 A 300 mA\n- 2x16 A Enchufes\n- 4x16 A Grupo presión"
        texto, r = vision.comparar(cuadro(A), cuadro(b), manda_a=True)
        self.assertIn("DIF 2x40 A 30? mA", texto)
        self.assertEqual(texto.count("Enchufes"), 1)

    def test_dos_diferenciales_sin_circuitos_en_comun_no_son_el_mismo(self):
        a = "IGA: 4x40 A\nDIF 2x40 A 30 mA\n- 2x10 A Alumbrado escalera"
        b = "IGA: 4x40 A\nDIF 2x40 A 30 mA\n- 2x16 A Bomba de achique"
        texto, _ = vision.comparar(cuadro(a), cuadro(b), manda_a=True)
        self.assertEqual(texto.count("DIF 2x40? A 30? mA"), 2)

    def test_la_duda_del_local_no_se_pierde_si_la_nube_no_ve_el_diferencial(self):
        texto, _ = vision.comparar(cuadro("IGA: 4x40 A\nDIF 2x40 A 30 mA\n- 2x16? A Bomba"),
                                   cuadro("IGA: 4x40 A"), manda_a=True)
        self.assertIn("- 2x16? A Bomba", texto)
        self.assertIn("DIF 2x40? A 30? mA", texto)

    def test_circuitos_repetidos_no_se_pierden(self):
        a = "IGA: 4x40 A\nDIF 2x40 A 30 mA\n- 2x10 A Reserva\n- 2x16 A Enchufes"
        b = "IGA: 4x40 A\nDIF 2x40 A 30 mA\n- 2x10 A Reserva\n- 2x16 A Enchufes\n- 2x10 A Reserva"
        texto, _ = vision.comparar(cuadro(a), cuadro(b), manda_a=True)
        self.assertEqual(texto.count("Reserva"), 2)

    def test_huecos_cuenta_los_circuitos_sin_rotulo(self):
        self.assertEqual(vision._huecos(cuadro("IGA: 4x40 A\nDIF 2x40 A 30 mA\n- 2x25 A \n- 2x10 A Luz")), 1)
        self.assertEqual(vision._huecos(cuadro(A)), 0)

    def test_iga_que_solo_ve_uno(self):
        texto, _ = vision.comparar(cuadro(A), cuadro(A.replace("IGA: 4x40 A\n", "")))
        self.assertIn("IGA: 4x40? A", texto)


class Limpiar(unittest.TestCase):
    def test_formatos_de_los_modelos(self):
        sucio = "```\nCuadro: Garaje\nIGA: 4x32A\nDIF 4x40 A 300mA\n* 2x10A Puerta Garaje\n- 4x25 A: Extracción\nNota: se ve regular\n```"
        self.assertEqual(vision.limpiar(sucio),
                         "Cuadro: Garaje\nIGA: 4x32 A\nDIF 4x40 A 300 mA\n- 2x10 A Puerta Garaje\n- 4x25 A Extracción")

    def test_diferencial_sin_sensibilidad_queda_como_duda(self):
        self.assertEqual(vision.limpiar("DIF 2x40 A"), "DIF 2x40 A 30? mA")

    def test_conserva_la_interrogacion(self):
        self.assertEqual(vision.limpiar("DIF 2x25 A 300? mA\n- 2x16? A Enchufes"), "DIF 2x25 A 300? mA\n- 2x16? A Enchufes")

    def test_interrogacion_detras_de_la_unidad(self):
        self.assertEqual(vision.limpiar("DIF 2x25 A 300 mA?\n- 2x16 A? Enchufes"), "DIF 2x25 A 300? mA\n- 2x16? A Enchufes")

    def test_diferencial_sin_calibre_no_se_pierde(self):
        self.assertEqual(vision.limpiar("DIF 300 mA\n- 2x10 A Bomba"), "DIF 2x40? A 300? mA\n- 2x10 A Bomba")

    def test_razonamiento_a_medias_no_es_lectura(self):
        import re
        self.assertEqual(re.sub(r"<think>.*?(?:</think>|$)", "", "<think>veo 2x10 A", flags=re.S), "")

    def test_ida_y_vuelta_con_dudas(self):
        texto = "IGA: 4x40? A\nDIF 2x25 A 300? mA\n- 2x16? A Enchufes"
        self.assertEqual(vision.cuadro_a_texto(agente.leer_boceto(texto)), texto)


class Abrir(unittest.TestCase):
    def test_imagen_muy_alargada_no_rompe(self):
        import io
        from PIL import Image
        m = io.BytesIO(); Image.new("RGB", (1, 3000)).save(m, "PNG")
        self.assertEqual(vision.abrir(m.getvalue()).width, 1)

    def test_lo_que_no_es_imagen_se_rechaza(self):
        with self.assertRaises(vision.FotoNoValida):
            vision.abrir(b"esto no es una foto")


    def test_circuito_sin_rotulo_toma_el_del_otro_lector(self):
        uno = cuadro("DIF 2x25 A 30 mA\n- 2x10 A")
        otro = cuadro("DIF 2x25 A 30 mA\n- 2x10 A Puerta Garaje")
        texto, r = vision.comparar(uno, otro)
        self.assertEqual(texto, "DIF 2x25 A 30 mA\n- 2x10 A Puerta Garaje")
        self.assertEqual(r["notas"], ["rótulo «Puerta Garaje»: solo lo lee uno de los dos"])

    def test_sin_rotulo_y_dos_diferenciales_iguales_no_se_adivina(self):
        uno = cuadro("DIF 2x25 A 30 mA\n- 2x10 A")
        otro = cuadro("DIF 2x25 A 30 mA\n- 2x10 A Puerta\nDIF 2x25 A 30 mA\n- 2x10 A Reloj")
        self.assertIn("?", vision.comparar(uno, otro)[0])

    def test_el_juez_solo_recibe_dudas_de_calibre_y_nunca_la_sensibilidad(self):
        uno = cuadro("IGA: 4x25 A\nDIF 2x40 A 30 mA\n- 2x10 A Reloj\n- 2x16 A Garaje")
        otro = cuadro("IGA: 4x32 A\nDIF 2x40 A 300 mA\n- 2x10 A Reloj")
        texto, _ = vision.comparar(uno, otro)
        preguntas = vision.preguntas_al_juez(texto, uno, otro)
        tipos = sorted(p["type"] for p in preguntas.values())
        self.assertEqual(tipos, ["choice", "noul"])                       # el IGA y el circuito que solo ve uno
        self.assertFalse(any("mA" in p["instructions"] or "sensibilidad" in p["instructions"] for p in preguntas.values()))

    def test_el_juez_solo_resuelve_si_esta_muy_seguro(self):
        uno, otro = cuadro("IGA: 4x25 A\nDIF 2x40 A 30 mA\n- 2x10 A Reloj"), cuadro("IGA: 4x32 A\nDIF 2x40 A 30 mA\n- 2x10 A Reloj")
        texto, _ = vision.comparar(uno, otro)
        viejo, clave = vision._post, vision.config.GEMINI_API_KEY
        vision.config.GEMINI_API_KEY = "x"
        try:
            vision._post = lambda *a, **k: {"answers": {"l0": {"choice": "4x32", "confidence": 0.97}}}
            self.assertIn("IGA: 4x32 A", vision.juzgar("", texto, uno, otro)[0])
            vision._post = lambda *a, **k: {"answers": {"l0": {"choice": "4x32", "confidence": 0.6}}}
            self.assertEqual(vision.juzgar("", texto, uno, otro), (texto, []))
        finally:
            vision._post, vision.config.GEMINI_API_KEY = viejo, clave

    def test_el_juez_quita_lo_que_solo_ve_un_lector_si_esta_seguro_de_que_no_esta(self):
        uno, otro = cuadro("DIF 2x40 A 30 mA\n- 2x10 A Reloj\n- 2x16 A Garaje"), cuadro("DIF 2x40 A 30 mA\n- 2x10 A Reloj")
        texto, _ = vision.comparar(uno, otro)
        viejo, clave = vision._post, vision.config.GEMINI_API_KEY
        vision.config.GEMINI_API_KEY = "x"
        try:
            vision._post = lambda *a, **k: {"answers": {"l2": {"noul": 0.03}}}
            nuevo, notas = vision.juzgar("", texto, uno, otro)
            self.assertNotIn("Garaje", nuevo)
            self.assertIn("no está en el boceto", notas[0])
            vision._post = lambda *a, **k: {"answers": {"l2": {"noul": 0.4}}}
            self.assertEqual(vision.juzgar("", texto, uno, otro)[0], texto)       # ni sí ni no: sigue la duda
        finally:
            vision._post, vision.config.GEMINI_API_KEY = viejo, clave


    # --- un lector y un revisor (sin segundo lector) ---
    def _revisar(self, texto, respuestas):
        viejo, clave = vision._post, vision.config.GEMINI_API_KEY
        vision.config.GEMINI_API_KEY = "x"
        try:
            vision._post = lambda *a, **k: {"answers": respuestas}
            return vision.revisar("", cuadro(texto))
        finally:
            vision._post, vision.config.GEMINI_API_KEY = viejo, clave

    def test_el_revisor_pregunta_cada_dato_con_el_leido_y_sus_vecinos(self):
        preguntas = vision.preguntas_al_revisor(cuadro("IGA: 4x25 A\nDIF 2x40 A 30 mA\n- 2x16 A Reloj"))
        self.assertEqual(sorted(preguntas), [("cir", 0, 0), ("dif", 0), ("iga",), ("ma", 0)])
        self.assertEqual(list(preguntas[("iga",)][0]["criteria"]), ["4x20", "4x25", "4x32", "otro"])
        self.assertIn("no_esta", preguntas[("cir", 0, 0)][0]["criteria"])        # un circuito puede no existir
        self.assertNotIn("no_esta", preguntas[("iga",)][0]["criteria"])

    def test_el_revisor_confirma_corrige_quita_o_deja_en_duda(self):
        texto = "IGA: 4x25 A\nDIF 2x40 A 30 mA\n- 2x16 A Reloj\n- 2x10 A Fantasma\n- 2x10 A Timbre"
        r = self._revisar(texto, {"q0": {"choice": "4x32", "confidence": 0.99},       # IGA: corrige
                                  "q1": {"choice": "2x40", "confidence": 0.95},       # diferencial: confirma
                                  "q2": {"choice": "30", "confidence": 0.7},          # mA: no llega al umbral
                                  "q3": {"choice": "2x10", "confidence": 0.97},       # contradice un circuito: duda
                                  "q4": {"choice": "no_esta", "confidence": 0.96},    # no está en la foto
                                  "q5": {"choice": "otro", "confidence": 0.99}})      # no se lee: duda
        self.assertEqual(r["texto"], "IGA: 4x32 A\nDIF 2x40 A 30? mA\n- 2x16? A Reloj\n- 2x10? A Timbre")
        self.assertEqual((r["firmes"], r["dudas"]), (2, 3))
        self.assertTrue(any("4x32" in n for n in r["notas"]) and any("Fantasma" in n for n in r["notas"]))

    def test_sin_respuesta_del_revisor_todo_es_duda_y_nada_es_firme(self):
        r = self._revisar("DIF 2x40 A 30 mA\n- 2x16 A Reloj", {})
        self.assertEqual((r["firmes"], r["dudas"]), (0, 3))

    def test_un_magnetotermico_sin_rotulo_vuelve_al_cuadro_con_la_segunda_mirada(self):
        viejo = vision.leer_rotulo_local
        vision.leer_rotulo_local = lambda foto, calibre: "Puerta Garaje"
        try:
            notas = []
            c = vision.recuperar_sin_rotulo(cuadro("DIF 2x25 A 30 mA\n- 2x10 A"), "", notas)
        finally:
            vision.leer_rotulo_local = viejo
        self.assertEqual(c["diferenciales"][0]["circuitos"][0]["leido"], "Puerta Garaje")
        self.assertEqual(c["no_entendidas"], [])
        self.assertIn("mirado otra vez", notas[0])


    def test_la_relectura_lenta_no_sustituye_a_una_lectura_con_mas_datos_confirmados(self):
        rapida, lenta = "DIF 2x40 A 30 mA\n- 2x16 A Reloj\n- 2x10 A Timbre", "DIF 2x40 A 30 mA\n- 2x16 A Reloj"
        seguro = lambda c: {"choice": c, "confidence": 0.99}

        def post(url, cuerpo, *a, **k):      # la rápida deja 1 duda; la lenta, ninguna pero con un circuito menos
            n = len(cuerpo["questions"])
            r = {"q0": seguro("2x40"), "q1": seguro("30"), "q2": seguro("2x16")}
            if n == 4:
                r["q3"] = {"choice": "2x10", "confidence": 0.5}
            return {"answers": r}
        viejos = (vision._post, vision.leer_local_rapido, vision.leer_local, vision.config.GEMINI_API_KEY, vision.a_base64)
        vision._post, vision.config.GEMINI_API_KEY, vision.a_base64 = post, "x", lambda *a: ""
        vision.leer_local_rapido, vision.leer_local = (lambda f: rapida), (lambda f: lenta)
        try:
            r = vision._leer_con_revisor(None, 0)
        finally:
            vision._post, vision.leer_local_rapido, vision.leer_local, vision.config.GEMINI_API_KEY, vision.a_base64 = viejos
        self.assertIn("Timbre", r["texto"])
        self.assertEqual((r["iguales"], r["datos"]), (3, 4))


class Material(unittest.TestCase):
    def test_el_plano_sale_sin_la_empresa_el_logotipo_ni_la_firma_de_la_oficina(self):
        import plano
        if not plano.disponible():
            self.skipTest("el motor de planos no está en este ordenador")
        import fitz
        c = cuadro(A)
        for d in c["diferenciales"]:
            for x in d["circuitos"]:
                x["rotulo"] = x["leido"]
        pagina = fitz.open(stream=plano.generar_pdf(dict(c, obra="Obra de prueba", tipo="comunes")), filetype="pdf")[0]
        abajo = " ".join(p[4] for p in pagina.get_text("words") if p[1] > pagina.rect.height * 0.75)
        self.assertEqual(pagina.get_images(), [])                      # ni logotipo ni firma
        self.assertIn(plano.config.PLANO_EMPRESA, abajo)
        self.assertNotIn("COLEGIADO", abajo.upper())
        self.assertIn("Obra de prueba", abajo)                         # lo demás del cajetín sigue

    def test_lista_material_agrupa_y_cuenta(self):
        import herramientas
        filas = herramientas.lista_material(cuadro(A + "\nDIF 2x40 A 30 mA\n- 2x10 A Reloj"))
        self.assertEqual(filas[0], {"aparato": "Interruptor general", "calibre": "4x40 A", "ma": None, "unidades": 1})
        self.assertIn({"aparato": "Diferencial", "calibre": "2x40 A", "ma": 30, "unidades": 2}, filas)
        self.assertIn({"aparato": "Magnetotérmico", "calibre": "2x10 A", "ma": None, "unidades": 2}, filas)
        self.assertEqual(sum(f["unidades"] for f in filas), 8)

    def test_el_cuadro_se_traduce_al_formato_del_motor_de_planos(self):
        import plano
        leido = cuadro(A)
        topo = plano.a_topologia(dict(leido.get("cuadro", leido), obra="Obra 1", tipo="portal"))
        self.assertEqual(topo["cuadro"]["iga"], {"calibre": "4x40 A"})
        self.assertEqual(topo["cuadro"]["grupos"][0]["diferencial"], {"calibre": "2x40 A", "sensibilidad": "30 mA"})
        self.assertEqual(topo["proyecto"]["plano"], "CUADRO PORTAL")
        self.assertEqual(plano._rotulo("Alumbrado Piso Emergencias Garaje"), "Alumbrado Piso\nEmergencias Garaje")

if __name__ == "__main__":
    unittest.main()
