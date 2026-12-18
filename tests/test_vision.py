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
        self.assertTrue(any("diferenciales distintos" in n for n in r["notas"]))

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


if __name__ == "__main__":
    unittest.main()
