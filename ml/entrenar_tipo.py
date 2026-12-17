# -*- coding: utf-8 -*-
"""
=============================================================================
 CLASIFICACIÓN: ¿DE QUÉ ES ESTE CUADRO?  (ascensor, comunes, garaje...)
=============================================================================
 CASO: muchos bocetos llegan sin título, o el modelo de visión no lo lee. El
 tipo hace falta desde el principio: el RAG solo compara rótulos con cuadros
 del mismo tipo y las comprobaciones cambian (un ascensor sin IGA es normal,
 un cuadro de comunes no). Antes el agente siempre lo preguntaba; ahora este
 modelo lo deduce de los circuitos y solo pregunta cuando no está seguro.

 POR QUÉ ESTOS MODELOS: es clasificación multiclase (5 tipos) con ~430 cuadros
 y 19 columnas. Pruebo lo visto en clase, de lo simple a lo complejo:
   - regresión logística multiclase (lineal, se puede explicar)
   - árbol de decisión (se lee como reglas; la profundidad, con un bucle)
   - red neuronal pequeña (MLP)
 y los comparo con la línea base "siempre la clase más repetida".

 OJO CON EL REPARTO: hay obras con varios cuadros casi iguales (7 cuadros de
 trasteros de la misma obra). Si caen unos en train y otros en test, el test
 sale inflado. Por eso train y test se separan POR OBRA (GroupShuffleSplit),
 y la elección de modelo se hace con validación cruzada por obra dentro del
 train. El test se mira una vez, al final.

 Uso:  python -m ml.entrenar_tipo > ml/resultados/tipo.txt
=============================================================================
"""
import os

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, classification_report,
                             confusion_matrix, f1_score)
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, StratifiedKFold, cross_val_predict
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier, export_text

from ml.caracteristicas import COLUMNAS_ELECTRICAS, COLUMNAS_TIPO

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SEMILLA = 42

# ---------------------------------------------------------------------------
# 1. DATOS
# ---------------------------------------------------------------------------
df = pd.read_csv(os.path.join(RAIZ, "datos", "cuadros.csv"))
sin_etiqueta = df[df["tipo"].isna() & (df["n_circuitos"] > 0)]
df = df[df["tipo"].notna() & (df["n_circuitos"] > 0)].reset_index(drop=True)
X, y, obras = df[COLUMNAS_TIPO], df["tipo"], df["obra"]
print("=" * 72)
print(" CLASIFICACIÓN DEL TIPO DE CUADRO")
print("=" * 72)
print(f"Cuadros con etiqueta: {len(df)} de {df['obra'].nunique()} obras · columnas: {len(COLUMNAS_TIPO)}")
print("Reparto de clases (desbalanceado):")
for tipo, n in y.value_counts().items():
    print(f"  {tipo:14} {n:4}  {n / len(y):6.1%}")

# ---------------------------------------------------------------------------
# 2. TRAIN / TEST POR OBRA
# ---------------------------------------------------------------------------
corte = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=SEMILLA)
i_train, i_test = next(corte.split(X, y, groups=obras))
X_train, X_test, y_train, y_test = X.iloc[i_train], X.iloc[i_test], y.iloc[i_train], y.iloc[i_test]
obras_train = obras.iloc[i_train]
print(f"\nTrain: {len(X_train)} cuadros ({obras_train.nunique()} obras) · "
      f"Test: {len(X_test)} cuadros ({obras.iloc[i_test].nunique()} obras, ninguna en train)")

# Validación cruzada por obra dentro del train: con ella se elige, no con el test
cv = GroupKFold(n_splits=5)


def validar(modelo, columnas=COLUMNAS_TIPO):
    pred = cross_val_predict(modelo, X_train[columnas], y_train, groups=obras_train, cv=cv)
    return accuracy_score(y_train, pred), f1_score(y_train, pred, average="macro")


# ---------------------------------------------------------------------------
# 3. MODELOS
# ---------------------------------------------------------------------------
# Profundidad del árbol con un bucle, como en clase
print("\nProfundidad del árbol (validación cruzada por obra en train):")
mejor_prof, mejor_f1 = None, -1
for prof in (2, 3, 4, 5, 6, 8, 10):
    acc, f1 = validar(DecisionTreeClassifier(max_depth=prof, random_state=SEMILLA))
    print(f"  max_depth={prof:2}  accuracy {acc:.3f}  F1 macro {f1:.3f}")
    if f1 > mejor_f1:
        mejor_prof, mejor_f1 = prof, f1

modelos = {
    "Línea base (la más repetida)": DummyClassifier(strategy="most_frequent"),
    "Logística multiclase": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
    "Logística balanceada": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced")),
    f"Árbol (prof. {mejor_prof})": DecisionTreeClassifier(max_depth=mejor_prof, random_state=SEMILLA),
    "Red MLP (32, 16)": make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(32, 16), solver="adam",
                                                                      max_iter=3000, random_state=SEMILLA)),
}

print(f"\n{'Modelo':32} {'Val. acc':>9} {'Val. F1m':>9} {'Train acc':>10} {'Test acc':>9} {'Test F1m':>9}")
print("-" * 82)
resultados = {}
for nombre, modelo in modelos.items():
    val_acc, val_f1 = validar(modelo)
    modelo.fit(X_train, y_train)
    pred = modelo.predict(X_test)
    resultados[nombre] = {"val_f1": val_f1, "modelo": modelo}
    print(f"{nombre:32} {val_acc:9.3f} {val_f1:9.3f} {accuracy_score(y_train, modelo.predict(X_train)):10.3f} "
          f"{accuracy_score(y_test, pred):9.3f} {f1_score(y_test, pred, average='macro'):9.3f}")

# Se elige por F1 macro de VALIDACIÓN: la accuracy premia acertar las clases grandes
elegido = max((n for n in resultados if not n.startswith("Línea")), key=lambda n: resultados[n]["val_f1"])
modelo = resultados[elegido]["modelo"]
print(f"\nElegido por F1 macro de validación: {elegido}")

# ---------------------------------------------------------------------------
# 4. EL ELEGIDO EN TEST: matriz de confusión y métricas por clase
# ---------------------------------------------------------------------------
pred = modelo.predict(X_test)
clases = list(modelo.classes_)
print("\nMatriz de confusión en TEST (filas = real, columnas = predicho):")
matriz = confusion_matrix(y_test, pred, labels=clases)
print(" " * 15 + "".join(f"{c[:9]:>10}" for c in clases))
for c, fila in zip(clases, matriz):
    print(f"{c:15}" + "".join(f"{v:10}" for v in fila))
print("\nTRAIN:")
print(classification_report(y_train, modelo.predict(X_train), digits=3, zero_division=0))
print("TEST:")
print(classification_report(y_test, pred, digits=3, zero_division=0))

fig, ax = plt.subplots(figsize=(6.5, 5.5))
ConfusionMatrixDisplay(matriz, display_labels=clases).plot(ax=ax, cmap="Blues", colorbar=False)
ax.set_title(f"Tipo de cuadro · {elegido} · test ({len(y_test)} cuadros)")
plt.tight_layout()
plt.savefig(os.path.join(RAIZ, "ml", "resultados", "matriz_tipo.png"), dpi=130)

# ¿Por qué no basta la accuracy? La línea base acierta el 28 % sin mirar nada, y
# con una pregunta de sí/no ("¿es de ascensor?") acertaría el 75 % diciendo
# siempre que no. Las clases pequeñas (instalaciones, 5 %) son las que fallan.
binaria_real = (y_test == "ascensor")
print(f"Ejemplo de desbalance: '¿es de ascensor?' respondiendo siempre NO -> accuracy "
      f"{accuracy_score(binaria_real, np.zeros(len(binaria_real), bool)):.1%}, recall de ascensor 0 %.")

# ---------------------------------------------------------------------------
# 5. ¿IMPORTAN LOS RÓTULOS?  (mismo modelo solo con las columnas eléctricas)
# ---------------------------------------------------------------------------
solo_elec = clone(modelo)
val_acc, val_f1 = validar(solo_elec, COLUMNAS_ELECTRICAS + ["iga_A", "iga_polos"])
print(f"\nSin las columnas de rótulos (solo lo eléctrico y el IGA): validación accuracy {val_acc:.3f} · F1 macro {val_f1:.3f}")

# Y si se separa al azar en vez de por obra (lo que NO hay que hacer):
# misma logística, validación cruzada de 5 trozos con todos los datos
log_simple = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
p_azar = cross_val_predict(log_simple, X, y, cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=SEMILLA))
p_obra = cross_val_predict(log_simple, X, y, groups=obras, cv=GroupKFold(n_splits=5))
print(f"Validación cruzada mezclando obras: accuracy {accuracy_score(y, p_azar):.3f} · separando por obra: "
      f"{accuracy_score(y, p_obra):.3f}. La diferencia es lo que se ganaría con cuadros gemelos a los dos lados.")

# ---------------------------------------------------------------------------
# 6. UMBRAL DE CONFIANZA PARA EL AGENTE
# ---------------------------------------------------------------------------
# El agente solo usa la predicción si la probabilidad pasa un umbral; si no,
# pregunta. El umbral se elige con la validación cruzada del train: el más bajo
# con el que acierta >= 85 % de lo que decide solo. Cuando pregunta, propone los
# dos tipos más probables (en vez de los cinco).
proba_val = cross_val_predict(modelo, X_train, y_train, groups=obras_train, cv=cv, method="predict_proba")
pred_val = np.array(clases)[proba_val.argmax(axis=1)]
conf_val = proba_val.max(axis=1)
print("\nUmbral de confianza (validación en train): qué decide solo y cuánto acierta en eso")
print(f"{'umbral':>7} {'decide solo':>12} {'acierto':>9}")
umbral = None
for u in (0.4, 0.5, 0.6, 0.7, 0.8, 0.9):
    solo = conf_val >= u
    acierto = (pred_val[solo] == y_train.values[solo]).mean() if solo.any() else float("nan")
    print(f"{u:7.1f} {solo.mean():12.1%} {acierto:9.1%}")
    if umbral is None and acierto >= 0.85:
        umbral = u
umbral = umbral or 0.9
proba_test = modelo.predict_proba(X_test)
solo = proba_test.max(axis=1) >= umbral
acierto_test = (np.array(clases)[proba_test.argmax(axis=1)][solo] == y_test.values[solo]).mean()
print(f"Umbral elegido: {umbral} -> en TEST decide solo el {solo.mean():.1%} de los cuadros y acierta el "
      f"{acierto_test:.1%} de esos; el resto lo pregunta.")
top2_val = np.mean([yv in np.array(clases)[np.argsort(p)[-2:]] for yv, p in zip(y_train.values, proba_val)])
top2_test = np.mean([yv in np.array(clases)[np.argsort(p)[-2:]] for yv, p in zip(y_test.values, proba_test)])
print(f"La buena está entre las dos más probables: validación {top2_val:.1%} · test {top2_test:.1%}")

if "Árbol" in elegido:
    print("\nReglas del árbol:\n" + export_text(modelo, feature_names=COLUMNAS_TIPO))

# ---------------------------------------------------------------------------
# 7. GUARDAR (se reentrena con todos los datos con etiqueta) Y PROBAR SIN ETIQUETA
# ---------------------------------------------------------------------------
modelo.fit(X, y)
joblib.dump({"modelo": modelo, "columnas": COLUMNAS_TIPO, "umbral": umbral, "nombre": elegido},
            os.path.join(RAIZ, "ml", "modelos", "tipo.joblib"))
pred_sin = modelo.predict(sin_etiqueta[COLUMNAS_TIPO])
print(f"\nCuadros sin título claro ('ESQUEMA UNIFILAR', 'CUADRO SECUNDARIO'...): {len(sin_etiqueta)}. "
      f"El modelo dice: {pd.Series(pred_sin).value_counts().to_dict()}")

print("\nCONCLUSIÓN:")
print(f"  {elegido} es el que mejor equilibra las 5 clases (F1 macro de validación "
      f"{resultados[elegido]['val_f1']:.3f}, la línea base {resultados['Línea base (la más repetida)']['val_f1']:.3f}).")
print(f"  En el agente solo decide cuando la probabilidad pasa de {umbral}; si no, pregunta el tipo.")
print("  Lo que más pesa son los rótulos: sin ellos baja mucho (ver apartado 5).")
