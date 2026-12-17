# -*- coding: utf-8 -*-
"""
=============================================================================
 REGRESIÓN: ¿QUÉ IGA LE CORRESPONDE A ESTE CUADRO?
=============================================================================
 CASO: el IGA (interruptor general) es lo primero que se lee del boceto y lo
 que más se equivoca el modelo de visión con los números ("25" por "63"). Un
 IGA mal puesto es un error gordo en el plano. El IGA se elige por lo que
 cuelga del cuadro, así que con los circuitos se puede estimar cuál sería lo
 normal. El agente compara el IGA leído con el estimado: si se aleja mucho,
 avisa ("¿seguro que es 4x63 A? por lo que lleva, lo normal sería unos 25 A").

 DATOS: los cuadros de los planos reales que llevan IGA (~400). Columnas: nº de
 circuitos y diferenciales, cuántos de 4 polos, suma y máximo de amperios,
 calibre del mayor diferencial y polos del IGA (eso sí se ve en el boceto).

 MODELOS (los vistos en clase, de lo simple a lo complejo): lineal, polinómica
 de grado 2, árbol (profundidad con un bucle) y red MLP. Línea base: decir
 siempre la mediana del train. Igual que en la clasificación, train y test se
 separan POR OBRA y se elige con validación cruzada por obra (MAE, que se lee
 en amperios). El test se mira una vez.

 Uso:  python -m ml.entrenar_iga > ml/resultados/iga.txt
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
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, cross_val_predict
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.tree import DecisionTreeRegressor

from ml.caracteristicas import COLUMNAS_IGA

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SEMILLA = 42
CALIBRES = [10, 16, 20, 25, 32, 40, 50, 63, 80, 100, 125, 160]   # los normalizados

# ---------------------------------------------------------------------------
# 1. DATOS
# ---------------------------------------------------------------------------
df = pd.read_csv(os.path.join(RAIZ, "datos", "cuadros.csv"))
df = df[(df["iga_A"] > 0) & (df["n_circuitos"] > 0)].reset_index(drop=True)
X, y, obras = df[COLUMNAS_IGA], df["iga_A"], df["obra"]
print("=" * 72)
print(" REGRESIÓN DEL IGA (amperios)")
print("=" * 72)
print(f"Cuadros con IGA: {len(df)} de {obras.nunique()} obras · columnas: {', '.join(COLUMNAS_IGA)}")
print(f"IGA: media {y.mean():.1f} A, mediana {y.median():.0f} A, de {y.min():g} a {y.max():g} A")
print("Los más repetidos:", y.value_counts().head(6).to_dict())

# ---------------------------------------------------------------------------
# 2. TRAIN / TEST POR OBRA
# ---------------------------------------------------------------------------
corte = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=SEMILLA)
i_train, i_test = next(corte.split(X, y, groups=obras))
X_train, X_test, y_train, y_test = X.iloc[i_train], X.iloc[i_test], y.iloc[i_train], y.iloc[i_test]
obras_train = obras.iloc[i_train]
cv = GroupKFold(n_splits=5)
print(f"Train: {len(X_train)} · Test: {len(X_test)} (obras distintas)")


def validar(modelo):
    pred = cross_val_predict(modelo, X_train, y_train, groups=obras_train, cv=cv)
    return mean_absolute_error(y_train, pred), r2_score(y_train, pred), pred


# ---------------------------------------------------------------------------
# 3. MODELOS
# ---------------------------------------------------------------------------
print("\nProfundidad del árbol (MAE de validación):")
mejor_prof, mejor_mae = None, 1e9
for prof in (2, 3, 4, 5, 6, 8):
    mae, r2, _ = validar(DecisionTreeRegressor(max_depth=prof, random_state=SEMILLA))
    print(f"  max_depth={prof}  MAE {mae:5.2f} A  R² {r2:6.3f}")
    if mae < mejor_mae:
        mejor_prof, mejor_mae = prof, mae

modelos = {
    "Línea base (mediana)": DummyRegressor(strategy="median"),
    "Lineal": LinearRegression(),
    f"Árbol (prof. {mejor_prof})": DecisionTreeRegressor(max_depth=mejor_prof, random_state=SEMILLA),
    "Polinómica grado 2": make_pipeline(StandardScaler(), PolynomialFeatures(degree=2), LinearRegression()),
    "Red MLP (32, 16)": make_pipeline(StandardScaler(), MLPRegressor(hidden_layer_sizes=(32, 16), solver="adam",
                                                                     max_iter=5000, random_state=SEMILLA)),
}
print(f"\n{'Modelo':22} {'Val MAE':>8} {'Val R²':>7} | {'Train MAE':>9} {'Test MAE':>9} {'Test MSE':>9} "
      f"{'Test RMSE':>9} {'Train R²':>8} {'Test R²':>8}")
print("-" * 100)
resultados = {}
for nombre, modelo in modelos.items():
    val_mae, val_r2, pred_val = validar(modelo)
    modelo.fit(X_train, y_train)
    p_tr, p_te = modelo.predict(X_train), modelo.predict(X_test)
    resultados[nombre] = {"val_mae": val_mae, "modelo": modelo, "pred_val": pred_val}
    print(f"{nombre:22} {val_mae:8.2f} {val_r2:7.3f} | {mean_absolute_error(y_train, p_tr):9.2f} "
          f"{mean_absolute_error(y_test, p_te):9.2f} {mean_squared_error(y_test, p_te):9.1f} "
          f"{mean_squared_error(y_test, p_te) ** 0.5:9.2f} {r2_score(y_train, p_tr):8.3f} {r2_score(y_test, p_te):8.3f}")

# Elección: el de menor MAE de validación, pero si otro más simple se queda a
# menos de un 5 % de él, me quedo con el simple (se explica mejor y el aviso del
# agente tiene que poder explicarse). Orden de sencillez: lineal, árbol,
# polinómica, red.
candidatos = [n for n in resultados if not n.startswith("Línea")]
mejor = min(candidatos, key=lambda n: resultados[n]["val_mae"])
elegido = next(n for n in candidatos if resultados[n]["val_mae"] <= resultados[mejor]["val_mae"] * 1.05)
modelo = resultados[elegido]["modelo"]
pred_test = modelo.predict(X_test)
print(f"\nMenor MAE de validación: {mejor} ({resultados[mejor]['val_mae']:.2f} A).")
print(f"Elegido: {elegido} ({resultados[elegido]['val_mae']:.2f} A): a menos de un 5 % del mejor y más simple.")
print(f"En TEST se equivoca de media {mean_absolute_error(y_test, pred_test):.2f} A "
      f"({mean_absolute_error(y_test, pred_test) / y_test.mean():.0%} del IGA medio); la línea base "
      f"{mean_absolute_error(y_test, resultados['Línea base (mediana)']['modelo'].predict(X_test)):.2f} A.")

# ---------------------------------------------------------------------------
# 4. LOS PESOS DE LA LINEAL (por qué sale lo que sale)
# ---------------------------------------------------------------------------
lineal = resultados["Lineal"]["modelo"]
print("\nPesos de la regresión lineal (A de IGA por cada unidad de la columna):")
for col, peso in sorted(zip(COLUMNAS_IGA, lineal.coef_), key=lambda t: -abs(t[1])):
    print(f"  {col:16} {peso:+8.3f}")
print(f"  {'(ordenada)':16} {lineal.intercept_:+8.3f}")

# ---------------------------------------------------------------------------
# 5. CUÁNDO AVISA EL AGENTE
# ---------------------------------------------------------------------------
# Umbral = el error que el modelo deja atrás en el 90 % de los cuadros de
# validación. Si el IGA leído se aleja más que eso de lo estimado, el agente avisa.
resid = np.abs(y_train.values - resultados[elegido]["pred_val"])
umbral = float(np.percentile(resid, 90))
print(f"\nUmbral de aviso (percentil 90 del error en validación): {umbral:.1f} A")

falsas = np.abs(y_test.values - pred_test) > umbral
print(f"Con el IGA bien leído, en TEST avisaría sin motivo en {falsas.mean():.1%} de los cuadros.")

# Simulación: cada IGA de test leído como otro calibre normalizado
print("Si el IGA se lee mal (cambiado por otro calibre normalizado), cuántos detecta:")
for saltos in (1, 2, 3):
    det = tot = 0
    for real, est in zip(y_test.values, pred_test):
        if real not in CALIBRES:
            continue
        i = CALIBRES.index(real)
        for j in (i - saltos, i + saltos):
            if 0 <= j < len(CALIBRES):
                tot += 1
                det += abs(CALIBRES[j] - est) > umbral
    print(f"  a {saltos} calibre(s) de distancia (p. ej. 25 -> {CALIBRES[3 + saltos]}): {det}/{tot} ({det / tot:.0%})")

fig, ax = plt.subplots(figsize=(6, 5))
ax.scatter(y_test, pred_test, alpha=0.6)
ax.plot([0, y.max()], [0, y.max()], "k--", lw=1)
ax.set_xlabel("IGA real (A)")
ax.set_ylabel("IGA estimado (A)")
ax.set_title(f"IGA en test · {elegido}")
plt.tight_layout()
plt.savefig(os.path.join(RAIZ, "ml", "resultados", "iga_test.png"), dpi=130)

# ---------------------------------------------------------------------------
# 6. GUARDAR (reentrenado con todos los cuadros con IGA)
# ---------------------------------------------------------------------------
final = clone(modelo).fit(X, y)
joblib.dump({"modelo": final, "columnas": COLUMNAS_IGA, "umbral_A": umbral, "nombre": elegido,
             "calibres": CALIBRES}, os.path.join(RAIZ, "ml", "modelos", "iga.joblib"))

print("\nCONCLUSIÓN:")
print(f"  Gana {elegido} (MAE de validación {resultados[elegido]['val_mae']:.2f} A, la línea base "
      f"{resultados['Línea base (mediana)']['val_mae']:.2f} A). No sirve para decir el IGA exacto, pero sí")
print(f"  para cazar los que se salen de lo normal: el agente avisa si el leído se aleja más de {umbral:.0f} A.")
