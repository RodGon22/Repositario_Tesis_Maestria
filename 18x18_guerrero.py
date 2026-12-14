#Selector la 18x18 subf

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ==========================================================
# GEOMETRÍA ORIGINAL
# ==========================================================

ni, nj = Test_analysis_Aca.Fault.shape

print("Shape original:")
print(ni, nj)

# ==========================================================
# COORDENADAS DE SUBFALLAS
# ==========================================================

sfcoor = Test_analysis_Aca.Fault.coor.copy()

# si no es DataFrame
if not isinstance(sfcoor, pd.DataFrame):

    sfcoor = pd.DataFrame(
        sfcoor,
        columns=["E","N","Z"]
    )

# ==========================================================
# BLOQUE 18x18 INFERIOR CENTRAL
# ==========================================================

nrow_new = 18
ncol_new = 18

# filas inferiores
rows = np.arange(0,18)

# columnas centrales
col0 = (nj - ncol_new)//2

cols = np.arange(
    col0,
    col0 + ncol_new
)

print("Columnas seleccionadas:")
print(cols)

# ==========================================================
# ÍNDICES EN EL ORDEN DE BASSI
# k = i + ni*j
# ==========================================================

idx = []

for j in cols:

    for i in rows:

        idx.append(
            i + ni*j
        )

idx = np.array(idx)

print("\nNúmero de subfallas:")
print(len(idx))

# debe dar:
# 324

# ==========================================================
# SUBFALLAS SELECCIONADAS
# ==========================================================

sf_small = sfcoor.iloc[idx].copy()

# ==========================================================
# VISUALIZACIÓN
# ==========================================================

fig, ax = plt.subplots(
    figsize=(8,8)
)

ax.scatter(
    sfcoor["E"],
    sfcoor["N"],
    s=8,
    c="lightgray",
    label="Malla completa"
)

ax.scatter(
    sf_small["E"],
    sf_small["N"],
    s=15,
    c="red",
    label="Bloque 18x18"
)

ax.set_aspect("equal")

ax.set_xlabel("E (m)")
ax.set_ylabel("N (m)")

ax.legend()

plt.show()

# ==========================================================
# REENUMERAR SUBFALLAS COMO BASSI
# ==========================================================

sf_small = sf_small.reset_index(drop=True)

# ==========================================================
# GUARDAR EN FORMATO IDENTICO AL ORIGINAL
# ==========================================================

sf_small.to_csv(
    "sfcoor_18x18.csv",
    sep=",",
    index=True,
    index_label=""
)

print(
    "\nArchivo guardado: sfcoor_18x18.csv"
)

print(sf_small.head())

# ==========================================================
# SELECCIONAR PESOS DE LAS 324 SUBFALLAS
# ==========================================================
W_df=Test_analysis_Aca.Fault.W
W_small = W_df.iloc[idx].copy()

# ==========================================================
# REENUMERAR COMO EN EL ARCHIVO ORIGINAL
# ==========================================================

W_small = W_small.reset_index(drop=True)

# ==========================================================
# GUARDAR EN FORMATO BASSI
# ==========================================================

W_small.to_csv(
    "W_m_18x18.csv",
    sep=",",
    index=True,
    index_label=""
)

# ==========================================================
# VERIFICACION
# ==========================================================

print("\nPrimeras filas:")

print(W_small.head())

print("\nDimensión:")

print(W_small.shape)

print("\nRango de W:")

print("Min =", W_small["W"].min())
print("Max =", W_small["W"].max())
print("Mean =", W_small["W"].mean())