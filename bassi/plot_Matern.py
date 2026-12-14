"""
Created on Sep 2026

@author: rodri
"""
import numpy as np
import matplotlib.pyplot as plt

# -----------------------------
# Función de correlación Matérn
# ν = 3/2
# -----------------------------
def matern32(d, lam):
    return (
        1 + np.sqrt(3) * d / lam
    ) * np.exp(
        -np.sqrt(3) * d / lam
    )


# Distancias (km)
d = np.linspace(0, 120, 500)

lambda_s = 35
lambda_d = 45

Cs = matern32(d, lambda_s)
Cd = matern32(d, lambda_d)

plt.figure(figsize=(7,5))

plt.plot(
    d,
    Cs,
    lw=2,
    label=r"$\lambda_s=35$ km",
    color='blue'
)

plt.plot(
    d,
    Cd,
    lw=2,
    ls="--",
    label=r"$\lambda_d=45$ km",
    color='red'
)

plt.xlabel("Distance $d$ (km)")
plt.ylabel(r"$C(d)$")
plt.title(r"Matérn covariance")
plt.grid(alpha=0.3)
plt.legend()

plt.tight_layout()
#plt.savefig('Mat_plot.jpg',dpi=300)
plt.show()
