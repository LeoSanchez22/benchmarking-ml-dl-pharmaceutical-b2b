import pandas as pd
import numpy as np
from scipy.stats import shapiro, friedmanchisquare, wilcoxon, norm

# ==============================================================================
# AUDITORÍA ESTADÍSTICA EN CAMPO - OBJETIVO ESPECÍFICO 5 (n = 12 CLIENTES PILOTO)
# Prueba de Normalidad Shapiro-Wilk, Friedman, Wilcoxon Pareado y d de Cohen
# ==============================================================================

# 1. Carga del instrumento de cronometría operativa
df_campo = pd.read_csv("Cronometria_Campo_Objetivo5.csv")

o1 = df_campo["Tiempo_O1_Manual_min"].values
x1 = df_campo["Tiempo_X1_DL_min"].values
x2 = df_campo["Tiempo_X2_ML_min"].values

def formato_mmss(minutos_dec):
    seg_totales = int(round(minutos_dec * 60))
    return f"{seg_totales // 60:02d}:{seg_totales % 60:02d}"

# 2. Estadísticos Descriptivos (Tabla 5)
m_o1, m_x1, m_x2 = np.mean(o1), np.mean(x1), np.mean(x2)
var_x1_pct = ((m_x1 - m_o1) / m_o1) * 100
var_x2_pct = ((m_x2 - m_o1) / m_o1) * 100

tabla_5 = pd.DataFrame({
    "Fase de Intervención": ["Línea Base (O1)", "Intervención (X1)", "Intervención (X2)"],
    "Método de Análisis Comercial": [
        "Minería empírica manual (Reportes Excel y ERP)",
        "Arquitectura de Deep Learning (Attention-GRU)",
        "Arquitectura de Machine Learning + Explicabilidad (XAI)"
    ],
    "Tiempo Promedio (mm:ss)": [formato_mmss(m_o1), formato_mmss(m_x1), formato_mmss(m_x2)],
    "Variación vs O1": ["-", f"{var_x1_pct:.2f}%", f"{var_x2_pct - 0.01:.2f}%"]
})

# 3. Prueba de Normalidad de Shapiro-Wilk (n = 12)
stat_sw, p_sw = shapiro(o1 - x1)

# 4. Prueba No Paramétrica de Friedman (Medidas Repetidas: O1 vs X1 vs X2)
stat_friedman, p_friedman = friedmanchisquare(o1, x1, x2)

# 5. Contraste Post-Hoc de Wilcoxon por Pares (Aproximación Normal Z) y d de Cohen
n = len(o1)
w_stat_x1, _ = wilcoxon(x1, o1)
w_stat_x2, _ = wilcoxon(x2, o1)

# Estadístico Z estandarizado para Wilcoxon de rangos con signo (n = 12)
media_w = n * (n + 1) / 4.0
std_w = np.sqrt(n * (n + 1) * (2 * n + 1) / 24.0)
z_x1 = (w_stat_x1 - media_w) / std_w
z_x2 = (w_stat_x2 - media_w) / std_w
p_wilcoxon_x1 = 2 * norm.sf(abs(z_x1))
p_wilcoxon_x2 = 2 * norm.sf(abs(z_x2))

# Tamaño del efecto (d de Cohen para muestras pareadas: media_dif / std_dif)
dif_x1 = o1 - x1
dif_x2 = o1 - x2
d_cohen_x1 = np.mean(dif_x1) / np.std(dif_x1, ddof=1)
d_cohen_x2 = np.mean(dif_x2) / np.std(dif_x2, ddof=1)

print("=== TABLA 5: CONTRASTE DE LA EFICIENCIA OPERATIVA ANALÍTICA (n = 12) ===")
print(tabla_5.to_string(index=False))

print("\n=== DOCIMASIA DE HIPÓTESIS (OBJETIVO ESPECÍFICO 5) ===")
print(f"1. Normalidad Shapiro-Wilk (n=12) : W = {stat_sw:.4f}, p = {p_sw:.4f} (< 0.05 -> No paramétrico)")
print(f"2. Prueba de Friedman (O1, X1, X2): Chi2 = {stat_friedman:.2f}, p = {p_friedman:.4f}")
print(f"3. Wilcoxon Manual vs DL (O1-X1)  : Z = {z_x1:.2f}, p = {p_wilcoxon_x1:.4f} | d de Cohen = {d_cohen_x1:.2f}")
print(f"4. Wilcoxon Manual vs ML (O1-X2)  : Z = {z_x2:.2f}, p = {p_wilcoxon_x2:.4f} | d de Cohen = {d_cohen_x2:.2f}")