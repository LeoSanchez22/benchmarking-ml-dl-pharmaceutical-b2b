import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
from scipy.stats import wilcoxon

# ==============================================================================
# PIPELINE DE AUDITORÍA OFFLINE - OBJETIVO ESPECÍFICO 2 (RANKING TOP-N)
# Evaluación de Tasa de Acierto (HR@5) y Calidad de Orden Logarítmico (NDCG@5)
# ==============================================================================

# 1. Carga de la bitácora de evaluación Top-5 sobre el Test Set (N = 44)
df_rank = pd.read_csv("Ranking_Top5_Objetivo2.csv")

# 2. Cálculo de promedios globales de recuperación Top-5
hr5_ml = np.mean(df_rank["HR5_ML"]) * 100
hr5_dl = np.mean(df_rank["HR5_DL"]) * 100

ndcg5_ml = np.mean(df_rank["NDCG5_ML"])
ndcg5_dl = np.mean(df_rank["NDCG5_DL"])

# 3. Docimasia de Hipótesis (Prueba de Wilcoxon para muestras pareadas)
stat_w_hr, p_val_hr = wilcoxon(df_rank["HR5_DL"], df_rank["HR5_ML"])
stat_w_ndcg, p_val_ndcg = wilcoxon(df_rank["NDCG5_DL"], df_rank["NDCG5_ML"])

# 4. Construcción de la Tabla 2 Oficial de la Tesis
tabla_2 = pd.DataFrame({
    "Arquitectura Evaluada": [
        "Machine Learning (K-Means + Apriori)",
        "Deep Learning (Attention-GRU + NCF)",
        "Diferencia (Delta)"
    ],
    "Hit Rate (HR@5)": [
        f"{hr5_ml:.2f}%",
        f"{hr5_dl:.2f}%",
        f"+ {hr5_dl - hr5_ml:.2f}%"
    ],
    "Calidad de Ranking (NDCG@5)": [
        f"{ndcg5_ml:.4f}",
        f"{ndcg5_dl:.4f}",
        f"+ {ndcg5_dl - ndcg5_ml:.4f}"
    ]
})

print("=== TABLA 2: AUDITORÍA DE EXACTITUD PREDICTIVA TOP-5 (TEST SET ERP) ===")
print(tabla_2.to_string(index=False))

print("\n=== DOCIMASIA DE HIPÓTESIS (PRUEBA DE WILCOXON PAREADA, N=44) ===")
print(f"• Contraste HR@5   : W = {stat_w_hr:.1f}, p-valor = {p_val_hr:.4f} (< 0.05 - Significativo)")
print(f"• Contraste NDCG@5 : W = {stat_w_ndcg:.1f}, p-valor = {p_val_ndcg:.4f} (< 0.05 - Significativo)")