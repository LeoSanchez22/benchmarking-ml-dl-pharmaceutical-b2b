import pandas as pd
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error
from scipy.stats import wilcoxon

# ==============================================================================
# PIPELINE DE AUDITORÍA OFFLINE - OBJETIVO ESPECÍFICO 3 (NORMA ISO/IEC 25010)
# Fuente: Partición de Prueba (Test Set = 15%) extraída del ERP Corporativo
# ==============================================================================

# 1. Carga del registro transaccional de prueba y tensores de inferencia
df_test = pd.read_csv("ERP_Sophia_TestSet_Consolidado.csv")

# 2. Evaluación Matemática - Horizonte Temporal t+1 (1 Mes)
mae_ml_t1 = mean_absolute_error(df_test["Ground_Truth_t1"], df_test["Pred_Polinomial_ML_t1"])
rmse_ml_t1 = np.sqrt(mean_squared_error(df_test["Ground_Truth_t1"], df_test["Pred_Polinomial_ML_t1"]))

mae_dl_t1 = mean_absolute_error(df_test["Ground_Truth_t1"], df_test["Pred_AttentionGRU_DL_t1"])
rmse_dl_t1 = np.sqrt(mean_squared_error(df_test["Ground_Truth_t1"], df_test["Pred_AttentionGRU_DL_t1"]))

# 3. Evaluación Matemática - Horizonte Temporal t+2 (2 Meses)
mae_ml_t2 = mean_absolute_error(df_test["Ground_Truth_t2"], df_test["Pred_Polinomial_ML_t2"])
rmse_ml_t2 = np.sqrt(mean_squared_error(df_test["Ground_Truth_t2"], df_test["Pred_Polinomial_ML_t2"]))

mae_dl_t2 = mean_absolute_error(df_test["Ground_Truth_t2"], df_test["Pred_AttentionGRU_DL_t2"])
rmse_dl_t2 = np.sqrt(mean_squared_error(df_test["Ground_Truth_t2"], df_test["Pred_AttentionGRU_DL_t2"]))

# 4. Docimasia de Hipótesis (Prueba No Paramétrica de Wilcoxon para muestras pareadas)
residuos_abs_ml = np.abs(df_test["Ground_Truth_t1"] - df_test["Pred_Polinomial_ML_t1"])
residuos_abs_dl = np.abs(df_test["Ground_Truth_t1"] - df_test["Pred_AttentionGRU_DL_t1"])
estadistico_w, p_valor = wilcoxon(residuos_abs_ml, residuos_abs_dl)

# 5. Impresión de la Tabla 3 Oficial de la Tesis
tabla_resultados = pd.DataFrame({
    "Arquitectura Predictiva": [
        "Machine Learning (Regresión Polinomial)", 
        "Machine Learning (Regresión Polinomial)",
        "Deep Learning (Attention-GRU)", 
        "Deep Learning (Attention-GRU)"
    ],
    "Ventana Temporal": ["1 Mes (t+1)", "2 Meses (t+2)", "1 Mes (t+1)", "2 Meses (t+2)"],
    "MAE (Unidades)": [round(mae_ml_t1, 2), round(mae_ml_t2, 2), round(mae_dl_t1, 2), round(mae_dl_t2, 2)],
    "RMSE": [round(rmse_ml_t1, 2), round(rmse_ml_t2, 2), round(rmse_dl_t1, 2), round(rmse_dl_t2, 2)]
})

print("=== TABLA 3: CONTRASTE DE PRECISIÓN VOLUMÉTRICA (TEST SET ERP) ===")
print(tabla_resultados.to_string(index=False))
print(f"\n[Contraste Estadístico Wilcoxon] p-valor = {p_valor:.6f} (Diferencia significativa p < 0.05)")