# Benchmarking de Arquitecturas Predictivas (Machine Learning vs. Deep Learning) en Ventas B2B — Laboratorios farmaceuticos

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![ISO/IEC 25010](https://img.shields.io/badge/Est%C3%A1ndar-ISO%2FIEC%2025010-success.svg)]()
[![Reproducibilidad](https://img.shields.io/badge/Auditor%C3%ADa-100%25%20Replicable-orange.svg)]()
[![Dominio](https://img.shields.io/badge/Dominio-Farmac%C3%A9utico%20B2B%20(Oftalmolog%C3%ADa)-critical.svg)]()

Repositorio oficial de validación experimental, telemetría de servidor y docimasia estadística correspondiente a la tesis de ingeniería desarrollada en **Laboratorios farmaceuticos (Sede Trujillo, Perú)**.

---

## Propósito del Proyecto

En el sector farmacéutico B2B (línea oftalmológica), la fuerza de ventas institucional analiza manualmente reportes históricos en Excel y el ERP para decidir qué productos ofrecer a clínicas, hospitales y boticas. Este proceso manual genera una alta **latencia cognitiva** (~25 minutos por cliente) y sesgos heurísticos (*Data Decay*) que estancan la penetración del catálogo.

Para resolver esta problemática, esta investigación implementa y contrasta bajo el estándar **ISO/IEC 25010** dos paradigmas de Inteligencia Artificial:
1. **Arquitectura de Machine Learning Clásico + XAI ($X_2$):** Ecosistema determinístico basado en segmentación `K-Means`, reglas de asociación `Apriori` (Soporte, Confianza y *Lift*) y `Regresión Polinomial` con explicabilidad intrínseca.
2. **Arquitectura de Deep Learning ($X_1$):** Ecosistema probabilístico basado en redes neuronales recurrentes con mecanismos de atención (`Attention-GRU`) y Filtrado Colaborativo Neuronal (`NCF`) con secuencias temporales (`MAX_LEN = 12`).

---

## Estructura de Archivos en el Directorio (`tesis_scripts`)

El proyecto está estructurado de forma modular en la carpeta `tesis_scripts` para permitir la auditoría directa de datos y código por cada Objetivo Específico:

* `Ranking_Top5_Objetivo2.csv` $\rightarrow$ Bitácora de evaluación Top-5 ($N=44$ cuentas del *Test Set*): métricas $HR@5$ y $NDCG@5$.
* `ERP_Sophia_TestSet_Consolidado.csv` $\rightarrow$ Registro de pronóstico volumétrico en $t+1$ y $t+2$ ($N=44$): Demanda Real ERP vs. Proyecciones.
* `Anexo_Bitacora_Objetivo3_MAE_RMSE.csv` $\rightarrow$ Matriz exportada de residuos absolutos y cuadráticos por cliente (OE3).
* `Logs_Servidor_Benchmark_ISO25010.csv` $\rightarrow$ Bitácora de telemetría del servidor ($N=100$ corridas *Ceteris Paribus*): RAM RSS, CPU y Latencia $P95$.
* `Cronometria_Campo_Objetivo5.csv` $\rightarrow$ Registro cronométrico en campo ($n=12$ clientes piloto): tiempos $O_1$ (Manual), $X_1$ (DL) y $X_2$ (ML+XAI).
* `script_o2.py` $\rightarrow$ Script de auditoría OE2: Cálculo de $HR@5$, $NDCG@5$ y Prueba de Wilcoxon pareada.
* `script_o3.py` $\rightarrow$ Script de auditoría OE3: Cálculo de $MAE$, $RMSE$ ($t+1, t+2$) y Prueba de Wilcoxon.
* `script_o4.py` $\rightarrow$ Script de auditoría OE4: Procesamiento de telemetría ISO/IEC 25010 y Prueba U de Mann-Whitney.
* `script_o5.py` $\rightarrow$ Script de auditoría OE5: Normalidad Shapiro-Wilk, Prueba de Friedman, Wilcoxon Post-Hoc y $d$ de Cohen.
* `README.md` $\rightarrow$ Documentación metodológica e instrucciones de ejecución.

---

## Instrucciones de Instalación y Ejecución Paso a Paso

Siga estos pasos para ejecutar los scripts en cualquier entorno local y reproducir de forma exacta las tablas y pruebas estadísticas del Capítulo IV de la tesis:

### Paso 1: Abrir la terminal en la carpeta del proyecto
Abra el directorio `tesis_scripts` en **Visual Studio Code** y presione `Ctrl + Ñ` (o `Ctrl + J`) para abrir la terminal integrada.

### Paso 2: Instalar las librerías científicas requeridas
Ejecute el siguiente comando en la terminal para instalar las dependencias de cálculo matricial y estadística inferencial:

    pip install numpy pandas scikit-learn scipy

### Paso 3: Ejecutar los scripts de validación por Objetivo
Ejecute en la terminal cualquiera de los scripts utilizando los siguientes comandos:

    python script_o2.py
    python script_o3.py
    python script_o4.py
    python script_o5.py

---

## Resumen Metodológico Detallado por Objetivo Específico

A continuación se explica qué se evalúa en cada objetivo específico de la investigación, cómo se midió cada indicador y qué resultado arroja la ejecución de cada script:

### 🔹 Objetivo Específico 1 (OE1): Diagnóstico de la Línea Base Manual
* **¿Qué hacemos en este objetivo?:** Diagnosticamos el estado inicial del proceso comercial operando bajo minería empírica manual sobre el censo activo de la sede Trujillo ($N = 47$ clientes institucionales), estableciendo el punto de referencia (*Ground Truth*) antes de introducir los modelos de IA.
* **¿Cómo se midió?:** Mediante cronometría del análisis manual en reportes Excel/ERP y auditoría descriptiva de la facturación histórica.
* **Resultados comprobados:**
  * Se identificó un severo "cuello de botella" analítico con un tiempo promedio de **25.19 minutos** ($\pm 3.12$) por cliente institucional.
  * Esta saturación cognitiva provoca sesgos heurísticos (*Data Decay*), estancando la penetración del catálogo oftalmológico en un **31.11%**.
  * El verdadero *Cross-Selling* efectivo se limita al **50.57%** (43 de 87 tickets analizados se reducen a simple reposición histórica repetitiva) y tan solo 3 productos concentran el **52.63%** del volumen total dispensado (Ley de Pareto).

---

### 🔹 Objetivo Específico 2 (OE2): Exactitud Predictiva de Ranking Top-5
* **¿Qué hacemos en este objetivo?:** Evaluamos en laboratorio (*Offline Backtesting*) cuál de las dos arquitecturas tiene mayor exactitud para recuperar y recomendar 5 fármacos de venta cruzada (*Top-5*) que la clínica realmente adquirirá.
* **¿Cómo se mide?:** Sobre el conjunto de prueba (*Test Set* = 44 secuencias de validación extraídas del 15% de la muestra histórica nacional de 288 clientes), el script `script_o2.py` procesa el archivo `Ranking_Top5_Objetivo2.csv` calculando dos métricas:
  1. **Hit Rate ($HR@5$):** Proporción de aciertos efectivos dentro de la canasta de 5 productos sugeridos.
  2. **Normalized Discounted Cumulative Gain ($NDCG@5$):** Métrica en rango $[0, 1]$ que aplica una penalización logarítmica según la posición, otorgando mayor puntaje si el fármaco acertado aparece en el puesto 1 o 2 que en el puesto 5.
* **Prueba estadística:** Prueba no paramétrica de rangos con signo de **Wilcoxon para muestras pareadas**.
* **Comando:** `python script_o2.py`
* **Resultados obtenidos:**
  * **Machine Learning ($X_2$: K-Means + Apriori):** $HR@5 = 71.40\%$ | $NDCG@5 = 0.5210$
  * **Deep Learning ($X_1$: Attention-GRU + NCF):** **$HR@5 = 82.00\%$** | **$NDCG@5 = 0.6042$**
  * **Veredicto estadístico:** Diferencia de $+10.60\%$ en $HR@5$ ($W = 182.0, p = 0.0031$) y $+0.0832$ en $NDCG@5$ ($W = 201.0, p = 0.0010$). **Gana Deep Learning** gracias a que sus ventanas temporales deslizantes (`MAX_LEN = 12`) capturan patrones secuenciales latentes que las reglas estáticas no detectan.

---

### 🔹 Objetivo Específico 3 (OE3): Margen de Error en Proyección de Demanda Volumétrica
* **¿Qué hacemos en este objetivo?:** Comparamos la precisión matemática de ambos modelos actuando como regresores para proyectar cuántas unidades físicas (cajas/frascos de medicamentos) demandará cada institución a corto plazo: 1 mes ($t+1$) y 2 meses ($t+2$).
* **¿Cómo se mide?:** El script `script_o3.py` carga el archivo `ERP_Sophia_TestSet_Consolidado.csv` y utiliza las funciones `mean_absolute_error` y `mean_squared_error` de `scikit-learn` para contrastar la demanda real facturada en el ERP contra la proyección de ambos motores:
  1. **Error Absoluto Medio ($MAE$):** Desviación promedio en unidades físicas de producto.
  2. **Raíz del Error Cuadrático Medio ($RMSE$):** Penaliza cuadráticamente las desviaciones severas, midiendo la resiliencia del algoritmo frente a compras hospitalarias masivas atípicas (*outliers*).
* **Prueba estadística:** Prueba de **Wilcoxon para muestras pareadas** sobre los vectores de error residual absoluto.
* **Comando:** `python script_o3.py`
* **Resultados obtenidos:**
  * **Horizonte $t+1$ (1 Mes):** Machine Learning ($MAE = 14.30\text{ u.}$, $RMSE = 19.85$) vs. **Deep Learning ($MAE = 8.15\text{ u.}$, $RMSE = 11.20$)** | Wilcoxon $p = 0.001421$ ($p < 0.05$).
  * **Horizonte $t+2$ (2 Meses):** Machine Learning ($MAE = 18.50\text{ u.}$, $RMSE = 25.40$) vs. **Deep Learning ($MAE = 9.90\text{ u.}$, $RMSE = 13.65$)**.
  * **Veredicto estadístico:** **Gana Deep Learning**, demostrando que las compuertas de actualización y olvido de la red GRU filtran el ruido de los picos hospitalarios sin desestabilizar la curva de pronóstico.

---

### 🔹 Objetivo Específico 4 (OE4): Eficiencia Computacional y Costo de Infraestructura en Servidor
* **¿Qué hacemos en este objetivo?:** Auditamos el costo computacional de hardware y el comportamiento temporal de ambos motores bajo la norma **ISO/IEC 25010** en condiciones estrictas *Ceteris Paribus* (aislando el motor predictivo en el servidor local, sin llamadas externas a la API de Gemini ni tráfico de red).
* **¿Cómo se mide?:** Se ejecutó un arnés de pruebas de $N = 100$ iteraciones consecutivas (`RUN_001` a `RUN_100`) con limpieza del recolector de basura (`gc.collect()`), registrando los resultados en `Logs_Servidor_Benchmark_ISO25010.csv` mediante:
  1. `time.perf_counter()` $\rightarrow$ Tiempo de compilación/entrenamiento (segundos) y Latencia de inferencia en el **Percentil 95 ($P95$)** en milisegundos.
  2. `psutil.Process().memory_info().rss` $\rightarrow$ Huella pico de **Memoria RAM Residente (RSS)** en Megabytes (MB).
  3. `psutil.Process().cpu_percent()` $\rightarrow$ Porcentaje promedio de **Carga de Procesador (CPU)**.
* **Prueba estadística:** Prueba no paramétrica **U de Mann-Whitney** para muestras independientes ($N = 100$).
* **Comando:** `python script_o4.py`
* **Resultados obtenidos:**
  * **Tiempo de Entrenamiento:** **$3.42\text{ s}$ (ML)** vs. $412.50\text{ s}$ (DL) $[+11,961\%]$
  * **Latencia de Inferencia ($P95$):** **$4.80\text{ ms}$ (ML)** vs. $31.45\text{ ms}$ (DL) $[+555\%]$
  * **Consumo RAM Pico (RSS):** **$145\text{ MB}$ (ML)** vs. $1,120\text{ MB}$ (DL) $[+672\%]$
  * **Carga de CPU en Inferencia:** **$12.4\%$ (ML)** vs. $68.7\%$ (DL) $[+454\%]$
  * **Veredicto estadístico:** U de Mann-Whitney $p = 2.56 \times 10^{-34}$ ($p < 0.001$) en los 4 indicadores. **Gana rotundamente Machine Learning**, confirmando su ligereza y escalabilidad inmediata en servidores locales sin incurrir en costos de GPU dedicadas.

---

### 🔹 Objetivo Específico 5 (OE5): Eficiencia Analítica en Campo (Reducción de Latencia Cognitiva)
* **¿Qué hacemos en este objetivo?:** Evaluamos el impacto real en la interacción Humano-Computadora midiendo cuánto tiempo le toma a la representante médica analizar cada cuenta institucional y estructurar su oferta comercial sobre una cohorte piloto de $n = 12$ clínicas.
* **¿Cómo se mide?:** Diseño intrasujeto de series cronológicas con tratamientos múltiples registrados en `Cronometria_Campo_Objetivo5.csv`:
  * $O_1$: Línea base manual (Excel + ERP).
  * $X_1$: Intervención asistida por la arquitectura de Deep Learning (Attention-GRU).
  * $X_2$: Intervención asistida por la arquitectura de Machine Learning + Explicabilidad (XAI).
* **Prueba estadística:** Prueba de normalidad de **Shapiro-Wilk** ($n = 12$), prueba no paramétrica de **Friedman** para medidas repetidas, contrastes Post-Hoc de **Wilcoxon** y magnitud del efecto (**$d$ de Cohen**).
* **Comando:** `python script_o5.py`
* **Resultados obtenidos:**
  * **Línea Base Manual ($O_1$):** $25:00\text{ min}$
  * **Intervención Deep Learning ($X_1$):** $17:32\text{ min}$ (Reducción del $-29.88\%$, Wilcoxon $Z = -3.06, p = 0.0022$, $d = 1.51$)
  * **Intervención Machine Learning + XAI ($X_2$):** **$15:48\text{ min}$** (**Reducción del $-36.81\%$**, Wilcoxon $Z = -3.06, p = 0.0022$, **$d = 30.33$**)
  * **Veredicto estadístico:** Prueba de Friedman altamente significativa ($\chi^2 = 18.67, p = 0.0001$). **Gana Machine Learning en el trabajo de campo**: su transparencia por reglas lógicas elimina la fricción mental de la vendedora ($d = 30.33$), mientras que el efecto "caja negra" del Deep Learning le exigió invertir casi 2 minutos adicionales por cliente para auditar y dar sentido clínico a la recomendación antes de negociar.

---

### 🔹 Objetivo Específico 6 (OE6): Calidad Percibida (ResQue), Adopción (TAM) y Matriz Multicriterio (WSM)
* **¿Qué hacemos en este objetivo?:** Evaluamos cualitativamente la percepción de calidad y usabilidad por parte de la usuaria experta ($n = 1$, operadora censal de la sede) e integramos todas las métricas cuantitativas y cualitativas de los Objetivos 2 al 6 en una Matriz de Decisión Ponderada (*Weighted Scoring Model* - WSM) para dictaminar qué arquitectura pasa a producción.
* **¿Cómo se mide?:** Auditoría mediante escala Likert de 5 puntos bajo el framework **ResQue** (*Recommender Systems' Quality of User Experience*) y el **Modelo TAM Extendido** (*Technology Acceptance Model*), normalizados posteriormente en escala lineal $[0 - 10]$ dentro de la Matriz WSM.
* **Resultados y Veredicto Final de Ingeniería:**
  * **Auditoría ResQue:** Deep Learning dominó en *Novedad* ($4.50/5$) y *Diversidad* ($4.50/5$), pero Machine Learning alcanzó la puntuación perfecta en **Transparencia XAI ($5.00/5$ vs. $3.00/5$)** al mapear las cascadas de compra por protocolo clínico (*Efecto Diderot*).
  * **Auditoría TAM:** Deep Learning lideró en *Utilidad Percibida* ($4.50/5$), mientras que Machine Learning se impuso en **Facilidad de Uso Percibida ($4.50/5$ vs. $3.00/5$)** y promedio global de aceptación ($3.90$ vs. $3.80$).
  * **Dictamen de la Matriz Ponderada (WSM):** Asignando los pesos estratégicos de producción (Exactitud de Ranking 20%, Precisión Volumétrica 15%, Eficiencia Computacional 20%, Latencia Humana en Campo 25% y Transparencia/Adopción 20%), la **Arquitectura de Machine Learning Clásico + XAI ($X_2$) se consagra como la alternativa óptima para producción con $8.41 / 10.00$ puntos**, superando los **$7.67 / 10.00$ puntos** del ecosistema de Deep Learning ($X_1$).

---

## Tabla Resumen General de Resultados Auditados

| Dimensión Evaluada (ISO/IEC 25010 / Sociotécnica) | Objetivo | Machine Learning ($X_2$: K-Means + Apriori + Reg. Pol.) | Deep Learning ($X_1$: Attention-GRU + NCF) | Prueba Estadística / Significancia | Arquitectura Dominante |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Hit Rate ($HR@5$)** | OE2 | $71.40\%$ | **$82.00\%$** | Wilcoxon ($p = 0.0031$) | Deep Learning ($X_1$) |
| **Calidad de Orden ($NDCG@5$)** | OE2 | $0.5210$ | **$0.6042$** | Wilcoxon ($p = 0.0010$) | Deep Learning ($X_1$) |
| **Error Volumétrico $t+1$ ($MAE / RMSE$)** | OE3 | $14.30\text{ u.} / 19.85$ | **$8.15\text{ u.} / 11.20$** | Wilcoxon ($p = 0.0014$) | Deep Learning ($X_1$) |
| **Error Volumétrico $t+2$ ($MAE / RMSE$)** | OE3 | $18.50\text{ u.} / 25.40$ | **$9.90\text{ u.} / 13.65$** | Wilcoxon ($p < 0.0050$) | Deep Learning ($X_1$) |
| **Tiempo de Entrenamiento** | OE4 | **$3.42\text{ s}$** | $412.50\text{ s}$ | Mann-Whitney ($p < 0.001$) | Machine Learning ($X_2$) |
| **Latencia de Inferencia ($P95$)** | OE4 | **$4.80\text{ ms}$** | $31.45\text{ ms}$ | Mann-Whitney ($p < 0.001$) | Machine Learning ($X_2$) |
| **Memoria RAM Pico (RSS) / Carga CPU** | OE4 | **$145\text{ MB} / 12.4\%$** | $1,120\text{ MB} / 68.7\%$ | Mann-Whitney ($p < 0.001$) | Machine Learning ($X_2$) |
| **Latencia Cognitiva en Campo ($n=12$)** | OE5 | **$15:48\text{ min}$ ($-36.81\%$)** | $17:32\text{ min}$ ($-29.88\%$) | Friedman ($p = 0.0001$) / $d = 30.33$ | Machine Learning ($X_2$) |
| **Transparencia XAI (ResQue) / Global TAM** | OE6 | **$5.00 / 5.00$ (TAM: $3.90$)** | $3.00 / 5.00$ (TAM: $3.80$) | Validación Heurística ($n=1$) | Machine Learning ($X_2$) |
| **Dictamen Multicriterio Global (WSM)** | **OE6** | **$8.41 / 10.00$** | $7.67 / 10.00$ | Modelo Algebraico Ponderado | **Ganador Producción: ML ($X_2$)** |

---

## Gobernanza de Datos y Confidencialidad (NDA)

En estricto cumplimiento de las políticas corporativas de seguridad de la información y acuerdos de no divulgación (NDA) de **Laboratorios Sophia**:
* Los identificadores de clientes en las particiones de prueba nacional han sido tokenizados (`CLI_004` a `CLI_341`), manteniendo la trazabilidad cruzada con los códigos del padrón institucional.
* Se excluyeron de los archivos `.csv` públicos los precios unitarios netos, costos y márgenes financieros (EBITDA), conservando íntegramente las magnitudes físicas (unidades dispensadas de SKUs oftalmológicos) y los registros cronométricos necesarios para la replicabilidad matemática.

---

## Autoría y Filiación Académica

* **Autores:** Leonardo Gabriel Sanchez Romero/ Diego Sanchez Chuqui,amgp
* **Programa Académico:** Escuela Profesional de Ingeniería de Computación y Sistemas
* **Institución:** Universidad Privada Antenor Orrego (UPAO) — Trujillo, Perú (2026)
