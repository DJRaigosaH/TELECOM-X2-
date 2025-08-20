# Proyecto de Modelado Predictivo para Evasión de Clientes - Telecom X

## Descripción

Este proyecto tiene como objetivo desarrollar modelos predictivos para anticipar la evasión de clientes (churn) en Telecom X. Utiliza los datos ya limpios y procesados del análisis exploratorio previo para entrenar modelos de machine learning. El código sigue las instrucciones detalladas en el documento "Actividad TELECOM X2.pdf".

La misión es crear un pipeline robusto para esta etapa inicial de modelado, permitiendo a la empresa anticiparse al problema de la cancelación.

## Estructura del Código

El código está estructurado siguiendo las acciones descritas en el documento "Actividad TELECOM X2.pdf":

1.  **Eliminación de Columnas Irrelevantes:** Se elimina la columna de identificación única (`ID_Cliente`) que no aporta valor al análisis predictivo.
2.  **Encoding:** Se aplica One-Hot Encoding a todas las variables categóricas restantes para hacerlas compatibles con los algoritmos de machine learning.
3.  **Verificación de la Proporción de Cancelación (Churn):** Se calcula la proporción de clientes que cancelaron para evaluar el balanceo de clases.
4.  **Balanceo de Clases:** Se evalúa la necesidad de técnicas de balanceo (como SMOTE), identificando el desbalance presente (aprox. 26.5% de evasión).
5.  **Normalización o Estandarización:** Se implementa la estandarización de características dentro del pipeline del modelo que la requiere (Regresión Logística).
6.  **Correlación y Selección de Variables:**
    *   **Análisis de Correlación:** Se calcula la matriz de correlación y se identifican las variables más correlacionadas con la evasión.
    *   **Análisis Dirigido:** Se investiga específicamente la relación entre variables clave como `Meses_Contrato` y `Cargos_Totales` con la evasión, utilizando visualizaciones (boxplots).
7.  **Modelado Predictivo:**
    *   **Separación de Datos:** Se dividen los datos en conjuntos de entrenamiento (70%) y prueba (30%) usando `train_test_split` con estratificación.
    *   **Creación de Modelos:** Se entrenan dos modelos:
        *   **Regresión Logística:** Dentro de un `Pipeline` que incluye `StandardScaler`.
        *   **Random Forest:** Sin necesidad de escalar los datos.
    *   **Evaluación de los Modelos:** Se evalúan ambos modelos utilizando métricas como `Accuracy`, `Precisión`, `Recall`, `F1-score` y la `Matriz de Confusión`. Se compara su desempeño.
8.  **Interpretación y Conclusiones:**
    *   **Análisis de la Importancia de las Variables:** Se analiza la importancia de las variables para ambos modelos (coeficientes para Regresión Logística, importancia intrínseca para Random Forest). Se visualiza la importancia del Random Forest.
    *   **Conclusión:** Se genera un informe final que resume el proceso, los resultados, los factores más influyentes identificados por el modelo y las recomendaciones estratégicas para Telecom X.

## Dependencias

El código requiere las siguientes bibliotecas de Python:

*   `pandas`
*   `numpy`
*   `seaborn`
*   `matplotlib`
*   `scikit-learn` (sklearn)

## Uso

1.  **Preparación:** Asegúrate de tener instaladas las dependencias mencionadas.
2.  **DataFrame de Entrada:** El código asume que tienes un DataFrame `df` ya cargado y procesado por el análisis exploratorio previo (según "Actividad TELECOM X (Codigo Depurado).pdf"). Si ejecutas este código de forma independiente, debes cargar el DataFrame desde el archivo CSV generado en el paso anterior (`TelecomX_Datos_Depurados.csv`) o ejecutar primero el código de limpieza.
    ```python
    # Ejemplo de cómo cargar el DataFrame si es necesario
    # df = pd.read_csv("TelecomX_Datos_Depurados.csv")
    ```
3.  **Ejecución:** Copia y pega el código completo en tu entorno de Python (Jupyter Notebook, Google Colab, script `.py`) y ejecútalo.
4.  **Resultados:** El código imprimirá resultados en la consola y generará gráficos. Al finalizar, se mostrará un informe resumen con las conclusiones y recomendaciones.

## Problemas Comunes y Soluciones

*   **ImportError:** Si aparece un error de importación, verifica que todas las bibliotecas requeridas estén instaladas (`pip install pandas numpy seaborn matplotlib scikit-learn`).
*   **FileNotFoundError:** Si el código intenta cargar `TelecomX_Datos_Depurados.csv` y este no existe, asegúrate de haber ejecutado el análisis exploratorio previo o de proporcionar la ruta correcta al archivo.
*   **ConvergenceWarning (para Regresión Logística):** Aunque se han desactivado los warnings con `warnings.filterwarnings("ignore")`, si se requiere mayor precisión, se puede aumentar `max_iter` en `LogisticRegression`.
*   **Desbalanceo de Clases:** El código identifica el desbalance. Si el rendimiento del modelo en la clase minoritaria (evasión) no es satisfactorio, considera aplicar técnicas de balanceo como SMOTE antes de entrenar los modelos.

## Notas

*   El código está diseñado para trabajar con el DataFrame `df` resultante del análisis exploratorio previo, que debe tener las columnas ya renombradas (por ejemplo, `Evasion`, `Meses_Contrato`, `Cargos_Totales`, etc.).
*   Se han utilizado `Pipeline` y `ColumnTransformer` de `scikit-learn` para una mejor organización del preprocesamiento y entrenamiento del modelo de Regresión Logística.
*   La evaluación se centra en `F1-score` como métrica clave para comparar modelos, ya que es más robusta en datasets desbalanceados que la simple `Accuracy`.