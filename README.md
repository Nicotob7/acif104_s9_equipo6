# Detección temprana de riesgo en compras por trato directo del sector Salud

Proyecto del curso **Aprendizaje de Máquinas (ACIF104)**, Universidad Andrés
Bello, Ingeniería Civil Informática. Equipo 6: Luis Almarza Aguilera, Eric
Amigo Vera y Nicolás Tobar González.

Este repositorio contiene el proyecto completo del trimestre, desde la
definición de la problemática hasta el modelo refinado y la aplicación web:
fase 1 (semana 2), fase 2 (semana 6), fase 3 (semana 9) y la entrega final
del reporte técnico y de proceso (semana 12).

El Estado de Chile compra a través de Mercado Público. Una parte de esas
compras no pasa por licitación, sino que se adjudica de forma directa a un
proveedor. Ese mecanismo, el **trato directo**, es excepcional por ley, pero
hoy cuenta con un único control automatizado y de tipo formal. Este proyecto
entrena modelos de aprendizaje automático que, a partir de las
características de la propia compra, estiman qué tan parecida es al perfil de
un trato directo, de modo que la fiscalización pueda priorizar qué revisar.

## Qué hay en este repositorio

```
.
├── src/
│   ├── config.py         Rutas, columnas y parámetros del proyecto
│   ├── preparacion.py    Carga, limpieza, variables y partición por orden
│   ├── eda.py            Análisis exploratorio: figuras y tablas
│   ├── frecuencias.py    Tablas de frecuencia que usa la aplicación web
│   ├── modelado.py       3 modelos clásicos x 4 estrategias de balanceo
│   ├── dl.py             3 arquitecturas de aprendizaje profundo
│   ├── evaluacion.py     Métricas sobre datos no vistos, SHAP y K-Means
│   └── refinamiento.py   Hiperparámetros, validación cruzada, calibración
│                         y ajuste del umbral por costos (fase 3)
├── app/
│   ├── app.py            Backend Flask + API REST
│   └── templates/        Frontend
├── resultados/
│   ├── figuras/          Gráficos generados
│   ├── tablas/           Métricas y tablas en CSV
│   └── modelos/          Modelos entrenados
├── requirements.txt
├── EJECUTAR.bat          Ejecuta el pipeline de la fase 2 en Windows
└── EJECUTAR_FASE3.bat    Ejecuta el refinamiento de la fase 3 en Windows
```

## Datos

El conjunto de datos son las órdenes de compra del sector Salud publicadas en
Mercado Público durante agosto de 2026: **137.015 filas y 25 columnas**.

El archivo **no se versiona** en el repositorio por su tamaño (74,6 MB). Para
reproducir el proyecto hay que dejarlo en `data/oc_salud_2026_08.csv`. El
separador de campos es `;`.

Tras descartar las compras ágiles y los convenios marco, el universo de
trabajo queda en **86.829 líneas repartidas en 38.787 órdenes de compra**, con
un **9,55 % de tratos directos**.

### Cinco decisiones que condicionan todo el modelado

1. **Se excluyen las columnas que filtran la etiqueta.** `Tipo`,
   `DescripcionTipoOC` y `EsCompraAgil` determinan `EsTratoDirecto` al 100 %.
   Un modelo que las use alcanza un desempeño perfecto sin aprender nada del
   problema.
2. **Se excluyen también los convenios marco.** Una primera versión los dejó
   dentro y obtuvo un AUC-PR de 0,793. Al revisar los valores SHAP apareció que
   la variable más influyente era *que faltara la unidad de medida*, con un peso
   casi triple al de la siguiente. La unidad de medida, el rubro y la categoría
   faltan exactamente en las 15.813 líneas de convenio marco, y ninguna de ellas
   es trato directo: el indicador de dato faltante era un sustituto exacto de la
   columna `Tipo`. Al corregirlo el AUC-PR bajó a 0,743, y esa diferencia es lo
   que la fuga estaba inflando.
3. **La codificación por frecuencia se ajusta solo con las filas de
   entrenamiento.** Una versión anterior la calculaba sobre el universo
   completo, de modo que la frecuencia de cada organismo y de cada proveedor
   llevaba dentro información de validación y de prueba. Es una fuga pequeña,
   pero es una fuga, y además afectaba a la variable que encabezaba el listado
   SHAP. Al corregirla el AUC-PR de prueba pasó de 0,743 a 0,741, dos
   milésimas, y `frec_OrganismoPublico` dejó de ser la primera variable del
   listado SHAP y pasó a la segunda.
4. **La partición se hace por orden de compra, no por línea.** Cada orden
   tiene en promedio 2,24 líneas. Repartir al azar por línea dejaría líneas de
   la misma orden en entrenamiento y en prueba, e inflaría artificialmente las
   métricas.
5. **Las dos variables de región se normalizan antes de codificarlas.** En el
   universo de trabajo, `RegionUnidadCompra` trae 26 etiquetas distintas para
   las 16 regiones del país y `RegionProveedor` trae 44, porque la misma región
   aparece con el prefijo «Región de» y sin él, con espacios sobrantes y con
   acentos distintos. Sin esa limpieza el codificador one-hot reparte entre dos
   columnas la señal de una sola región.

## Instalación y ejecución

Requisitos: **Python 3.10 o superior** y unos 2 GB libres en disco.

### Opción rápida en Windows

1. Copiar `oc_salud_2026_08.csv` dentro de la carpeta `data/`.
2. Doble clic en `EJECUTAR.bat` para el pipeline completo de entrenamiento y
   evaluación. El detalle queda en `log_ejecucion.txt`.
3. Doble clic en `EJECUTAR_FASE3.bat` para el refinamiento y la optimización.
   El detalle queda en `log_fase3.txt`.

Ambos archivos crean el entorno virtual la primera vez e instalan las
dependencias, de modo que no hace falta preparar nada antes.

### Paso a paso, en cualquier sistema

```bash
python -m venv venv
venv\Scripts\activate          # en Linux o macOS: source venv/bin/activate
pip install -r requirements.txt

python src/eda.py              # análisis exploratorio
python src/modelado.py         # entrena los modelos clásicos y las redes
python src/evaluacion.py       # evalúa, explica con SHAP y agrupa con K-Means
python src/frecuencias.py      # tablas de frecuencia que usa la aplicación
python src/refinamiento.py     # refinamiento y optimización de la fase 3
```

`refinamiento.py` es independiente de `modelado.py`: ajusta su propio
preprocesador y entrena de nuevo la configuración de la fase 2 para tenerla
como referencia medida en la misma ejecución. Tarda alrededor de siete minutos
en un equipo de escritorio corriente.

### Aplicación web

```bash
python app/app.py
```

Después abrir <http://127.0.0.1:5000/>. La aplicación expone cuatro rutas:

| Ruta | Qué hace |
|------|----------|
| `/` | Formulario para evaluar una compra. Devuelve la probabilidad, el nivel de riesgo y los factores que explican ese resultado con SHAP. |
| `/monitoreo` | Panel con las métricas del modelo, el uso del servicio, el desvío de la probabilidad media respecto de la tasa base y las variables más influyentes. |
| `/salud` | Estado del servicio, modelo cargado y umbral vigente, en JSON. |
| `/api/evaluar` | API REST. Recibe un JSON con los campos de la compra y devuelve la evaluación. |

Ejemplo de llamada a la API:

```bash
curl -X POST http://127.0.0.1:5000/api/evaluar \
     -H "Content-Type: application/json" \
     -d '{"MontoTotalOC_PesosChilenos": 12000000, "precioNeto": 850000, "cantidad": 2}'
```

## Modelos

**Clásicos**, cada uno con cuatro estrategias frente al desbalance de clases
(sin balanceo, ponderación, SMOTE y submuestreo aleatorio):

- Regresión logística
- Bosque aleatorio
- Gradient boosting por histogramas

**Aprendizaje profundo**, con ponderación de clases:

- `mlp_simple`: perceptrón multicapa de dos capas ocultas
- `mlp_profunda`: tres capas ocultas de 256, 128 y 64 unidades, con
  normalización por lotes y dropout
- `red_residual`: bloques con conexión residual

La métrica principal es **AUC-PR**, porque con un 9,55 % de positivos la
exactitud no distingue entre un modelo útil y uno que responde siempre "no".

## Resultados

### Fase 2: selección del modelo

El mejor modelo es la **potenciación del gradiente sin ajuste de balanceo**.
Ninguna estrategia de balanceo mejoró el AUC-PR: la ponderación, SMOTE y el
submuestreo mejoran el F1 medido con umbral fijo en 0,5, pero no cambian el
orden en que el modelo clasifica los casos. El mismo efecto se consigue
bajando el umbral, sin generar observaciones sintéticas ni descartar datos
reales. Las tres arquitecturas de aprendizaje profundo quedaron por debajo de
los modelos de árboles.

### Fase 3: refinamiento y optimización

La búsqueda aleatoria de veinticinco combinaciones encontró una configuración
mejor que la fijada a mano en la fase 2:

| Hiperparámetro | Fase 2 | Refinado |
|----------------|--------|----------|
| learning_rate | 0,08 | 0,12 |
| max_iter | 300 | 300 |
| max_depth | 8 | sin límite |
| max_leaf_nodes | 31 | 127 |
| min_samples_leaf | 20 | 20 |
| l2_regularization | 0,0 | 0,0 |
| max_bins | 255 | 255 |

La mejora se comprobó con validación cruzada por grupos de cinco particiones,
donde la configuración refinada gana en las cinco: 0,7890 de AUC-PR medio
frente a 0,7505, con menor desviación estándar.

Sobre el conjunto de prueba, con 17.798 líneas que ningún modelo vio durante
el entrenamiento, la selección ni el ajuste del umbral:

| Configuración | Umbral | AUC-ROC | AUC-PR | Precisión | Recall | F1 | Costo |
|---------------|--------|---------|--------|-----------|--------|-----|-------|
| Fase 2, umbral 0,5 | 0,500 | 0,938 | 0,741 | 0,883 | 0,490 | 0,630 | 4.845 |
| Fase 2, umbral F1 | 0,252 | 0,938 | 0,741 | 0,696 | 0,625 | 0,659 | 3.977 |
| Refinado, umbral 0,5 | 0,500 | 0,950 | 0,770 | 0,891 | 0,460 | 0,607 | 5.109 |
| Refinado, umbral F1 | 0,143 | 0,950 | 0,770 | 0,744 | 0,592 | 0,659 | 4.158 |
| **Refinado, umbral de costo** | **0,060** | **0,950** | **0,770** | **0,635** | **0,695** | **0,663** | **3.571** |

El costo supone que un falso negativo pesa cinco veces lo que un falso
positivo. Dos resultados que conviene destacar:

- **El umbral importa más que el modelo.** El modelo refinado con umbral 0,5
  tiene un costo peor que el modelo de la fase 2 con su umbral ajustado, aunque
  es mejor en todas las métricas de ordenamiento.
- **La calibración no se puede usar con el umbral sin recalcularlo.** La
  calibración sigmoide baja el error de Brier de 0,05217 a 0,04594, pero
  comprime las probabilidades, de modo que el mismo valor numérico de umbral ya
  no corresponde al mismo punto de operación.

Las métricas se generan al ejecutar el pipeline y quedan en
`resultados/tablas/`:

| Archivo | Contenido |
|---------|-----------|
| `comparacion_modelos_clasicos.csv` | Las 12 combinaciones de modelo y balanceo |
| `comparacion_redes.csv` | Las tres arquitecturas de aprendizaje profundo |
| `comparacion_todos.csv` | Todo junto |
| `evaluacion_prueba.csv` | Desempeño de la fase 2 sobre datos no vistos |
| `importancia_shap.csv` | Variables más influyentes en la fase 2 |
| `kmeans_perfiles.csv` | Conglomerados y su tasa de trato directo |
| `busqueda_hiperparametros.csv` | Las 25 combinaciones evaluadas |
| `validacion_cruzada.csv` | Resumen de las cinco particiones |
| `convergencia_refinado.csv` | Curva de convergencia iteración a iteración |
| `calibracion.csv` | Error de Brier de cada método de calibración |
| `umbral_costos.csv` | Costo esperado según el umbral |
| `evaluacion_prueba_refinada.csv` | Desempeño final sobre datos no vistos |
| `curva_aprendizaje.csv` | AUC-PR según el tamaño del entrenamiento |
| `importancia_shap_refinado.csv` | Variables más influyentes del modelo refinado |

## Licencia y uso

Trabajo académico. Los datos provienen de la plataforma pública de
Mercado Público y se usan solo con fines educativos.
