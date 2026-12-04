# -*- coding: utf-8 -*-
"""
Refinamiento del modelo seleccionado en la fase 2.

La fase 2 dejó elegido el gradient boosting por histogramas, sin balanceo,
con los hiperparámetros que venían por defecto en nuestro primer script.
Esta etapa toma ese modelo como punto de partida y hace cuatro cosas:

1. Una búsqueda aleatoria de hiperparámetros evaluada sobre el conjunto de
   validación, que es el conjunto que existe justamente para esto.
2. Una validación cruzada por grupos del modelo ganador, para saber si la
   mejora se sostiene o si es el resultado de una partición afortunada.
3. Una calibración de las probabilidades, porque el sistema muestra al
   usuario un porcentaje de riesgo y ese número debe poder leerse como una
   probabilidad y no solo como un orden.
4. Un ajuste del umbral de decisión con dos criterios: el F1 y un criterio
   de costos que penaliza más dejar pasar un caso que revisar uno de más.

Se ejecuta después de modelado.py:

    python src/refinamiento.py
"""
import json
import sys
import time
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
warnings.filterwarnings('ignore')

import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import (average_precision_score, brier_score_loss,
                             confusion_matrix, precision_recall_curve,
                             roc_auc_score)
from sklearn.model_selection import GroupKFold

from config import COLUMNA_GRUPO, FIGURAS, MODELOS, SEMILLA, TABLAS
from modelado import construir_preprocesador
from preparacion import preparar

plt.rcParams.update({'figure.dpi': 130, 'font.size': 9,
                     'figure.autolayout': True})
AZUL, ROJO, VERDE, GRIS = '#1f4e79', '#c0392b', '#1e8449', '#7f8c8d'

# Cuántas combinaciones prueba la búsqueda aleatoria.
N_COMBINACIONES = 25

# Costo relativo de cada tipo de error. Dejar pasar una orden de riesgo
# cuesta más que revisar una que al final estaba bien, porque la revisión
# es trabajo de un analista y el caso omitido no se detecta nunca.
COSTO_FALSO_NEGATIVO = 5.0
COSTO_FALSO_POSITIVO = 1.0

# Hiperparámetros de la fase 2, que son la referencia a superar.
BASE = {'max_iter': 300, 'learning_rate': 0.08, 'max_depth': 8}

# Valores por defecto del estimador, para los hiperparámetros que en la
# fase 2 no tocamos.
DEFECTOS = {'max_leaf_nodes': 31, 'min_samples_leaf': 20,
            'l2_regularization': 0.0, 'max_bins': 255}

REJILLA = {
    'learning_rate': [0.02, 0.04, 0.06, 0.08, 0.12, 0.2],
    'max_iter': [200, 300, 500, 800],
    'max_depth': [4, 6, 8, 10, None],
    'max_leaf_nodes': [15, 31, 63, 127],
    'min_samples_leaf': [10, 20, 40, 80],
    'l2_regularization': [0.0, 0.1, 0.5, 1.0, 5.0],
    'max_bins': [128, 255],
}


def auc_pr(modelo, X, y):
    """Área bajo la curva precisión-recall, que es la métrica de la fase 2."""
    return average_precision_score(y, modelo.predict_proba(X)[:, 1])


def buscar_hiperparametros(Xt_ent, y_ent, Xt_val, y_val):
    """
    Búsqueda aleatoria sobre la rejilla, evaluada en validación.

    Se usa búsqueda aleatoria y no exhaustiva porque la rejilla completa
    tiene 9.600 combinaciones y cada ajuste toma del orden de veinte
    segundos, lo que daría más de cincuenta horas de cómputo.
    """
    azar = np.random.RandomState(SEMILLA)
    filas = []

    # La primera combinación evaluada es la de la fase 2, para tener la
    # referencia medida en la misma tabla y no de memoria.
    combinaciones = [dict(BASE)]
    vistas = {tuple(sorted(BASE.items()))}
    while len(combinaciones) < N_COMBINACIONES:
        candidata = {clave: valores[azar.randint(len(valores))]
                     for clave, valores in REJILLA.items()}
        firma = tuple(sorted(candidata.items(), key=lambda par: par[0]))
        if firma in vistas:
            continue
        vistas.add(firma)
        combinaciones.append(candidata)

    print('\nBúsqueda aleatoria de hiperparámetros (%d combinaciones)'
          % len(combinaciones))
    for numero, parametros in enumerate(combinaciones, start=1):
        inicio = time.time()
        modelo = HistGradientBoostingClassifier(random_state=SEMILLA,
                                                **parametros)
        modelo.fit(Xt_ent, y_ent)
        puntaje = auc_pr(modelo, Xt_val, y_val)
        fila = dict(parametros)
        fila.update({'n': numero, 'auc_pr_validacion': puntaje,
                     'segundos': round(time.time() - inicio, 1),
                     'origen': 'fase 2' if numero == 1 else 'busqueda'})
        filas.append(fila)
        print('  %2d/%d  AUC-PR=%.4f  lr=%-5s iter=%-4s prof=%-4s hojas=%-4s '
              'min_hoja=%-3s l2=%-4s bins=%-3s  (%.0fs)'
              % (numero, len(combinaciones), puntaje,
                 parametros['learning_rate'], parametros['max_iter'],
                 parametros['max_depth'], parametros.get('max_leaf_nodes', '-'),
                 parametros.get('min_samples_leaf', '-'),
                 parametros.get('l2_regularization', '-'),
                 parametros.get('max_bins', '-'), fila['segundos']))

    tabla = pd.DataFrame(filas)
    orden = ['n', 'origen', 'learning_rate', 'max_iter', 'max_depth',
             'max_leaf_nodes', 'min_samples_leaf', 'l2_regularization',
             'max_bins', 'auc_pr_validacion', 'segundos']
    tabla = tabla[[c for c in orden if c in tabla.columns]]
    tabla.sort_values('auc_pr_validacion', ascending=False, inplace=True)
    tabla.round(4).to_csv(TABLAS / 'busqueda_hiperparametros.csv',
                          index=False, encoding='utf-8')

    ganadora = tabla.iloc[0]
    mejores = {clave: (None if pd.isna(ganadora[clave]) else ganadora[clave])
               for clave in REJILLA if clave in tabla.columns}
    # La fila de la fase 2 no fija los cuatro hiperparámetros que entonces
    # quedaron por defecto, así que si esa fila gana hay que reponerlos.
    for clave, defecto in DEFECTOS.items():
        if mejores.get(clave) is None:
            mejores[clave] = defecto
    # Los enteros vuelven de la tabla como float y el estimador los rechaza.
    for clave in ('max_iter', 'max_depth', 'max_leaf_nodes',
                  'min_samples_leaf', 'max_bins'):
        if mejores.get(clave) is not None:
            mejores[clave] = int(mejores[clave])
    print('\n  Mejor combinación: AUC-PR=%.4f  %s'
          % (ganadora['auc_pr_validacion'], mejores))
    return tabla, mejores, float(tabla[tabla['origen'] == 'fase 2']
                                 ['auc_pr_validacion'].iloc[0])


def figura_busqueda(tabla):
    """Dibuja el resultado de la búsqueda ordenado de mayor a menor."""
    datos = tabla.sort_values('auc_pr_validacion', ascending=False)
    colores = [ROJO if origen == 'fase 2' else AZUL
               for origen in datos['origen']]
    fig, eje = plt.subplots(figsize=(7.2, 3.0))
    eje.bar(range(len(datos)), datos['auc_pr_validacion'], color=colores)
    referencia = datos[datos['origen'] == 'fase 2']['auc_pr_validacion'].iloc[0]
    eje.axhline(referencia, ls='--', lw=1, color=ROJO,
                label='Configuración de la fase 2 (%.4f)' % referencia)
    eje.set_ylim(min(datos['auc_pr_validacion']) * 0.97,
                 max(datos['auc_pr_validacion']) * 1.01)
    eje.set_xlabel('Combinaciones evaluadas, ordenadas por desempeño')
    eje.set_ylabel('AUC-PR en validación')
    eje.set_title('Búsqueda de hiperparámetros del gradient boosting')
    eje.legend(fontsize=7)
    fig.savefig(FIGURAS / 'fig12_busqueda_hiperparametros.png',
                bbox_inches='tight')
    plt.close(fig)
    print('  figura -> fig12_busqueda_hiperparametros.png')


def validacion_cruzada(X_ent_val, y_ent_val, grupos, mejores):
    """
    Valida la combinación ganadora con cinco particiones por orden de compra.

    Se usa GroupKFold y no KFold porque una orden de compra tiene varias
    líneas, y repartirlas entre partición de ajuste y de control dejaría
    líneas casi idénticas a ambos lados.
    """
    print('\nValidación cruzada por grupos (5 particiones)')
    separador = GroupKFold(n_splits=5)
    filas = []
    for numero, (pos_ajuste, pos_control) in enumerate(
            separador.split(X_ent_val, y_ent_val, groups=grupos), start=1):
        for etiqueta, parametros in [('fase 2', BASE), ('refinado', mejores)]:
            modelo = HistGradientBoostingClassifier(random_state=SEMILLA,
                                                    **parametros)
            modelo.fit(X_ent_val[pos_ajuste], y_ent_val[pos_ajuste])
            puntaje = auc_pr(modelo, X_ent_val[pos_control],
                             y_ent_val[pos_control])
            filas.append({'particion': numero, 'configuracion': etiqueta,
                          'auc_pr': puntaje})
            print('  partición %d  %-9s AUC-PR=%.4f' % (numero, etiqueta,
                                                        puntaje))

    tabla = pd.DataFrame(filas)
    resumen = tabla.groupby('configuracion')['auc_pr'].agg(
        ['mean', 'std', 'min', 'max']).reset_index()
    resumen.columns = ['configuracion', 'auc_pr_medio', 'desviacion',
                       'minimo', 'maximo']
    resumen.round(4).to_csv(TABLAS / 'validacion_cruzada.csv', index=False,
                            encoding='utf-8')
    print(resumen.round(4).to_string(index=False))
    return tabla, resumen


def curva_de_convergencia(Xt_ent, y_ent, mejores):
    """
    Guarda la curva de entrenamiento y de control del modelo refinado.

    El estimador reserva por su cuenta una fracción de los datos cuando se
    activa la parada temprana, y deja en train_score_ y validation_score_ la
    pérdida de cada iteración. Esa es la evidencia de convergencia.
    """
    parametros = dict(mejores)
    parametros.update({'early_stopping': True, 'validation_fraction': 0.15,
                       'n_iter_no_change': 30, 'tol': 1e-7})
    modelo = HistGradientBoostingClassifier(random_state=SEMILLA, **parametros)
    modelo.fit(Xt_ent, y_ent)

    historia = pd.DataFrame({
        'iteracion': np.arange(1, len(modelo.train_score_) + 1),
        'entrenamiento': modelo.train_score_,
        'control': modelo.validation_score_,
    })
    historia.round(5).to_csv(TABLAS / 'convergencia_refinado.csv',
                             index=False, encoding='utf-8')

    fig, eje = plt.subplots(figsize=(5.6, 3.0))
    eje.plot(historia['iteracion'], historia['entrenamiento'], color=AZUL,
             lw=1.4, label='Entrenamiento')
    eje.plot(historia['iteracion'], historia['control'], color=ROJO, lw=1.4,
             label='Control interno')
    eje.set_xlabel('Iteraciones de refuerzo')
    eje.set_ylabel('Log-verosimilitud (mayor es mejor)')
    eje.set_title('Convergencia del modelo refinado')
    eje.legend(fontsize=7)
    fig.savefig(FIGURAS / 'fig13_convergencia_refinado.png',
                bbox_inches='tight')
    plt.close(fig)
    print('\n  iteraciones hasta la parada temprana: %d'
          % len(modelo.train_score_))
    print('  figura -> fig13_convergencia_refinado.png')
    return len(modelo.train_score_)


def calibrar(modelo, Xt_val, y_val, Xt_prueba, y_prueba):
    """
    Calibra las probabilidades y compara antes y después.

    Se prueban los dos métodos habituales. El sigmoide ajusta una regresión
    logística sobre la salida del modelo y el isotónico una función escalonada
    creciente, que es más flexible pero necesita más datos.
    """
    print('\nCalibración de probabilidades')
    filas = []
    prob_cruda = modelo.predict_proba(Xt_prueba)[:, 1]
    filas.append({'metodo': 'sin calibrar',
                  'brier': brier_score_loss(y_prueba, prob_cruda),
                  'auc_pr': average_precision_score(y_prueba, prob_cruda),
                  'auc_roc': roc_auc_score(y_prueba, prob_cruda)})

    calibrados = {}
    for metodo in ('sigmoid', 'isotonic'):
        envoltorio = CalibratedClassifierCV(modelo, method=metodo, cv='prefit')
        envoltorio.fit(Xt_val, y_val)
        prob = envoltorio.predict_proba(Xt_prueba)[:, 1]
        calibrados[metodo] = (envoltorio, prob)
        filas.append({'metodo': metodo,
                      'brier': brier_score_loss(y_prueba, prob),
                      'auc_pr': average_precision_score(y_prueba, prob),
                      'auc_roc': roc_auc_score(y_prueba, prob)})

    tabla = pd.DataFrame(filas)
    tabla.round(5).to_csv(TABLAS / 'calibracion.csv', index=False,
                          encoding='utf-8')
    print(tabla.round(5).to_string(index=False))

    fig, eje = plt.subplots(figsize=(5.0, 3.4))
    eje.plot([0, 1], [0, 1], '--', color=GRIS, lw=1, label='Calibración ideal')
    for etiqueta, prob, color in [('Sin calibrar', prob_cruda, AZUL),
                                  ('Sigmoide', calibrados['sigmoid'][1], ROJO),
                                  ('Isotónica', calibrados['isotonic'][1],
                                   VERDE)]:
        real, estimada = calibration_curve(y_prueba, prob, n_bins=10,
                                           strategy='quantile')
        eje.plot(estimada, real, 'o-', ms=3, lw=1.3, color=color,
                 label=etiqueta)
    eje.set_xlabel('Probabilidad estimada')
    eje.set_ylabel('Frecuencia observada')
    eje.set_title('Diagrama de confiabilidad (conjunto de prueba)')
    eje.legend(fontsize=7)
    fig.savefig(FIGURAS / 'fig14_calibracion.png', bbox_inches='tight')
    plt.close(fig)
    print('  figura -> fig14_calibracion.png')

    mejor_metodo = tabla.sort_values('brier').iloc[0]['metodo']
    print('  menor error de Brier: %s' % mejor_metodo)
    return tabla, calibrados, mejor_metodo


def ajustar_umbral(y_val, prob_val):
    """
    Busca el umbral con dos criterios distintos sobre validación.

    El primero maximiza el F1 y es el que se usó en la fase 2. El segundo
    minimiza el costo esperado, suponiendo que omitir un caso de riesgo
    cuesta cinco veces lo que revisar uno que estaba bien.
    """
    precision, recall, cortes = precision_recall_curve(y_val, prob_val)
    f1 = np.divide(2 * precision * recall, precision + recall,
                   out=np.zeros_like(precision), where=(precision + recall) > 0)
    umbral_f1 = float(cortes[int(np.argmax(f1[:-1]))])

    candidatos = np.linspace(0.02, 0.95, 187)
    costos = []
    for corte in candidatos:
        prediccion = (prob_val >= corte).astype(int)
        vn, fp, fn, vp = confusion_matrix(y_val, prediccion).ravel()
        costos.append(fn * COSTO_FALSO_NEGATIVO + fp * COSTO_FALSO_POSITIVO)
    umbral_costo = float(candidatos[int(np.argmin(costos))])

    tabla = pd.DataFrame({'umbral': candidatos, 'costo_esperado': costos})
    tabla.round(4).to_csv(TABLAS / 'umbral_costos.csv', index=False,
                          encoding='utf-8')

    fig, eje = plt.subplots(figsize=(5.4, 3.0))
    eje.plot(candidatos, costos, color=AZUL, lw=1.5)
    eje.axvline(umbral_costo, ls='--', color=VERDE, lw=1.2,
                label='Mínimo costo (%.3f)' % umbral_costo)
    eje.axvline(umbral_f1, ls='--', color=ROJO, lw=1.2,
                label='Máximo F1 (%.3f)' % umbral_f1)
    eje.axvline(0.5, ls=':', color=GRIS, lw=1.2, label='Umbral 0,5')
    eje.set_xlabel('Umbral de decisión')
    eje.set_ylabel('Costo esperado en validación')
    eje.set_title('Elección del umbral con criterio de costos')
    eje.legend(fontsize=7)
    fig.savefig(FIGURAS / 'fig15_umbral_costos.png', bbox_inches='tight')
    plt.close(fig)
    print('\n  umbral que maximiza F1: %.3f' % umbral_f1)
    print('  umbral que minimiza el costo: %.3f' % umbral_costo)
    print('  figura -> fig15_umbral_costos.png')
    return umbral_f1, umbral_costo


def evaluar_en_prueba(configuraciones, y_prueba):
    """Arma la tabla final de desempeño sobre datos no vistos."""
    filas = []
    for etiqueta, probabilidad, umbral in configuraciones:
        prediccion = (probabilidad >= umbral).astype(int)
        vn, fp, fn, vp = confusion_matrix(y_prueba, prediccion).ravel()
        filas.append({
            'configuracion': etiqueta,
            'umbral': round(float(umbral), 3),
            'auc_roc': roc_auc_score(y_prueba, probabilidad),
            'auc_pr': average_precision_score(y_prueba, probabilidad),
            'precision': vp / max(vp + fp, 1),
            'recall': vp / max(vp + fn, 1),
            'f1': 2 * vp / max(2 * vp + fp + fn, 1),
            'costo': fn * COSTO_FALSO_NEGATIVO + fp * COSTO_FALSO_POSITIVO,
            'verdaderos_positivos': int(vp), 'falsos_positivos': int(fp),
            'falsos_negativos': int(fn), 'verdaderos_negativos': int(vn),
        })
    tabla = pd.DataFrame(filas)
    tabla.round(4).to_csv(TABLAS / 'evaluacion_prueba_refinada.csv',
                          index=False, encoding='utf-8')
    return tabla


def curva_de_aprendizaje(Xt_ent, y_ent, Xt_val, y_val, mejores):
    """
    Mide el desempeño con fracciones crecientes del conjunto de entrenamiento.

    Sirve para responder una pregunta concreta de la propuesta de mejoras:
    si la curva sigue subiendo al final, conseguir más meses de datos vale
    la pena; si ya está plana, el límite está en las variables y no en el
    tamaño de la muestra.
    """
    print('\nCurva de aprendizaje')
    azar = np.random.RandomState(SEMILLA)
    orden = azar.permutation(len(y_ent))
    filas = []
    for fraccion in (0.1, 0.25, 0.4, 0.6, 0.8, 1.0):
        corte = int(len(orden) * fraccion)
        pos = orden[:corte]
        modelo = HistGradientBoostingClassifier(random_state=SEMILLA,
                                                **mejores)
        modelo.fit(Xt_ent[pos], y_ent[pos])
        puntaje = auc_pr(modelo, Xt_val, y_val)
        filas.append({'fraccion': fraccion, 'filas': corte,
                      'auc_pr_validacion': puntaje})
        print('  %3.0f%%  %6d filas  AUC-PR=%.4f'
              % (fraccion * 100, corte, puntaje))

    tabla = pd.DataFrame(filas)
    tabla.round(4).to_csv(TABLAS / 'curva_aprendizaje.csv', index=False,
                          encoding='utf-8')

    fig, eje = plt.subplots(figsize=(5.4, 3.0))
    eje.plot(tabla['filas'], tabla['auc_pr_validacion'], 'o-', color=AZUL,
             lw=1.5, ms=4)
    eje.set_xlabel('Líneas usadas para entrenar')
    eje.set_ylabel('AUC-PR en validación')
    eje.set_title('Curva de aprendizaje del modelo refinado')
    fig.savefig(FIGURAS / 'fig16_curva_aprendizaje.png', bbox_inches='tight')
    plt.close(fig)
    print('  figura -> fig16_curva_aprendizaje.png')
    return tabla


def shap_refinado(modelo, preprocesador, Xt_prueba, X_prueba):
    """Recalcula la importancia con SHAP sobre el modelo ya refinado."""
    try:
        import shap
    except Exception as error:
        print('  AVISO: no se pudo importar SHAP:', error)
        return None
    print('\nValores SHAP del modelo refinado')
    try:
        nombres = list(preprocesador.get_feature_names_out())
    except Exception:
        nombres = ['v%d' % i for i in range(Xt_prueba.shape[1])]

    azar = np.random.RandomState(SEMILLA)
    posiciones = azar.choice(len(Xt_prueba), size=min(2000, len(Xt_prueba)),
                             replace=False)
    muestra = Xt_prueba[posiciones]
    explicador = shap.TreeExplainer(modelo)
    valores = explicador.shap_values(muestra)
    if isinstance(valores, list):
        valores = valores[1]
    if valores.ndim == 3:
        valores = valores[:, :, 1]

    importancia = pd.DataFrame({
        'variable': nombres[:valores.shape[1]],
        'shap_medio_abs': np.abs(valores).mean(axis=0),
    }).sort_values('shap_medio_abs', ascending=False)
    importancia.head(40).round(5).to_csv(
        TABLAS / 'importancia_shap_refinado.csv', index=False,
        encoding='utf-8')

    top = importancia.head(15).iloc[::-1]
    fig, eje = plt.subplots(figsize=(7.2, 3.8))
    eje.barh(range(len(top)), top['shap_medio_abs'], color=VERDE)
    eje.set_yticks(range(len(top)))
    eje.set_yticklabels([t.replace('num__', '').replace('cat__', '')[:46]
                         for t in top['variable']], fontsize=6.5)
    eje.set_xlabel('Valor SHAP medio absoluto')
    eje.set_title('Variables más influyentes en el modelo refinado')
    fig.savefig(FIGURAS / 'fig17_shap_refinado.png', bbox_inches='tight')
    plt.close(fig)
    print('  figura -> fig17_shap_refinado.png')
    print(importancia.head(10).round(4).to_string(index=False))
    return importancia


def main():
    print('=' * 72)
    print('REFINAMIENTO Y OPTIMIZACIÓN DEL MODELO SELECCIONADO (FASE 3)')
    print('=' * 72)

    partes = preparar()
    X_ent, y_ent = partes['X_entrena'], partes['y_entrena']
    X_val, y_val = partes['X_valida'], partes['y_valida']
    X_pru, y_pru = partes['X_prueba'], partes['y_prueba']
    for clave in ('entrena', 'valida', 'prueba'):
        y = partes['y_' + clave]
        print('  %-8s %6d filas  %5d positivos (%.2f%%)'
              % (clave, len(y), y.sum(), y.mean() * 100))

    preprocesador = construir_preprocesador(X_ent)
    Xt_ent = preprocesador.fit_transform(X_ent)
    Xt_val = preprocesador.transform(X_val)
    Xt_pru = preprocesador.transform(X_pru)
    print('  matriz de entrenamiento:', Xt_ent.shape)
    joblib.dump(preprocesador, MODELOS / 'preprocesador.joblib')

    y_ent_v, y_val_v, y_pru_v = y_ent.values, y_val.values, y_pru.values

    tabla_busqueda, mejores, auc_base = buscar_hiperparametros(
        Xt_ent, y_ent_v, Xt_val, y_val_v)
    figura_busqueda(tabla_busqueda)

    # Modelos de referencia y refinado, ajustados con los mismos datos.
    modelo_base = HistGradientBoostingClassifier(random_state=SEMILLA, **BASE)
    modelo_base.fit(Xt_ent, y_ent_v)
    modelo_refinado = HistGradientBoostingClassifier(random_state=SEMILLA,
                                                     **mejores)
    modelo_refinado.fit(Xt_ent, y_ent_v)
    joblib.dump(modelo_refinado, MODELOS / 'modelo_refinado.joblib')

    # Validación cruzada sobre entrenamiento y validación juntos.
    universo = partes['universo']
    indices = list(X_ent.index) + list(X_val.index)
    grupos = universo.loc[indices, COLUMNA_GRUPO].values
    Xt_ent_val = np.vstack([Xt_ent, Xt_val])
    y_ent_val = np.concatenate([y_ent_v, y_val_v])
    tabla_cv, resumen_cv = validacion_cruzada(Xt_ent_val, y_ent_val, grupos,
                                              mejores)

    iteraciones = curva_de_convergencia(Xt_ent, y_ent_v, mejores)

    tabla_cal, calibrados, metodo = calibrar(modelo_refinado, Xt_val, y_val_v,
                                             Xt_pru, y_pru_v)

    prob_val_refinada = modelo_refinado.predict_proba(Xt_val)[:, 1]
    umbral_f1, umbral_costo = ajustar_umbral(y_val_v, prob_val_refinada)

    prob_base = modelo_base.predict_proba(Xt_pru)[:, 1]
    prob_ref = modelo_refinado.predict_proba(Xt_pru)[:, 1]
    prob_cal = calibrados[metodo][1]

    umbral_fase2 = json.loads(
        (MODELOS / 'umbral.json').read_text(encoding='utf-8'))['umbral']

    tabla_final = evaluar_en_prueba([
        ('fase 2, umbral 0,5', prob_base, 0.5),
        ('fase 2, umbral ajustado', prob_base, umbral_fase2),
        ('refinado, umbral 0,5', prob_ref, 0.5),
        ('refinado, umbral F1', prob_ref, umbral_f1),
        ('refinado, umbral de costo', prob_ref, umbral_costo),
        ('refinado y calibrado, umbral de costo', prob_cal, umbral_costo),
    ], y_pru_v)
    print('\nDesempeño sobre el conjunto de prueba')
    print(tabla_final[['configuracion', 'umbral', 'auc_roc', 'auc_pr',
                       'precision', 'recall', 'f1',
                       'costo']].round(4).to_string(index=False))

    curva_de_aprendizaje(Xt_ent, y_ent_v, Xt_val, y_val_v, mejores)
    shap_refinado(modelo_refinado, preprocesador, Xt_pru, X_pru)

    resumen = {
        'hiperparametros_fase2': BASE,
        'hiperparametros_refinados': {k: (None if v is None else
                                          (int(v) if isinstance(v, (int, np.integer))
                                           else float(v)))
                                      for k, v in mejores.items()},
        'auc_pr_validacion_fase2': round(auc_base, 4),
        'auc_pr_validacion_refinado': round(
            float(tabla_busqueda['auc_pr_validacion'].max()), 4),
        'validacion_cruzada': resumen_cv.round(4).to_dict('records'),
        'iteraciones_parada_temprana': int(iteraciones),
        'metodo_calibracion': metodo,
        'umbral_f1': round(umbral_f1, 4),
        'umbral_costo': round(umbral_costo, 4),
        'costo_falso_negativo': COSTO_FALSO_NEGATIVO,
        'costo_falso_positivo': COSTO_FALSO_POSITIVO,
    }
    (MODELOS / 'refinamiento.json').write_text(
        json.dumps(resumen, indent=1, ensure_ascii=False), encoding='utf-8')
    (MODELOS / 'umbral_refinado.json').write_text(
        json.dumps({'umbral': umbral_costo, 'criterio': 'costo',
                    'calibracion': metodo}, indent=1, ensure_ascii=False),
        encoding='utf-8')
    print('\nRefinamiento terminado. Tablas en resultados/tablas/')


if __name__ == '__main__':
    main()
