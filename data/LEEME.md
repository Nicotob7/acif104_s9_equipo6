# Carpeta de datos
Aqui va el archivo del conjunto de datos, que no se versiona en el
repositorio porque pesa 74,6 MB.
## Que archivo es
Ordenes de compra del sector Salud publicadas en Mercado Publico durante
agosto de 2026: 137.015 filas y 25 columnas, con punto y coma como separador
de campos.
## De donde se obtiene
Portal de datos abiertos de la Direccion ChileCompra, seccion de descarga
masiva de ordenes de compra:
https://datos-abiertos.chilecompra.cl/descargas
## Donde dejarlo
El archivo debe quedar en esta misma carpeta con el nombre exacto
`oc_salud_2026_08.csv`, es decir, en la ruta `data/oc_salud_2026_08.csv`.
Ese nombre esta fijado en `src/config.py` y los scripts no lo buscan en
ninguna otra parte.
