# ML-Precios

Proyecto de Machine Learning (Maestría): ¿sirven variables del mercado inmobiliario (ITBI) como indicador adelantado del crimen en São Paulo?

## Estructura

```
data/raw/        datos originales, sin modificar
Presentacion/    presentación del proyecto (Beamer)
```

## Datos

| Carpeta | Fuente | En el repo |
|---|---|---|
| `data/raw/IBGE/` | IBGE, Censo 2022: resultados generales de la muestra por áreas de ponderación ([descarga](https://ftp.ibge.gov.br/Censos/Censo_Demografico_2022/Microdados_e_Areas_de_Ponderacao/Areas_de_Ponderacao/)) | Sí |
| `data/raw/Prefeitura SP/` | Prefeitura de São Paulo: guías de ITBI pagadas, 2022 ([descarga, 2006–2026](https://prefeitura.sp.gov.br/web/fazenda/w/acesso_a_informacao/31501)) | Sí |
| `data/raw/Acces to Opportunity/` | Access to Opportunity (IPEA): población y renta por hexágono, 2010. No se usa en el proyecto. | Sí |
| `data/raw/SPSafe/` | SPSafe: boletines de ocorrência de la SSP/SP, 2003–2022 | No (ver abajo) |

### SPSafe (descarga manual)

La base pesa demasiado para GitHub, por eso está en `.gitignore`. Se descarga desde Zenodo:

- Registro: https://zenodo.org/records/16739645
- Paper: Freitas, Clarindo y Aguiar (2023), "SPSafe: um dataset sobre dados de criminalidade no estado de São Paulo", *Dataset Showcase Workshop (DSW)*, SBC. https://doi.org/10.5753/dsw.2023.233945

Para descargar la versión CSV (555 MB comprimida) en la carpeta `data/raw/SPSafe/`:

```bash
mkdir -p data/raw/SPSafe && cd data/raw/SPSafe
curl -L -o csv.zip "https://zenodo.org/api/records/16739645/files/csv.zip/content"
unzip csv.zip && rm csv.zip
```

El mismo registro también ofrece una versión JSON (`json.zip`, 788 MB).
