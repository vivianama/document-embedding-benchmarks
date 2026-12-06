| Estrategia | Hit rate top-3 | Nº chunks | Chars devueltos (prom.) | ms/consulta | Preguntas falladas |
|---|---|---|---|---|---|
| fijo | 5/6 (83%) | 251 | 1499 | 27.1 | [6] |
| recursivo | 6/6 (100%) | 254 | 1328 | 29.4 | - |
| parent-document | 5/6 (83%) | 507 | 4383 | 30.8 | [6] |

Aciertos por tipo de pregunta:
- fijo: {'dato puntual': '2/3', 'regla': '2/2', 'procedimiento': '1/1'}
- recursivo: {'dato puntual': '3/3', 'regla': '2/2', 'procedimiento': '1/1'}
- parent-document: {'dato puntual': '2/3', 'regla': '2/2', 'procedimiento': '1/1'}
