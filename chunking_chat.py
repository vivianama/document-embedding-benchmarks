"""
Modo conversación del laboratorio de chunking (un solo PDF).

Le hacés una pregunta y te muestra, para cada una de las 3 estrategias
(tamaño fijo, recursivo y parent-document):
  - qué chunks encontró (el top-3), en orden
  - la similitud de cada uno con tu pregunta (en qué se basó)
  - el texto completo del chunk

Cómo funciona la búsqueda: la pregunta y cada chunk se convierten en vectores
(embeddings) y se mide la similitud coseno entre ellos. Va de 0 a 1 (1 = muy
parecidos). OJO: no es una probabilidad de que la respuesta sea correcta; solo
dice qué tan parecido es el chunk a la pregunta.

IMPORTANTE: usa las funciones de chunking_lab.py, así que tiene que estar en la
misma carpeta y con los 3 TODO ya completados.

Cómo correrlo:  python chunking_chat.py
"""

import csv
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

from chunking_lab import (
    DOCS_DIR,
    MODEL_NAME,
    TOP_K,
    cargar_documentos,
    construir_chunks,
)

ESTRATEGIAS = ["fijo", "recursivo", "parent-document"]
NOMBRES = {
    "fijo": "TAMAÑO FIJO",
    "recursivo": "RECURSIVO",
    "parent-document": "PARENT-DOCUMENT",
}


def construir_indices(docs: dict[str, str], modelo: SentenceTransformer) -> dict:
    """Corta e indexa el documento una vez por estrategia."""
    indices = {}
    for estrategia in ESTRATEGIAS:
        print(f"\nIndexando con la estrategia: {estrategia}")
        chunks = construir_chunks(docs, estrategia)
        matriz = modelo.encode(
            [c["indexado"] for c in chunks],
            normalize_embeddings=True,
            batch_size=64,
            show_progress_bar=True,
        )
        indices[estrategia] = (chunks, matriz)
        print(f"  {len(chunks)} chunks")
    return indices


def buscar(
    pregunta: str,
    chunks: list[dict],
    matriz: np.ndarray,
    modelo: SentenceTransformer,
    k: int = TOP_K,
) -> list[dict]:
    """Devuelve los k resultados distintos más parecidos, con su similitud y número de chunk."""
    q = modelo.encode([pregunta], normalize_embeddings=True)[0]
    puntajes = matriz @ q  # embeddings normalizados: producto punto = similitud coseno
    resultados, vistos = [], set()
    for i in np.argsort(-puntajes):
        devuelto = chunks[i]["devuelto"]
        if (
            devuelto in vistos
        ):  # en parent-document varios hijos comparten el mismo padre
            continue
        vistos.add(devuelto)
        resultados.append(
            {
                "id": int(i),
                "similitud": float(puntajes[i]),
                "indexado": chunks[i]["indexado"],  # lo que se comparó con la pregunta
                "devuelto": devuelto,  # lo que se le daría al LLM
            }
        )
        if len(resultados) == k:
            break
    return resultados


def mostrar(estrategia: str, resultados: list[dict]) -> None:
    total = sum(len(r["devuelto"]) for r in resultados)
    print("\n" + "=" * 78)
    print(f"{NOMBRES[estrategia]}   (devuelve {total} caracteres en total)")
    print("=" * 78)
    for puesto, r in enumerate(resultados, start=1):
        if estrategia == "parent-document":
            print(
                f"\n#{puesto}  coincidió el chunk HIJO nº {r['id']}  |  similitud {r['similitud']:.3f}"
            )
            print("--- fragmento que coincidió con tu pregunta (hijo) ---")
            print(r["indexado"].strip())
            print("--- texto que se devuelve (padre, con más contexto) ---")
            print(r["devuelto"].strip())
        else:
            print(
                f"\n#{puesto}  chunk nº {r['id']}  |  similitud {r['similitud']:.3f}  |  {len(r['devuelto'])} caracteres"
            )
            print(r["devuelto"].strip())


def main():
    pdfs = list(DOCS_DIR.glob("*.pdf"))
    if len(pdfs) > 1:
        print(
            f"AVISO: hay {len(pdfs)} PDFs en {DOCS_DIR}/ y se van a cargar todos. "
            "Si querés usar uno solo, dejá solo ese en la carpeta."
        )
    docs = cargar_documentos()

    print(f"\nCargando modelo de embeddings {MODEL_NAME}...")
    modelo = SentenceTransformer(MODEL_NAME)
    indices = construir_indices(docs, modelo)

    registro = []
    print("\nListo. Escribí tu pregunta (o 'salir' para terminar).")
    while True:
        try:
            pregunta = input("\nPregunta> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not pregunta:
            continue
        if pregunta.lower() in ("salir", "exit", "q"):
            break

        for estrategia in ESTRATEGIAS:
            chunks, matriz = indices[estrategia]
            resultados = buscar(pregunta, chunks, matriz, modelo)
            mostrar(estrategia, resultados)
            for puesto, r in enumerate(resultados, start=1):
                registro.append(
                    {
                        "pregunta": pregunta,
                        "estrategia": estrategia,
                        "puesto": puesto,
                        "chunk_id": r["id"],
                        "similitud": f"{r['similitud']:.3f}",
                        "chars_devueltos": len(r["devuelto"]),
                    }
                )

    if registro:
        with open("consultas_log.csv", "w", newline="", encoding="utf-8") as f:
            escritor = csv.DictWriter(f, fieldnames=list(registro[0].keys()))
            escritor.writeheader()
            escritor.writerows(registro)
        print("\nGuardé el detalle de tus consultas en consultas_log.csv")


if __name__ == "__main__":
    main()
