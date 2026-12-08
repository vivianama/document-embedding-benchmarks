"""
Laboratorio de chunking: ¿qué estrategia recupera mejor?
Clase 1, Módulo 1 (Segmentación avanzada) - Curso RAG y Agentes UTN BA

Tema teorico necesario:
Tamaño fijo: corta cada N caracteres, caiga donde caiga, generalmente con un poco de solapamiento.
Es simple, pero puede partir una frase o una respuesta por la mitad.
Recursivo: intenta cortar en lugares naturales:
primero por párrafos, si el pedazo sigue siendo grande por líneas, después por palabras.
Así las ideas quedan más enteras.
Parent-document: usa dos tamaños. Busca en pedacitos chicos ("hijos"), que son más precisos,
pero devuelve el bloque grande al que pertenecen ("padre"), que da más contexto.

Qué hace el código:
  1. Lee los PDFs de la carpeta docs/
  2. Los corta con 3 estrategias: tamaño fijo, recursivo y parent-document
  3. Indexa los chunks con embeddings multilingües (corre local, sin API key)
  4. Para cada pregunta de questions.json recupera el top-3 y mide si la
     respuesta esperada aparece en lo recuperado
  5. Imprime y guarda una tabla comparativa (results.md y results.csv)

Cómo correrlo:  python chunking_lab.py
Antes tenés que completar los 3 TODO de este archivo y las preguntas de questions.json.
"""

import csv
import json
import re
import time
import unicodedata
from pathlib import Path

import numpy as np
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

DOCS_DIR = Path("docs")
QUESTIONS_FILE = Path("questions.json")
MODEL_NAME = "paraphrase-multilingual-MiniLM-L12-v2"  #  modelo de embeding. multilingüe: sirve para español e inglés
TOP_K = 3

# Parámetros de chunking (después podés jugar con estos valores y comparar)
TAMANO_CHUNK = 500  # caracteres por chunk (fijo y recursivo)
SOLAPAMIENTO = 50  # caracteres que se repiten entre chunks vecinos
TAMANO_HIJO = 300  # parent-document: chunk chico que se indexa
TAMANO_PADRE = 1500  # parent-document: chunk grande que se devuelve


# ---------------------------------------------------------------------------
# Utilidades (ya resueltas)
# ---------------------------------------------------------------------------
def normalizar(texto: str) -> str:
    """Minúsculas, sin tildes, sin saltos de línea raros. Sirve para comparar textos."""
    texto = unicodedata.normalize("NFKD", texto)
    texto = "".join(c for c in texto if not unicodedata.combining(c))
    texto = texto.lower()
    texto = re.sub(
        r"-\s*\n\s*", "", texto
    )  # palabras cortadas con guión a fin de línea
    texto = re.sub(r"\s+", " ", texto)
    return texto.strip()


def cargar_documentos() -> dict[str, str]:
    """Devuelve {nombre_del_pdf: texto_completo}."""
    docs = {}
    for pdf in sorted(DOCS_DIR.glob("*.pdf")):
        lector = PdfReader(pdf)
        paginas = [(pagina.extract_text() or "") for pagina in lector.pages]
        docs[pdf.name] = "\n".join(paginas)
        print(
            f"Leído {pdf.name}: {len(lector.pages)} páginas, {len(docs[pdf.name])} caracteres"
        )
    if not docs:
        raise SystemExit(
            "No encontré PDFs en la carpeta docs/. Copiá ahí los 2 o 3 documentos."
        )
    return docs


def cargar_preguntas(docs: dict[str, str]) -> list[dict]:
    """Lee questions.json y valida que cada frase esperada exista en algún documento."""
    preguntas = json.loads(QUESTIONS_FILE.read_text(encoding="utf-8"))
    texto_normalizado = {nombre: normalizar(t) for nombre, t in docs.items()}
    for p in preguntas:
        if not p["frase"].strip() or p["pregunta"].startswith("TODO"):
            raise SystemExit(f"Pregunta {p['id']} sin completar en questions.json")
        frase = normalizar(p["frase"])
        donde = [n for n, t in texto_normalizado.items() if frase in t]
        if not donde:
            print(
                f"AVISO pregunta {p['id']}: la frase '{p['frase']}' no aparece en ningún PDF. "
                "Revisá la frase (puede estar cortada por el salto de línea del PDF)."
            )
    return preguntas


# ---------------------------------------------------------------------------
# Estrategias de chunking
# ---------------------------------------------------------------------------
def chunks_tamano_fijo(
    texto: str, tamano: int = TAMANO_CHUNK, solapamiento: int = SOLAPAMIENTO
) -> list[str]:
    """
    TODO 1: cortar el texto en pedazos de `tamano` caracteres, sin mirar el contenido,
    con `solapamiento` caracteres repetidos entre un pedazo y el siguiente.
    Es el chunking "ingenuo": tu línea base.

    Pista: recorré el texto con un paso de (tamano - solapamiento):
        for inicio in range(0, len(texto), paso): ... texto[inicio:inicio + tamano]
    Descartá los pedazos vacíos. Devolvé una lista de str.
    """
    paso = tamano - solapamiento  # cuánto avanzamos entre un chunk y el siguiente
    chunks = []
    for inicio in range(0, len(texto), paso):
        pedazo = texto[inicio : inicio + tamano].strip()
        if pedazo:  # descartamos pedazos vacíos
            chunks.append(pedazo)
    return chunks


def chunks_recursivo(
    texto: str, tamano: int = TAMANO_CHUNK, solapamiento: int = SOLAPAMIENTO
) -> list[str]:
    """Corta intentando respetar párrafos, líneas y oraciones antes de cortar a mitad de palabra."""
    cortador = RecursiveCharacterTextSplitter(
        chunk_size=tamano,
        chunk_overlap=solapamiento,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    return cortador.split_text(texto)


def chunks_parent_document(texto: str) -> list[tuple[str, str]]:
    """
    TODO 2: Parent-Document Retrieval.
    Idea: se INDEXAN pedazos chicos (más precisos para buscar), pero se DEVUELVEN
    los pedazos grandes que los contienen (más contexto para el LLM).

    Devolvé una lista de tuplas (hijo, padre), donde `hijo` es el texto chico que
    se va a convertir en embedding y `padre` es el texto grande que se devuelve.

    Pasos:
      1. Cortá el texto en padres con RecursiveCharacterTextSplitter (TAMANO_PADRE, overlap 150).
      2. Cortá cada padre en hijos con otro RecursiveCharacterTextSplitter (TAMANO_HIJO, overlap 30).
      3. Por cada hijo, agregá la tupla (hijo, padre).
    """
    cortador_padre = RecursiveCharacterTextSplitter(
        chunk_size=TAMANO_PADRE, chunk_overlap=150
    )
    cortador_hijo = RecursiveCharacterTextSplitter(
        chunk_size=TAMANO_HIJO, chunk_overlap=30
    )
    pares = []
    for padre in cortador_padre.split_text(texto):
        hijos = cortador_hijo.split_text(padre)  # cortamos este padre en pedazos chicos
        for hijo in hijos:
            pares.append(
                (hijo, padre)
            )  # el hijo se indexa, el padre es lo que se devuelve
    return pares


def construir_chunks(docs: dict[str, str], estrategia: str) -> list[dict]:
    """Cada chunk guarda: doc, texto que se indexa y texto que se devuelve."""
    chunks = []
    for nombre, texto in docs.items():
        if estrategia == "fijo":
            pares = [(c, c) for c in chunks_tamano_fijo(texto)]
        elif estrategia == "recursivo":
            pares = [(c, c) for c in chunks_recursivo(texto)]
        elif estrategia == "parent-document":
            pares = chunks_parent_document(texto)
        else:
            raise ValueError(f"Estrategia desconocida: {estrategia}")
        for indexado, devuelto in pares:
            chunks.append({"doc": nombre, "indexado": indexado, "devuelto": devuelto})
    return chunks


# ---------------------------------------------------------------------------
# Recuperación y métrica
# ---------------------------------------------------------------------------
def buscar(
    pregunta: str,
    chunks: list[dict],
    matriz: np.ndarray,
    modelo: SentenceTransformer,
    k: int = TOP_K,
) -> list[str]:
    """Devuelve los k textos distintos más parecidos a la pregunta (similitud coseno)."""
    q = modelo.encode([pregunta], normalize_embeddings=True)[0]
    puntajes = matriz @ q  # embeddings normalizados: producto punto = coseno
    resultados, vistos = [], set()
    for i in np.argsort(-puntajes):
        devuelto = chunks[i]["devuelto"]
        if (
            devuelto in vistos
        ):  # en parent-document varios hijos comparten el mismo padre
            continue
        vistos.add(devuelto)
        resultados.append(devuelto)
        if len(resultados) == k:
            break
    return resultados


def es_acierto(recuperados: list[str], frase_esperada: str) -> bool:
    """
    TODO 3: devolver True si la frase esperada aparece en ALGUNO de los textos recuperados.

    Pista: comparalos normalizados, así no importan tildes, mayúsculas ni saltos de línea:
        normalizar(frase_esperada) in normalizar(texto)
    """
    frase = normalizar(frase_esperada)
    return any(frase in normalizar(texto) for texto in recuperados)


def evaluar(
    estrategia: str,
    docs: dict[str, str],
    preguntas: list[dict],
    modelo: SentenceTransformer,
) -> dict:
    print(f"\n=== Estrategia: {estrategia} ===")
    chunks = construir_chunks(docs, estrategia)
    matriz = modelo.encode(
        [c["indexado"] for c in chunks],
        normalize_embeddings=True,
        batch_size=64,
        show_progress_bar=True,
    )

    aciertos, caracteres, tiempos = 0, [], []
    por_tipo: dict[str, list[int]] = {}
    fallos = []
    for p in preguntas:
        t0 = time.perf_counter()
        recuperados = buscar(p["pregunta"], chunks, matriz, modelo)
        tiempos.append((time.perf_counter() - t0) * 1000)
        acierto = es_acierto(recuperados, p["frase"])
        aciertos += int(acierto)
        caracteres.append(sum(len(r) for r in recuperados))
        tipo = por_tipo.setdefault(p.get("tipo", "sin tipo"), [0, 0])
        tipo[0] += int(acierto)
        tipo[1] += 1
        if not acierto:
            fallos.append(p["id"])

    return {
        "estrategia": estrategia,
        "hit_rate": aciertos / len(preguntas),
        "aciertos": aciertos,
        "total": len(preguntas),
        "n_chunks": len(chunks),
        "chars_prom": int(np.mean(caracteres)),
        "ms_prom": float(np.mean(tiempos)),
        "por_tipo": {t: f"{a}/{n}" for t, (a, n) in por_tipo.items()},
        "fallos": fallos,
    }


# ---------------------------------------------------------------------------
# Programa principal
# ---------------------------------------------------------------------------
def main():
    docs = cargar_documentos()
    preguntas = cargar_preguntas(docs)
    print(
        f"\nCargando modelo de embeddings {MODEL_NAME} (la primera vez se descarga)..."
    )
    modelo = SentenceTransformer(MODEL_NAME)

    resultados = [
        evaluar(e, docs, preguntas, modelo)
        for e in ("fijo", "recursivo", "parent-document")
    ]

    lineas = [
        f"| Estrategia | Hit rate top-{TOP_K} | Nº chunks | Chars devueltos (prom.) | ms/consulta | Preguntas falladas |",
        "|---|---|---|---|---|---|",
    ]
    for r in resultados:
        lineas.append(
            f"| {r['estrategia']} | {r['aciertos']}/{r['total']} ({r['hit_rate']:.0%}) | {r['n_chunks']} | "
            f"{r['chars_prom']} | {r['ms_prom']:.1f} | {r['fallos'] or '-'} |"
        )
    lineas += ["", "Aciertos por tipo de pregunta:"]
    for r in resultados:
        lineas.append(f"- {r['estrategia']}: {r['por_tipo']}")
    tabla = "\n".join(lineas)

    print("\n" + tabla)
    Path("results.md").write_text(tabla + "\n", encoding="utf-8")
    with open("results.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(
            ["estrategia", "aciertos", "total", "n_chunks", "chars_prom", "ms_prom"]
        )
        for r in resultados:
            w.writerow(
                [
                    r["estrategia"],
                    r["aciertos"],
                    r["total"],
                    r["n_chunks"],
                    r["chars_prom"],
                    f"{r['ms_prom']:.1f}",
                ]
            )
    print("\nGuardé results.md y results.csv")


if __name__ == "__main__":
    main()
