import logging

from pathlib import Path
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi import File, UploadFile, HTTPException

from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from fastapi.concurrency import run_in_threadpool

from app.inference import ImageClassifier
from app.preprocessing import preprocess_image, MAX_FILE_SIZE


# Configuración de registros

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)

logger = logging.getLogger(__name__)


# Ruta de archivos estáticos

BASE_DIR = Path(__file__).resolve().parent

STATIC_DIR = BASE_DIR / "static"


# Cargar el modelo al iniciar el servidor

@asynccontextmanager
async def lifespan(app: FastAPI):

    logger.info("Iniciando servicio de clasificación")

    app.state.classifier = ImageClassifier()

    logger.info("Modelo ONNX cargado correctamente")

    yield

    logger.info("Servicio finalizado")


# Crear aplicación

app = FastAPI(
    title="Clasificador CIFAR-10",
    description="Servicio de inferencia MobileNetV2 ONNX",
    version="2.0.0",
    lifespan=lifespan
)


# Archivos HTML, CSS y JavaScript

app.mount(
    "/static",
    StaticFiles(directory=str(STATIC_DIR)),
    name="static"
)


# Página principal

@app.get("/", include_in_schema=False)
async def home():

    return FileResponse(
        STATIC_DIR / "index.html"
    )


# Estado del servicio

@app.get("/health")
async def health():

    return {
        "status": "ok",
        "modelo": "MobileNetV2 ONNX FP32",
        "version": "1.1.0"
    }


# Endpoint de clasificación

@app.post("/predict")
async def predict(file: UploadFile = File(...)):

    try:

        content = await file.read(MAX_FILE_SIZE + 1)

        # Validar tamaño máximo

        if len(content) > MAX_FILE_SIZE:

            raise HTTPException(
                status_code=413,
                detail="La imagen supera el tamaño máximo de 5 MB."
            )

        # Preprocesamiento de imagen

        image = await run_in_threadpool(
            preprocess_image,
            content,
            file.content_type
        )

        # Ejecutar inferencia

        result = await run_in_threadpool(
            app.state.classifier.predict,
            image
        )

        logger.info(
            "Prediccion exitosa | Latencia: %s ms",
            result["latencia_ms"]
        )

        return result

    except HTTPException:

        raise

    except ValueError as error:

        logger.warning(
            "Solicitud rechazada: entrada invalida"
        )

        raise HTTPException(
            status_code=400,
            detail=str(error)
        )

    except Exception:

        logger.exception("Error interno de inferencia")

        raise HTTPException(
            status_code=500,
            detail="Error interno del servidor."
        )

    finally:

        await file.close()