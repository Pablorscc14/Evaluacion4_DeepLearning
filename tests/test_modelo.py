import logging

from contextlib import asynccontextmanager

from fastapi import (
    FastAPI,
    File,
    UploadFile,
    HTTPException
)

from starlette.concurrency import run_in_threadpool

from app.inference import ImageClassifier

from app.preprocessing import (
    preprocess_image,
    MAX_FILE_SIZE
)


logging.basicConfig(

    level=logging.INFO,

    format="%(asctime)s - %(levelname)s - %(message)s"

)

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):

    app.state.classifier = ImageClassifier()

    logger.info("Modelo ONNX cargado correctamente")

    yield

    logger.info("Servicio finalizado")


app = FastAPI(

    title="Clasificador CIFAR-10",

    description="Servicio de inferencia MobileNetV2 ONNX",

    version="2.0.0",

    lifespan=lifespan

)


@app.get("/")
def home():

    return {
        "mensaje": "API de clasificación de imágenes",
        "documentacion": "/docs",
        "estado": "/health"
    }


@app.get("/health")
def health():

    return {

        "status": "ok",

        "modelo": "MobileNetV2 ONNX FP32",

        "version": app.state.classifier.version

    }


@app.post("/predict")
async def predict(file: UploadFile = File(...)):

    try:

        content = await file.read(
            MAX_FILE_SIZE + 1
        )

        if len(content) > MAX_FILE_SIZE:

            raise HTTPException(
                status_code=413,
                detail="El archivo supera los 5 MB."
            )

        image = await run_in_threadpool(
            preprocess_image,
            content,
            file.content_type
        )

        result = await run_in_threadpool(
            app.state.classifier.predict,
            image
        )

        logger.info(
            "Predicción exitosa - Latencia: %s ms",
            result["latencia_ms"]
        )

        return result

    except ValueError as error:

        logger.warning("Entrada inválida")

        raise HTTPException(
            status_code=400,
            detail=str(error)
        ) from error

    except HTTPException:

        raise

    except Exception as error:

        logger.exception("Error de inferencia")

        raise HTTPException(
            status_code=500,
            detail="Error interno de clasificación."
        ) from error

    finally:

        await file.close()