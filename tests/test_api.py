from io import BytesIO

import pytest

from PIL import Image

from fastapi.testclient import TestClient

from app.main import app

from app.inference import CLASES

from app.preprocessing import MAX_FILE_SIZE


@pytest.fixture(scope="module")
def client():

    with TestClient(app) as test_client:

        yield test_client


def crear_imagen(formato="PNG"):

    image = Image.new(
        "RGB",
        (100, 100),
        color=(100, 150, 200)
    )

    buffer = BytesIO()

    image.save(
        buffer,
        format=formato
    )

    return buffer.getvalue()


def test_health(client):

    response = client.get("/health")

    assert response.status_code == 200

    assert response.json()["status"] == "ok"


def test_prediccion_png(client):

    response = client.post(

        "/predict",

        files={
            "file": (
                "imagen.png",
                crear_imagen("PNG"),
                "image/png"
            )
        }

    )

    assert response.status_code == 200

    result = response.json()

    assert result["clase"] in CLASES

    assert 0 <= result["confianza"] <= 100


def test_prediccion_jpeg(client):

    response = client.post(

        "/predict",

        files={
            "file": (
                "imagen.jpg",
                crear_imagen("JPEG"),
                "image/jpeg"
            )
        }

    )

    assert response.status_code == 200


def test_archivo_invalido(client):

    response = client.post(

        "/predict",

        files={
            "file": (
                "archivo.txt",
                b"Archivo de prueba",
                "text/plain"
            )
        }

    )

    assert response.status_code == 400


def test_imagen_danada(client):

    response = client.post(

        "/predict",

        files={
            "file": (
                "imagen.png",
                b"Contenido incorrecto",
                "image/png"
            )
        }

    )

    assert response.status_code == 400


def test_archivo_vacio(client):

    response = client.post(

        "/predict",

        files={
            "file": (
                "imagen.png",
                b"",
                "image/png"
            )
        }

    )

    assert response.status_code == 400


def test_archivo_demasiado_grande(client):

    response = client.post(

        "/predict",

        files={
            "file": (
                "imagen.png",
                b"x" * (MAX_FILE_SIZE + 1),
                "image/png"
            )
        }

    )

    assert response.status_code == 413


def test_solicitud_sin_archivo(client):

    response = client.post("/predict")

    assert response.status_code == 422