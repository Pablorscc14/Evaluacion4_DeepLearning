from pathlib import Path
import time

import numpy as np
import onnxruntime as ort


BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = BASE_DIR / "modelos" / "modelo.onnx"

MODEL_VERSION = "1.1.0"

CLASES = [
    "Avión",
    "Automóvil",
    "Pájaro",
    "Gato",
    "Ciervo",
    "Perro",
    "Rana",
    "Caballo",
    "Barco",
    "Camión"
]


class ImageClassifier:

    def __init__(self, model_path=MODEL_PATH):

        if not Path(model_path).is_file():

            raise FileNotFoundError(
                f"No se encontró el modelo: {model_path}"
            )

        self.session = ort.InferenceSession(
            str(model_path),
            providers=["CPUExecutionProvider"]
        )

        self.input_name = (
            self.session.get_inputs()[0].name
        )

        self.output_name = (
            self.session.get_outputs()[0].name
        )

        self.version = MODEL_VERSION

    def predict(self, image):

        image = np.asarray(
            image,
            dtype=np.float32
        )

        if image.shape != (1, 32, 32, 3):

            raise ValueError(
                "Dimensiones de entrada incorrectas."
            )

        if not np.isfinite(image).all():

            raise ValueError(
                "La entrada contiene valores inválidos."
            )

        start = time.perf_counter()

        outputs = self.session.run(

            [self.output_name],

            {
                self.input_name: image
            }

        )[0]

        latency = (
            time.perf_counter() - start
        ) * 1000

        probabilities = outputs[0]

        if (
            probabilities.shape != (10,)
            or not np.isfinite(probabilities).all()
        ):

            raise RuntimeError(
                "La salida del modelo no es válida."
            )

        class_index = int(
            np.argmax(probabilities)
        )

        confidence = float(
            probabilities[class_index]
        )

        return {

            "clase": CLASES[class_index],

            "indice_clase": class_index,

            "confianza": round(
                confidence * 100,
                2
            ),

            "latencia_ms": round(
                latency,
                4
            ),

            "version_modelo": self.version

        }