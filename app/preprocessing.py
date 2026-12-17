from io import BytesIO

import numpy as np

from PIL import Image, UnidentifiedImageError


MAX_FILE_SIZE = 5 * 1024 * 1024

FORMATOS_PERMITIDOS = {"JPEG", "PNG"}

TIPOS_PERMITIDOS = {
    "image/jpeg",
    "image/png"
}

MAX_PIXELES = 20_000_000


def preprocess_image(content, content_type):

    if content_type not in TIPOS_PERMITIDOS:
        raise ValueError(
            "Formato no permitido. Utilice JPG o PNG."
        )

    if not content:
        raise ValueError("El archivo está vacío.")

    if len(content) > MAX_FILE_SIZE:
        raise ValueError(
            "La imagen supera el límite de 5 MB."
        )

    try:

        with Image.open(BytesIO(content)) as image:

            if image.format not in FORMATOS_PERMITIDOS:
                raise ValueError(
                    "El formato real de la imagen no es válido."
                )

            if image.width * image.height > MAX_PIXELES:
                raise ValueError(
                    "La resolución de la imagen es demasiado alta."
                )

            image.verify()

        with Image.open(BytesIO(content)) as image:

            image = image.convert("RGB")

            image = image.resize(
                (32, 32),
                Image.Resampling.BILINEAR
            )

            image_array = np.asarray(
                image,
                dtype=np.float32
            )

            image_array = np.expand_dims(
                image_array,
                axis=0
            )

        return image_array

    except (
        UnidentifiedImageError,
        OSError,
        Image.DecompressionBombError
    ) as error:

        raise ValueError(
            "La imagen está dañada o no es válida."
        ) from error