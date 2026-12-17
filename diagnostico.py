import os
import traceback
import onnx
import onnxruntime as ort
import numpy as np

ruta = "modelos/modelo.onnx"

print("===== DIAGNÓSTICO DEL MODELO =====")

print("ONNX:", onnx.__version__)
print("ONNX Runtime:", ort.__version__)
print("NumPy:", np.__version__)

print("Archivo existe:", os.path.exists(ruta))

if not os.path.exists(ruta):
    raise FileNotFoundError(ruta)

print("Tamaño MB:", os.path.getsize(ruta) / 1024**2)

try:

    modelo = onnx.load(ruta)

    print("Versión IR:", modelo.ir_version)

    for opset in modelo.opset_import:
        print("Opset:", opset.version)

    onnx.checker.check_model(modelo)

    print("Estructura ONNX válida")

    sesion = ort.InferenceSession(
        ruta,
        providers=["CPUExecutionProvider"]
    )

    print("Modelo cargado correctamente")

    entrada = sesion.get_inputs()[0]

    print("Nombre entrada:", entrada.name)
    print("Dimensiones:", entrada.shape)
    print("Tipo:", entrada.type)

    imagen = np.zeros(
        (1, 32, 32, 3),
        dtype=np.float32
    )

    resultado = sesion.run(
        None,
        {entrada.name: imagen}
    )

    print("Inferencia exitosa")
    print("Resultado:", resultado)

except Exception:

    print("\nERROR DETECTADO:")
    traceback.print_exc()