const imageInput = document.getElementById("imageInput");
const selectButton = document.getElementById("selectButton");
const predictButton = document.getElementById("predictButton");
const clearButton = document.getElementById("clearButton");
const dropArea = document.getElementById("dropArea");

const preview = document.getElementById("preview");
const uploadMessage = document.getElementById("uploadMessage");
const fileName = document.getElementById("fileName");
const errorMessage = document.getElementById("errorMessage");

const emptyResult = document.getElementById("emptyResult");
const resultContent = document.getElementById("resultContent");
const serverStatus = document.getElementById("serverStatus");

let selectedFile = null;
let previewUrl = null;
let busy = false;

const MAX_SIZE = 5 * 1024 * 1024;

const ALLOWED_TYPES = [
    "image/jpeg",
    "image/png"
];


// Verificar disponibilidad del servidor

async function checkServer() {

    try {

        const response = await fetch("/health");

        if (!response.ok) {
            throw new Error("Servidor no disponible");
        }

        const data = await response.json();

        if (data.status !== "ok") {
            throw new Error("Modelo no disponible");
        }

        serverStatus.textContent = "● Servidor en línea";
        serverStatus.className = "status online";

    } catch (error) {

        serverStatus.textContent = "● Servidor desconectado";
        serverStatus.className = "status offline";

    }
}


// Mostrar mensajes de error

function showError(message) {

    errorMessage.textContent = message;
    errorMessage.hidden = false;

}


function hideError() {

    errorMessage.hidden = true;
    errorMessage.textContent = "";

}


// Reiniciar los resultados

function resetResult() {

    emptyResult.hidden = false;
    resultContent.hidden = true;

    document.getElementById(
        "confidenceBar"
    ).style.width = "0%";

}


// Limpiar imagen seleccionada

function clearImage() {

    if (busy) return;

    selectedFile = null;

    imageInput.value = "";

    if (previewUrl) {
        URL.revokeObjectURL(previewUrl);
        previewUrl = null;
    }

    preview.removeAttribute("src");
    preview.hidden = true;

    uploadMessage.hidden = false;

    fileName.textContent = "";

    predictButton.disabled = true;

    hideError();
    resetResult();

}


// Validar y mostrar imagen

function handleFile(file) {

    if (busy || !file) return;

    clearImage();

    if (!ALLOWED_TYPES.includes(file.type)) {

        showError(
            "Formato inválido. Solo se permiten JPG y PNG."
        );

        return;

    }

    if (file.size === 0) {

        showError("El archivo está vacío.");

        return;

    }

    if (file.size > MAX_SIZE) {

        showError(
            "La imagen supera el tamaño máximo de 5 MB."
        );

        return;

    }

    selectedFile = file;

    previewUrl = URL.createObjectURL(file);

    preview.src = previewUrl;

    preview.hidden = false;
    uploadMessage.hidden = true;

    fileName.textContent =
        `${file.name} - ${(file.size / 1024).toFixed(2)} KB`;

    predictButton.disabled = false;

}


// Seleccionar imagen

selectButton.addEventListener("click", () => {

    if (!busy) {
        imageInput.click();
    }

});


imageInput.addEventListener("change", (event) => {

    handleFile(event.target.files[0]);

});


// Arrastrar y soltar imágenes

dropArea.addEventListener("dragover", (event) => {

    event.preventDefault();

    if (!busy) {
        dropArea.classList.add("dragover");
    }

});


dropArea.addEventListener("dragleave", () => {

    dropArea.classList.remove("dragover");

});


dropArea.addEventListener("drop", (event) => {

    event.preventDefault();

    dropArea.classList.remove("dragover");

    handleFile(event.dataTransfer.files[0]);

});


clearButton.addEventListener("click", clearImage);


// Mostrar resultados

function displayResult(data) {

    const confidence = Number(data.confianza);
    const latency = Number(data.latencia_ms);

    if (
        !Number.isFinite(confidence) ||
        !Number.isFinite(latency) ||
        confidence < 0 ||
        confidence > 100
    ) {
        throw new Error("Respuesta inválida del modelo.");
    }

    emptyResult.hidden = true;
    resultContent.hidden = false;

    document.getElementById(
        "predictedClass"
    ).textContent = data.clase;

    document.getElementById(
        "confidenceValue"
    ).textContent = `${confidence.toFixed(2)} %`;

    document.getElementById(
        "confidenceBar"
    ).style.width = `${confidence}%`;

    document.getElementById(
        "latencyValue"
    ).textContent = `${latency.toFixed(2)} ms`;

    document.getElementById(
        "modelVersion"
    ).textContent = data.version_modelo;

}


// Enviar imagen a FastAPI

predictButton.addEventListener("click", async () => {

    if (!selectedFile || busy) return;

    hideError();
    resetResult();

    busy = true;

    predictButton.disabled = true;
    clearButton.disabled = true;
    imageInput.disabled = true;

    predictButton.textContent = "Clasificando imagen...";

    const formData = new FormData();

    formData.append("file", selectedFile);

    try {

        const response = await fetch("/predict", {

            method: "POST",
            body: formData

        });

        const data = await response.json();

        if (!response.ok) {

            throw new Error(
                typeof data.detail === "string"
                    ? data.detail
                    : "No fue posible procesar la imagen."
            );

        }

        displayResult(data);

    } catch (error) {

        showError(
            error.message || "Error de conexión."
        );

    } finally {

        busy = false;

        predictButton.disabled = !selectedFile;
        clearButton.disabled = false;
        imageInput.disabled = false;

        predictButton.textContent = "Clasificar imagen";

    }

});


checkServer();

setInterval(checkServer, 30000);