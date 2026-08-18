const imageInput =
    document.getElementById("imageInput");

const uploadArea =
    document.getElementById("uploadArea");

const uploadContent =
    document.getElementById("uploadContent");

const previewContainer =
    document.getElementById("previewContainer");

const previewImage =
    document.getElementById("previewImage");

const imageName =
    document.getElementById("imageName");

const imageSize =
    document.getElementById("imageSize");

const removeBtn =
    document.getElementById("removeBtn");

const predictBtn =
    document.getElementById("predictBtn");

const predictText =
    document.getElementById("predictText");

const loader =
    document.getElementById("loader");

const result =
    document.getElementById("result");

const resultIcon =
    document.getElementById("resultIcon");

const prediction =
    document.getElementById("prediction");

const confidenceValue =
    document.getElementById("confidenceValue");

const confidenceFill =
    document.getElementById("confidenceFill");

const resultMessage =
    document.getElementById("resultMessage");

const resetBtn =
    document.getElementById("resetBtn");

const errorBox =
    document.getElementById("errorBox");

const errorMessage =
    document.getElementById("errorMessage");

const closeError =
    document.getElementById("closeError");

const themeToggle =
    document.getElementById("themeToggle");


let selectedFile = null;


/* =========================================================
   CONSTANTS
========================================================= */

const MAX_FILE_SIZE =
    10 * 1024 * 1024;

const ALLOWED_TYPES = [
    "image/jpeg",
    "image/jpg",
    "image/png",
    "image/webp"
];


/* =========================================================
   DARK / LIGHT THEME
========================================================= */

const savedTheme =
    localStorage.getItem("catdog-theme");

if (savedTheme === "dark") {

    document.body.classList.add("dark");

    themeToggle.textContent = "☀️";

}


themeToggle.addEventListener(
    "click",
    function () {

        document.body.classList.toggle("dark");

        const dark =
            document.body.classList.contains("dark");

        localStorage.setItem(
            "catdog-theme",
            dark ? "dark" : "light"
        );

        themeToggle.textContent =
            dark ? "☀️" : "🌙";

    }
);


/* =========================================================
   FILE INPUT
========================================================= */

imageInput.addEventListener(
    "change",
    function () {

        if (this.files.length > 0) {

            handleFile(this.files[0]);

        }

    }
);


/* =========================================================
   DRAG & DROP
========================================================= */

uploadArea.addEventListener(
    "dragover",
    function (event) {

        event.preventDefault();

        uploadArea.classList.add(
            "dragover"
        );

    }
);


uploadArea.addEventListener(
    "dragleave",
    function () {

        uploadArea.classList.remove(
            "dragover"
        );

    }
);


uploadArea.addEventListener(
    "drop",
    function (event) {

        event.preventDefault();

        uploadArea.classList.remove(
            "dragover"
        );

        const files =
            event.dataTransfer.files;

        if (files.length > 0) {

            handleFile(files[0]);

        }

    }
);


/* =========================================================
   HANDLE FILE
========================================================= */

function handleFile(file) {

    hideError();


    /* Check file type */

    if (!ALLOWED_TYPES.includes(file.type)) {

        showError(
            "Unsupported file type. Please upload a JPG, PNG or WEBP image."
        );

        return;

    }


    /* Check file size */

    if (file.size > MAX_FILE_SIZE) {

        showError(
            "Image is too large. Please select an image smaller than 10 MB."
        );

        return;

    }


    /* Check empty file */

    if (file.size === 0) {

        showError(
            "The selected file is empty. Please choose another image."
        );

        return;

    }


    selectedFile = file;


    const reader =
        new FileReader();


    reader.onload = function (event) {

        previewImage.src =
            event.target.result;


        imageName.textContent =
            file.name;


        imageSize.textContent =
            formatFileSize(file.size);


        uploadContent.style.display =
            "none";


        previewContainer.classList.add(
            "show"
        );


        predictBtn.disabled =
            false;


        result.classList.remove(
            "show"
        );


        confidenceFill.style.width =
            "0%";

    };


    reader.onerror = function () {

        showError(
            "Unable to read this image. Please try another file."
        );

    };


    reader.readAsDataURL(file);

}


/* =========================================================
   FILE SIZE
========================================================= */

function formatFileSize(bytes) {

    if (bytes < 1024) {

        return bytes + " B";

    }


    if (bytes < 1024 * 1024) {

        return (
            (bytes / 1024).toFixed(1)
            + " KB"
        );

    }


    return (
        (bytes / (1024 * 1024)).toFixed(2)
        + " MB"
    );

}


/* =========================================================
   REMOVE IMAGE
========================================================= */

removeBtn.addEventListener(
    "click",
    resetApp
);


resetBtn.addEventListener(
    "click",
    resetApp
);


function resetApp() {

    selectedFile = null;

    imageInput.value = "";

    previewImage.src = "";

    imageName.textContent =
        "Image";

    imageSize.textContent =
        "--";


    uploadContent.style.display =
        "block";


    previewContainer.classList.remove(
        "show"
    );


    predictBtn.disabled =
        true;


    result.classList.remove(
        "show"
    );


    confidenceFill.style.width =
        "0%";


    hideError();

}


/* =========================================================
   PREDICTION
========================================================= */

predictBtn.addEventListener(
    "click",
    async function () {

        if (!selectedFile) {

            showError(
                "Please select an image first."
            );

            return;

        }


        hideError();


        /* Loading */

        predictBtn.disabled =
            true;

        predictText.style.display =
            "none";

        loader.style.display =
            "block";


        const formData =
            new FormData();


        formData.append(
            "image",
            selectedFile
        );


        try {

            /*
             * =================================================
             * BACKEND API
             * =================================================
             *
             * Local backend:
             * http://127.0.0.1:5000
             *
             * Later, after deploying to Render, we will change
             * this to your Render backend URL.
             *
             * Example:
             * https://cat-dog-cnn-backend.onrender.com
             */

            const API_URL =
                "http://127.0.0.1:5000";


            const response =
                await fetch(
                    `${API_URL}/predict`,
                    {
                        method: "POST",
                        body: formData
                    }
                );


            /* Server error */

            if (!response.ok) {

                throw new Error(
                    "Server error (" +
                    response.status +
                    "). Please try again."
                );

            }


            let data;


            try {

                data =
                    await response.json();

            }

            catch {

                throw new Error(
                    "The server returned an invalid response."
                );

            }


            /* Backend returned an error */

            if (!data.success) {

                throw new Error(
                    data.error ||
                    "Prediction failed."
                );

            }


            /* Validate result */

            if (
                !data.prediction ||
                typeof data.confidence !==
                "number"
            ) {

                throw new Error(
                    "Invalid prediction received from the server."
                );

            }


            /* Display prediction */

            showResult(
                data.prediction,
                data.confidence
            );


        }

        catch (error) {

            console.error(
                "Prediction error:",
                error
            );


            showError(
                error.message ||
                "Unable to analyze the image. Please try again."
            );

        }


        finally {

            predictBtn.disabled =
                false;

            predictText.style.display =
                "inline";

            loader.style.display =
                "none";

        }

    }
);

/* =========================================================
   SHOW RESULT
========================================================= */

function showResult(
    predictedClass,
    confidence
) {

    const safeConfidence =
        Math.min(
            100,
            Math.max(
                0,
                Number(confidence)
            )
        );


    result.classList.add(
        "show"
    );


    prediction.textContent =
        predictedClass;


    confidenceValue.textContent =
        safeConfidence.toFixed(2)
        + "%";


    /*
       Small delay makes the confidence
       bar animation visible.
    */

    setTimeout(
        function () {

            confidenceFill.style.width =
                safeConfidence + "%";

        },
        100
    );


    if (
        predictedClass.toLowerCase()
        === "cat"
    ) {

        resultIcon.textContent =
            "🐱";

        prediction.style.color =
            "#f97316";

        resultMessage.textContent =
            "The CNN model predicts that this image is a cat.";

    }

    else {

        resultIcon.textContent =
            "🐶";

        prediction.style.color =
            "#3b82f6";

        resultMessage.textContent =
            "The CNN model predicts that this image is a dog.";

    }


    result.scrollIntoView({
        behavior: "smooth",
        block: "nearest"
    });

}


/* =========================================================
   ERROR HANDLING
========================================================= */

function showError(message) {

    errorMessage.textContent =
        message;

    errorBox.classList.add(
        "show"
    );

}


function hideError() {

    errorBox.classList.remove(
        "show"
    );

}


closeError.addEventListener(
    "click",
    hideError
);