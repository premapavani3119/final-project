document.addEventListener("DOMContentLoaded", function () {
    let downloadBtn = document.getElementById("download-btn");

    if (downloadBtn) {
        downloadBtn.addEventListener("click", function () {
            let downloadURL = this.getAttribute("data-download");
            if (downloadURL) {
                window.location.href = downloadURL;
            }
        });
    }
});