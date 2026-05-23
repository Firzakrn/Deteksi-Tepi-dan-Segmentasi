import cv2
import numpy as np
import matplotlib.pyplot as plt

PATH_GAMBAR    = "foto/gall midge.jpg"
UKURAN_RESIZE  = (200, 200)
JUMLAH_KLASTER = 3   
CANNY_THRESHOLD = (50, 150)

def tampilkan_grid(judul1, gambar_dan_judul, *, kolom, cmap_default="gray"):
    baris = (len(gambar_dan_judul) + kolom - 1) // kolom
    fig, axes = plt.subplots(baris, kolom, figsize=(4 * kolom, 4 * baris))
    axes = np.array(axes).flatten()

    fig.suptitle(judul1, fontsize=12, fontweight="bold")
    for ax, (img, judul, cmap_override) in zip(axes, gambar_dan_judul):
        cmap = cmap_override if cmap_override is not None else cmap_default
        ax.imshow(img, cmap=cmap)
        ax.set_title(judul)
        ax.axis("off")
    for ax in axes[len(gambar_dan_judul):]:
        ax.set_visible(False)
    plt.tight_layout()

def load_dan_preprocess(path, ukuran):
    img_bgr = cv2.imread(path)
    if img_bgr is None:
        raise FileNotFoundError(f"Typo?")

    resized   = cv2.resize(img_bgr, ukuran)
    rgb       = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
    grayscale = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)

    median       = cv2.medianBlur(grayscale, 5)
    gaussian     = cv2.GaussianBlur(grayscale, (5, 5), 0)
    preprocessed = gaussian     # ganti metode noise removal jika mau

    return {
        "rgb"         : rgb,
        "grayscale"   : grayscale,
        "median"      : median,
        "gaussian"    : gaussian,
        "preprocessed": preprocessed,
    }

def deteksi_tepi(preprocessed, canny_thresh):
    # konversi float hasil deteksi tepi ke format gambar (0-255)
    def ke_gambar(hasil):
        return np.uint8(np.clip(hasil, 0, 255))

    # Sobel
    sobel = ke_gambar(cv2.magnitude(
        cv2.Sobel(preprocessed, cv2.CV_64F, 1, 0, ksize=3),
        cv2.Sobel(preprocessed, cv2.CV_64F, 0, 1, ksize=3),
    ))

    # Canny
    canny = cv2.Canny(preprocessed, *canny_thresh)

    # Prewitt 
    kpx = np.array([[-1, 0, 1], [-1, 0, 1], [-1, 0, 1]], dtype=np.float32)
    kpy = np.array([[-1,-1,-1], [ 0, 0, 0], [ 1, 1, 1]], dtype=np.float32)
    prewitt = ke_gambar(cv2.magnitude(
        cv2.filter2D(preprocessed, cv2.CV_64F, kpx),
        cv2.filter2D(preprocessed, cv2.CV_64F, kpy),
    ))

    # Roberts 
    krx = np.array([[ 1, 0,], [ 0,-1]], dtype=np.float32)
    kry = np.array([[ 0, 1], [-1, 0]], dtype=np.float32)
    roberts = ke_gambar(cv2.magnitude(
        cv2.filter2D(preprocessed, cv2.CV_64F, krx),
        cv2.filter2D(preprocessed, cv2.CV_64F, kry),
    ))

    return {"sobel": sobel, "canny": canny, "prewitt": prewitt, "roberts": roberts}

def segmentasi(preprocessed, rgb, k):
    # Thresholding 
    _, thresh = cv2.threshold(preprocessed, 150, 255, cv2.THRESH_BINARY)

    # K-Means Clustering
    piksel   = np.float32(rgb.reshape(-1, 3))
    kriteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 10, 1.0)
    _, label, pusat = cv2.kmeans(piksel, k, None, kriteria, 10, cv2.KMEANS_RANDOM_CENTERS)
    kmeans = np.uint8(pusat)[label.flatten()].reshape(rgb.shape)

    return {"thresh": thresh, "kmeans": kmeans}

def main():
    # 1. Preprocessing
    prep = load_dan_preprocess(PATH_GAMBAR, UKURAN_RESIZE)

    tampilkan_grid("TAHAP 1: PREPROCESSING", [
        (prep["rgb"],          "Original (Resized)", None),
        (prep["grayscale"],    "Grayscale",          "gray"),
        (prep["median"],       "Median Blur",        "gray"),
        (prep["gaussian"],     "Gaussian Blur",      "gray"),
    ], kolom=4)

    # 2. Deteksi tepi 
    tepi = deteksi_tepi(prep["preprocessed"], CANNY_THRESHOLD)

    tampilkan_grid("TAHAP 2: DETEKSI TEPI", [
        (tepi["sobel"],   "Sobel",   "gray"),
        (tepi["canny"],   "Canny",   "gray"),
        (tepi["prewitt"], "Prewitt", "gray"),
        (tepi["roberts"], "Roberts", "gray"),
    ], kolom=2)

    # 3. Segmentasi 
    seg = segmentasi(prep["preprocessed"], prep["rgb"], JUMLAH_KLASTER)

    tampilkan_grid("TAHAP 3: SEGMENTASI CITRA", [
        (prep["rgb"],   "Original",                          None),
        (seg["thresh"],   "Thresholding",               "gray"),
        (seg["kmeans"], f"K-Means Clustering (K={JUMLAH_KLASTER})", None),
    ], kolom=3)

    plt.show()


if __name__ == "__main__":
    main()