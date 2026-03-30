import os
import cv2
import numpy as np
import os
from skimage import restoration, filters
from PIL import Image
import pillow_heif
import trimesh
import matplotlib.pyplot as plt

# Paths
input_root = r"C:\Users\Tanusree\Downloads\Descripting\PROJECT\DATASET OF INSCRIPTIONS\archive (2)"        # main Kaggle folder (with 13 subfolders inside)
output_root = r"C:\Users\Tanusree\Downloads\Descripting\PROJECT\processed_image_dataset"      # output folder
os.makedirs(output_root, exist_ok=True)

# Traverse all subfolders
for subdir, dirs, files in os.walk(input_root):
    for file in files:
        if file.lower().endswith((
            ".jpg", ".png", ".jpeg", ".heic", ".obj", ".psx", ".mtl", ".ply", ".wmv"
        )):
            # Read file
            img_path = os.path.join(subdir, file)
            
            if file.lower().endswith(".heic"):
                heif_file = pillow_heif.read_heif(img_path)
                img = Image.frombytes(
                    heif_file.mode, heif_file.size, heif_file.data, "raw"
                )
                img = np.array(img)
            else:
                img = cv2.imread(img_path)

            if img is None:
                continue

            # Create mirror output folder
            rel_path = os.path.relpath(subdir, input_root)
            save_dir = os.path.join(output_root, rel_path)
            os.makedirs(save_dir, exist_ok=True)

            # ------------------------
            # 1. Convert to Grayscale
            # ------------------------
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

            # ------------------------
            # 2. Denoising
            # ------------------------
            median = cv2.medianBlur(gray, 3)  # median filter
            wiener = restoration.denoise_tv_chambolle(median, weight=0.1)  # Wiener/TV filter
            wiener = (wiener * 255).astype("uint8")
            gaussian = cv2.GaussianBlur(wiener, (3, 3), 0)  # Gaussian filter

            # ------------------------
            # 3. Contrast Enhancement (CLAHE)
            # ------------------------
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            enhanced = clahe.apply(gaussian)

            # ------------------------
            # 4. Adaptive Thresholding
            # ------------------------
            # Otsu
            _, otsu = cv2.threshold(enhanced, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

            # Sauvola (better for uneven lighting)
            sauvola_thresh = filters.threshold_sauvola(enhanced, window_size=25)
            sauvola = (enhanced > sauvola_thresh).astype("uint8") * 255

            # ------------------------
            # 5. Morphological Operations
            # ------------------------
            kernel = np.ones((2, 2), np.uint8)

            opened = cv2.morphologyEx(sauvola, cv2.MORPH_OPEN, kernel)  # remove cracks
            dilated = cv2.dilate(opened, kernel, iterations=1)          # thicken strokes

            # ------------------------
            # Save Output
            # ------------------------
            # Only save if extension is image
            if file.lower().endswith(('.png', '.jpg', '.jpeg')):
                save_path = os.path.join(save_dir, f"pre_{file}")
            else:
                # For non-image files, save as PNG
                save_path = os.path.join(save_dir, f"pre_{os.path.splitext(file)[0]}.png")
            cv2.imwrite(save_path, dilated)

        # Process 3D models (.obj, .ply)
        if file.lower().endswith(".obj") or file.lower().endswith(".ply"):
            try:
                mesh = trimesh.load(img_path)
                scene = mesh.scene()
                # Render image from the 3D model
                png = scene.save_image(resolution=(512, 512))
                # Save as PNG in output folder
                save_path = os.path.join(save_dir, f"pre_{os.path.splitext(file)[0]}.png")
                with open(save_path, "wb") as f:
                    f.write(png)
            except Exception as e:
                print(f"Failed to process {file}: {e}")
            continue  # Skip further image processing for 3D models

        # For .mtl files, just log or skip
        if file.lower().endswith(".mtl"):
            print(f"Material file found (not rendered): {file}")
            continue

print("✅ Preprocessing completed! All preprocessed images are in:", output_root)
