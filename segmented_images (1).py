import cv2
import numpy as np
import os

# Input preprocessed folder (your Kaggle preprocessed dataset)
input_folder = r"C:\Users\Tanusree\Downloads\Descripting\PROJECT\processed_image_dataset"
output_folder = r"C:\Users\Tanusree\Downloads\Descripting\PROJECT\Segmentation_images"
os.makedirs(output_folder, exist_ok=True)

def segment_lines(img):
    """Segment lines using horizontal projection profile"""
    # Sum of pixels row-wise
    hist = np.sum(img, axis=1)
    thresh = np.mean(hist) * 0.5  # adaptive threshold
    lines = []
    start = None
    for i, val in enumerate(hist):
        if val > thresh and start is None:
            start = i
        elif val <= thresh and start is not None:
            end = i
            if end - start > 10:  # ignore noise
                lines.append((start, end))
            start = None
    return lines

def segment_characters(line_img, save_dir, prefix="char"):
    """Segment characters from a single line"""
    # Invert (text=white)
    inv = 255 - line_img

    # Find connected components (characters)
    contours, _ = cv2.findContours(inv, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    i = 0
    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        if w > 5 and h > 5:  # filter small noise
            char = inv[y:y+h, x:x+w]
            char = cv2.resize(char, (32, 32))  # normalize size
            save_path = os.path.join(save_dir, f"{prefix}{i}.png")
            cv2.imwrite(save_path, char)
            i += 1

for root, dirs, files in os.walk(input_folder):
    for file in files:
        if file.lower().endswith((".png", ".jpg", ".jpeg")):
            img_path = os.path.join(root, file)
            img = cv2.imread(img_path, 0)

            # Ensure binary image
            _, binary = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

            # Line segmentation
            lines = segment_lines(binary)
            for idx, (y1, y2) in enumerate(lines):
                line_img = binary[y1:y2, :]
                line_dir = os.path.join(output_folder, f"{os.path.splitext(file)[0]}_line{idx}")
                os.makedirs(line_dir, exist_ok=True)

                # Character segmentation inside line
                segment_characters(line_img, line_dir, prefix=f"line{idx}_char")

print("✅ Segmentation complete. Characters saved in:", output_folder)
