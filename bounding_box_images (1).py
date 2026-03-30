import cv2
from pathlib import Path

input_img_dir = Path(r"C:\Users\Tanusree\Downloads\Descripting\PROJECT-2\Project-2 code\outputofpreprocess\bounding box results")
output_txt_dir = Path(r"C:\Users\Tanusree\Downloads\Descripting\PROJECT-2\Project-2 code\textofbounding_box_images")
output_txt_dir.mkdir(parents=True, exist_ok=True)

for img_path in input_img_dir.glob("*.png"):
    img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
    _, th = cv2.threshold(img, 127, 255, cv2.THRESH_BINARY)
    contours, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    txt_path = output_txt_dir / (img_path.stem + ".txt")
    with open(txt_path, "w", encoding="utf-8") as f:
        for cnt in contours:
            if cv2.contourArea(cnt) < 10:  # ignore tiny noise
                continue
            # approximate polygon
            epsilon = 0.01 * cv2.arcLength(cnt, True)
            poly = cv2.approxPolyDP(cnt, epsilon, True)
            # flatten polygon points to x1,y1,x2,y2,...
            coords = ",".join([str(coord) for point in poly for coord in point[0]])
            # ICDAR requires a text label at end, use ### for unknown text
            f.write(f"{coords},###\n")
