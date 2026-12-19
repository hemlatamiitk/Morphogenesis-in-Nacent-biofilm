
import os
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# SETTINGS
um_per_px = 0.31
input_folder = r"input path"
output_folder = r"output path"

os.makedirs(output_folder, exist_ok=True)
overlay_folder = os.path.join(output_folder, "colony_overlays")
mask_folder = os.path.join(output_folder, "colony_masks")
os.makedirs(overlay_folder, exist_ok=True)
os.makedirs(mask_folder, exist_ok=True)

results = []

# PROCESS IMAGES
image_files = sorted(f for f in os.listdir(input_folder) if f.lower().endswith((".png", ".jpg", ".jpeg", ".tif", ".tiff")))

for image_number, filename in enumerate(image_files, start=1):
    print("Processing:", filename)
    img = cv2.imread(os.path.join(input_folder, filename), cv2.IMREAD_GRAYSCALE)

    if img is None:
        print("Image could not be opened.")
        continue

    try:
        blur = cv2.GaussianBlur(img, (11, 11), 0)
        colony = cv2.adaptiveThreshold(blur, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 21, 5)
        colony = cv2.morphologyEx(colony, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8), iterations=2)

        contours, _ = cv2.findContours(colony, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            print("Colony not detected.")
            continue

        main_colony = max(contours, key=cv2.contourArea)
        area_px = cv2.contourArea(main_colony)
        perimeter_px = cv2.arcLength(main_colony, True)

        if area_px <= 0:
            continue

        area_um = area_px * um_per_px**2
        perimeter_um = perimeter_px * um_per_px

        colony_mask = np.zeros_like(img)
        cv2.drawContours(colony_mask, [main_colony], -1, 255, -1)

        overlay = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        cv2.drawContours(overlay, [main_colony], -1, (0, 0, 255), 2)
        cv2.putText(overlay, f"Area: {area_um:.2f} um2", (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(overlay, f"Perimeter: {perimeter_um:.2f} um", (20, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        name = os.path.splitext(filename)[0]
        cv2.imwrite(os.path.join(overlay_folder, name + "_overlay.png"), overlay)
        cv2.imwrite(os.path.join(mask_folder, name + "_mask.png"), colony_mask)

        results.append({"Image Number": image_number, "Filename": filename, "Area (px^2)": area_px, "Perimeter (px)": perimeter_px, "Area (um^2)": area_um, "Perimeter (um)": perimeter_um})

        print(f"Finished: {filename} | Area = {area_um:.2f} um2 | Perimeter = {perimeter_um:.2f} um")

    except Exception as error:
        print("Error:", filename, error)

# SAVE EXCEL
df = pd.DataFrame(results)
df.to_excel(os.path.join(output_folder, "Colony_Area_Perimeter.xlsx"), index=False)

# PLOT RESULTS
if not df.empty:
    fig, axes = plt.subplots(2, 1, figsize=(10, 8), sharex=True)
    axes[0].plot(df["Image Number"], df["Area (um^2)"], "o-", markersize=4)
    axes[0].set(ylabel="Area (um²)", title="Colony Area")
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(df["Image Number"], df["Perimeter (um)"], "o-", markersize=4)
    axes[1].set(xlabel="Image Number", ylabel="Perimeter (µm)", title="Colony Perimeter")
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(output_folder, "Colony_Area_Perimeter_Plot.png"), dpi=300)
    plt.show()

print("\nProcessing complete.")
print("Results saved in:", output_folder)
