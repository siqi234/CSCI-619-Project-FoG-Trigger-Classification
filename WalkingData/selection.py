import os
import glob
import csv
import random
import tkinter as tk
from tkinter import messagebox
from PIL import Image, ImageTk

# ==== CONFIG ====
IMAGE_DIR = "EgoHOS/test_indomain/image"          # TODO: change this
CSV_PATH  = "selected_images.csv"
IMG_EXTS  = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")

MAX_WIDTH  = 1000
MAX_HEIGHT = 800

# If you want to review only a random subset, set this to an integer (e.g. 500).
# If you want to review ALL available images randomly, set to None.
MAX_IMAGES_TO_REVIEW = None    # or e.g. 500

# Optional: fix random seed for reproducibility
RANDOM_SEED = 42


# ==== LOAD EXISTING SELECTIONS (avoid duplicates) ====
already_selected = set()
if os.path.exists(CSV_PATH):
    with open(CSV_PATH, "r", newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        for row in reader:
            if row:
                already_selected.add(row[0])

print(f"Loaded {len(already_selected)} already-selected images from CSV.")


# ==== FIND IMAGES IN FOLDER ====
all_images = []
for ext in IMG_EXTS:
    all_images.extend(glob.glob(os.path.join(IMAGE_DIR, f"*{ext}")))

# Remove those already selected
all_images = [p for p in all_images if p not in already_selected]

if not all_images:
    print("No new images to review (folder empty or everything already in CSV).")
    raise SystemExit

# ==== RANDOM SELECTION / SHUFFLING ====
random.seed(RANDOM_SEED)

# Shuffle full list first
random.shuffle(all_images)

# Optionally take only a random subset
if MAX_IMAGES_TO_REVIEW is not None and MAX_IMAGES_TO_REVIEW < len(all_images):
    all_images = all_images[:MAX_IMAGES_TO_REVIEW]

# Sort is no longer needed; we’re using random order
print(f"{len(all_images)} images to review (random order, no overlaps).")


# ==== OPEN CSV FOR APPENDING ====
csv_file = open(CSV_PATH, "a", newline="", encoding="utf-8")
csv_writer = csv.writer(csv_file)


class ImageSelectorApp:
    def __init__(self, root, image_paths):
        self.root = root
        self.root.title("Image Selector")

        self.image_paths = image_paths
        self.index = 0
        self.photo = None  # keep ref so it's not GC'd

        # total number selected, including ones already in CSV
        self.selected_count = len(already_selected)

        # UI
        self.image_label = tk.Label(root)
        self.image_label.pack(padx=10, pady=10)

        self.info_label = tk.Label(root, text="", font=("Arial", 10))
        self.info_label.pack(padx=10, pady=5)

        btn_frame = tk.Frame(root)
        btn_frame.pack(pady=10)

        self.keep_button = tk.Button(
            btn_frame, text="Keep", width=10, command=self.keep_image
        )
        self.keep_button.grid(row=0, column=0, padx=5)

        self.skip_button = tk.Button(
            btn_frame, text="Skip", width=10, command=self.skip_image
        )
        self.skip_button.grid(row=0, column=1, padx=5)

        self.exit_button = tk.Button(
            btn_frame, text="Exit", width=10, command=self.exit_app
        )
        self.exit_button.grid(row=0, column=2, padx=5)

        self.update_image()

    def update_image(self):
        if self.index >= len(self.image_paths):
            messagebox.showinfo("Done", "No more images to review.")
            self.exit_app()
            return

        img_path = self.image_paths[self.index]

        # Load and resize image
        img = Image.open(img_path)
        img.thumbnail((MAX_WIDTH, MAX_HEIGHT))

        self.photo = ImageTk.PhotoImage(img)
        self.image_label.config(image=self.photo)

        self.info_label.config(
            text=(
                f"{self.index + 1} / {len(self.image_paths)}\n"
                f"Selected so far (total): {self.selected_count}\n"
                f"{img_path}"
            )
        )

    def keep_image(self):
        img_path = self.image_paths[self.index]

        if img_path not in already_selected:
            csv_writer.writerow([img_path])
            csv_file.flush()
            already_selected.add(img_path)
            self.selected_count += 1
            print(f"Kept: {img_path} (Total selected: {self.selected_count})")

            # Notify every 200 selected
            if self.selected_count % 200 == 0:
                messagebox.showinfo(
                    "Milestone",
                    f"You have selected {self.selected_count} images!"
                )
        else:
            print(f"Already in CSV (duplicate skipped): {img_path}")

        self.index += 1
        self.update_image()

    def skip_image(self):
        img_path = self.image_paths[self.index]
        print(f"Skipped: {img_path}")
        self.index += 1
        self.update_image()

    def exit_app(self):
        csv_file.close()
        self.root.destroy()


if __name__ == "__main__":
    root = tk.Tk()
    app = ImageSelectorApp(root, all_images)
    root.mainloop()
