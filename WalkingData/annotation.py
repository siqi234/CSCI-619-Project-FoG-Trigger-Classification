import os
import tkinter as tk
from tkinter import messagebox
from PIL import Image, ImageTk
import pandas as pd

# ========= CONFIG =========
CSV_PATH = "selected_images.csv"   # path to your CSV

LABEL_COLUMNS = [
    "floor_pattern_changes",
    "tight_turn",
    "dual_tasking",
    "narrow_passage",
    "distraction",
]
# ==========================


class ImageAnnotator:
    def __init__(self, master):
        self.master = master
        self.master.title("Fog-Trigger Image Annotator")

        # Load data
        self.df = pd.read_csv(CSV_PATH)

        # Use FIRST column as image path column
        self.img_col = self.df.columns[0]

        # Make sure label columns exist and are numeric (0/1)
        for col in LABEL_COLUMNS:
            if col not in self.df.columns:
                self.df[col] = 0
            else:
                self.df[col] = self.df[col].fillna(0).astype(int)

        self.index = 0
        self.total = len(self.df)

        # UI layout
        self.image_label = tk.Label(master)
        self.image_label.pack(padx=10, pady=10)

        self.button_frame = tk.Frame(master)
        self.button_frame.pack(pady=5)

        self.label_buttons = {}
        for col in LABEL_COLUMNS:
            btn = tk.Button(
                self.button_frame,
                text=col,
                width=18,
                command=lambda c=col: self.toggle_label(c),
            )
            btn.pack(side=tk.LEFT, padx=2, pady=2)
            self.label_buttons[col] = btn

        self.nav_frame = tk.Frame(master)
        self.nav_frame.pack(pady=5)

        self.prev_btn = tk.Button(self.nav_frame, text="<< Previous", command=self.prev_image)
        self.prev_btn.pack(side=tk.LEFT, padx=5)

        self.next_btn = tk.Button(self.nav_frame, text="Next >>", command=self.next_image)
        self.next_btn.pack(side=tk.LEFT, padx=5)

        self.save_btn = tk.Button(self.nav_frame, text="Save", command=self.save_csv)
        self.save_btn.pack(side=tk.LEFT, padx=5)

        self.info_label = tk.Label(master, text="")
        self.info_label.pack(pady=5)

        self.show_image()

    def get_image_path(self, idx):
        # First column already stores the full path
        path = str(self.df.loc[idx, self.img_col])
        return path.strip().strip('"').strip("'")

    def show_image(self):
        if self.index < 0:
            self.index = 0
        if self.index >= self.total:
            self.index = self.total - 1

        img_path = self.get_image_path(self.index)

        if not os.path.isfile(img_path):
            self.image_label.config(text=f"Image not found:\n{img_path}", image="")
        else:
            try:
                img = Image.open(img_path).convert("RGB")
                max_size = (900, 600)
                img.thumbnail(max_size, Image.LANCZOS)
                self.tk_img = ImageTk.PhotoImage(img)
                self.image_label.config(image=self.tk_img, text="")
            except Exception as e:
                self.image_label.config(text=f"Error loading image:\n{img_path}\n{e}", image="")

        for col, btn in self.label_buttons.items():
            val = int(self.df.loc[self.index, col])
            if val == 1:
                btn.config(relief=tk.SUNKEN, bg="lightgreen")
            else:
                btn.config(relief=tk.RAISED, bg=tk.Button().cget("bg"))

        self.info_label.config(
            text=f"Image {self.index + 1}/{self.total}   |   {self.df.loc[self.index, self.img_col]}"
        )

    def toggle_label(self, col):
        current = int(self.df.loc[self.index, col])
        new_val = 0 if current == 1 else 1
        self.df.loc[self.index, col] = new_val

        btn = self.label_buttons[col]
        if new_val == 1:
            btn.config(relief=tk.SUNKEN, bg="lightgreen")
        else:
            btn.config(relief=tk.RAISED, bg=tk.Button().cget("bg"))

    def next_image(self):
        if self.index < self.total - 1:
            self.index += 1
            self.show_image()
        else:
            messagebox.showinfo("End", "You reached the last image.")

    def prev_image(self):
        if self.index > 0:
            self.index -= 1
            self.show_image()
        else:
            messagebox.showinfo("Start", "You are at the first image.")

    def save_csv(self):
        try:
            self.df.to_csv(CSV_PATH, index=False)
            messagebox.showinfo("Saved", f"Annotations saved to {CSV_PATH}")
        except Exception as e:
            messagebox.showerror("Error", f"Failed to save CSV:\n{e}")


if __name__ == "__main__":
    root = tk.Tk()
    app = ImageAnnotator(root)
    root.mainloop()
