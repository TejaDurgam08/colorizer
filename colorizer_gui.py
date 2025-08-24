import tkinter as tk
from tkinter import filedialog, Label, Button
from PIL import Image, ImageTk
import cv2
import numpy as np
import os

# Load the model
prototxt = 'colorization_deploy_v2.prototxt'
model = 'colorization_release_v2.caffemodel'
points = 'pts_in_hull.npy'

net = cv2.dnn.readNetFromCaffe(prototxt, model)
pts = np.load(points)

class8 = net.getLayerId("class8_ab")
conv8 = net.getLayerId("conv8_313_rh")
pts = pts.transpose().reshape(2, 313, 1, 1)

net.getLayer(class8).blobs = [pts.astype(np.float32)]
net.getLayer(conv8).blobs = [np.full([1, 313], 2.606, dtype=np.float32)]

# GUI app
class ColorizerApp:
    def __init__(self, root):
        self.root = root
        self.root.title("B&W Image Colorizer")
        self.root.geometry("1000x500")

        self.original_img = None
        self.colorized_img = None

        self.label_original = Label(root, text="Original Image")
        self.label_original.pack()

        self.canvas_original = Label(root)
        self.canvas_original.pack(side=tk.LEFT, padx=10)

        self.label_colorized = Label(root, text="Colorized Image")
        self.label_colorized.pack()

        self.canvas_colorized = Label(root)
        self.canvas_colorized.pack(side=tk.RIGHT, padx=10)

        self.btn_upload = Button(root, text="Upload B&W Image", command=self.upload_image)
        self.btn_upload.pack(pady=10)

        self.btn_colorize = Button(root, text="Colorize", command=self.colorize_image)
        self.btn_colorize.pack(pady=10)

        self.btn_save = Button(root, text="Save Result", command=self.save_image)
        self.btn_save.pack(pady=10)

    def upload_image(self):
        file_path = filedialog.askopenfilename()
        if file_path:
            self.original_img = cv2.imread(file_path)
            self.show_image(self.original_img, self.canvas_original)

    def show_image(self, img, canvas):
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img_pil = Image.fromarray(img_rgb)
        img_pil = img_pil.resize((400, 400))
        img_tk = ImageTk.PhotoImage(img_pil)
        canvas.imgtk = img_tk
        canvas.configure(image=img_tk)

    def colorize_image(self):
        if self.original_img is None:
            return

        bw_image = self.original_img.copy()
        scaled = bw_image.astype("float32") / 255.0
        lab = cv2.cvtColor(scaled, cv2.COLOR_BGR2LAB)

        resized = cv2.resize(lab, (224, 224))
        L = resized[:, :, 0]
        L -= 50

        net.setInput(cv2.dnn.blobFromImage(L))
        ab = net.forward()[0, :, :, :].transpose((1, 2, 0))
        ab = cv2.resize(ab, (bw_image.shape[1], bw_image.shape[0]))
        L = lab[:, :, 0]
        colorized = np.concatenate((L[:, :, np.newaxis], ab), axis=2)
        colorized = cv2.cvtColor(colorized, cv2.COLOR_LAB2BGR)
        colorized = np.clip(colorized, 0, 1)
        colorized = (255 * colorized).astype("uint8")

        self.colorized_img = colorized
        self.show_image(colorized, self.canvas_colorized)

    def save_image(self):
        if self.colorized_img is not None:
            filepath = filedialog.asksaveasfilename(defaultextension=".png",
                                                    filetypes=[("PNG files", "*.png"), ("JPG files", "*.jpg")])
            if filepath:
                cv2.imwrite(filepath, self.colorized_img)

# Run the app
if __name__ == "__main__":
    root = tk.Tk()
    app = ColorizerApp(root)
    root.mainloop()
