# 🎨 B&W Image Colorizer

This project is a **Black & White Image Colorizer** built using **OpenCV (Deep Learning DNN), Tkinter (GUI), NumPy, and Pillow**.  
It allows you to upload grayscale images, colorize them with a pre-trained model, and save the results.

---

## 🚀 Features
- Upload grayscale/B&W images  
- View original and colorized images side by side  
- Save the result as `.png` or `.jpg`  
- Simple Tkinter GUI  

---

## 🛠️ Tech Stack
- **Python 3.x**  
- **Tkinter**  
- **OpenCV (cv2.dnn)**  
- **NumPy**  
- **Pillow (PIL)**  

---


## 📂 Project Structure
```
|
├── colorization_deploy_v2.prototxt # Model architecture file
├── colorization_release_v2.caffemodel # Pre-trained model weights
├── pts_in_hull.npy # Cluster centers for colorization
├── colorizer_gui.py # Main application code
└── README.md 

```


---

## ⚡ Installation

1. **Clone the repo**

```bash
   git clone https://github.com/Priyanka-Durgam/bw-image-colorizer.git
   cd bw-image-colorizer
```
2. Set up virtual environment (optional but recommended)

```bash
    python -m venv venv
    source venv/bin/activate   # On Linux/Mac
    venv\Scripts\activate      # On Windows
```
3. Install dependencies
```bash
  pip install opencv-python pillow numpy

  Download caffe model [here](https://drive.google.com/file/d/1sX2_sH6wBz8eZ3GQXgzOZb_UTe-zoElm/view?usp=sharing ) put the model in the working folder 

```

## 📖 Usage


1. Click Upload B&W Image to select an image.
2. Click Colorize to generate the colorized version
3. Click Save Result to save the output.


