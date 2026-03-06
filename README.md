# 🚦 AI Traffic Density Analyzer

A Streamlit-based web application that analyzes traffic density in images using deep learning. Upload a traffic scene image and get real-time vehicle detection, counting, and density classification powered by YOLOS (You Only Look at One Sequence) object detection models.

![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)
![Streamlit](https://img.shields.io/badge/Streamlit-1.0+-red.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-orange.svg)

## ✨ Features

- **Vehicle Detection** — Detects cars, buses, trucks, motorcycles, and bicycles in uploaded images
- **Multiple Model Options** — Choose between YOLOS Tiny (fast), Small (balanced), or Base (accurate)
- **Adjustable Confidence** — Fine-tune the detection confidence threshold via sidebar slider
- **Visual Annotations** — Color-coded bounding boxes and labels drawn directly on the image
- **Traffic Report** — Density level (Low / Medium / High), total vehicle count, and per-type breakdown

## 🛠️ Tech Stack

| Component | Technology |
|-----------|------------|
| Frontend & App | [Streamlit](https://streamlit.io/) |
| Object Detection | [YOLOS](https://huggingface.co/hustvl/yolos-tiny) (Hugging Face Transformers) |
| Deep Learning | [PyTorch](https://pytorch.org/) |
| Image Processing | [Pillow](https://python-pillow.org/) |

## 🚀 Getting Started

### Prerequisites

- Python 3.8 or higher
- pip package manager

### Installation

1. **Clone the repository**
   ```bash
   git clone <repository-url>
   cd stream
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the application**
   ```bash
   streamlit run streamlit_traffic.py
   ```

4. Open your browser at **http://localhost:8501**

## 📖 Usage

1. Launch the app and use the **sidebar** to select a detection model and confidence threshold.
2. **Upload** a traffic scene image (JPG, JPEG, or PNG).
3. View the **annotated image** with detected vehicles highlighted by color-coded bounding boxes.
4. Check the **Traffic Report** panel for density level, total count, and vehicle breakdown.

## 🎨 Color Legend

| Vehicle Type | Color |
|-------------|-------|
| Car | 🔴 Red |
| Bus | 🟡 Yellow |
| Truck | 🟢 Green |
| Motorcycle | 🔵 Cyan |
| Bicycle | 🟣 Magenta |

## 📁 Project Structure

```
stream/
├── streamlit_traffic.py   # Main application
├── requirements.txt       # Python dependencies
└── README.md              # Project documentation
```

## 📝 License

This project is open-source and available under the [MIT License](LICENSE).
