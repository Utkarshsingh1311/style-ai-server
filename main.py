
from fastapi import FastAPI, File, UploadFile
from PIL import Image
import torch
from transformers import CLIPProcessor, CLIPModel
import numpy as np
import cv2

app = FastAPI()

# ---------- LOAD AI MODEL ----------
model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")

labels = [
    "t-shirt", "shirt", "hoodie", "jacket",
    "jeans", "pants", "shorts", "skirt",
    "dress", "shoes", "sneakers"
]

# ---------- COLOR DETECTION ----------
def detect_color(image):
    img = np.array(image)
    img = cv2.resize(img, (100, 100))

    pixels = img.reshape(-1, 3)
    avg = np.mean(pixels, axis=0)

    r, g, b = avg

    if r > 200 and g > 200 and b > 200:
        return "white"
    elif r < 50 and g < 50 and b < 50:
        return "black"
    elif r > g and r > b:
        return "red"
    elif g > r and g > b:
        return "green"
    elif b > r and b > g:
        return "blue"
    elif r > 150 and g > 150:
        return "yellow"
    else:
        return "gray"

# ---------- CATEGORY LOGIC ----------
def map_category(label):

    mapping = {
        "t-shirt": ("Upper", "T-Shirts"),
        "shirt": ("Upper", "Shirts"),
        "hoodie": ("Upper", "Hoodies"),
        "jacket": ("Outerwear", "Jackets"),
        "jeans": ("Bottoms", "Jeans"),
        "pants": ("Bottoms", "Pants"),
        "shorts": ("Bottoms", "Shorts"),
        "skirt": ("Bottoms", "Skirts"),
        "dress": ("Dresses", "Casual"),
        "shoes": ("Shoes", "Sneakers"),
        "sneakers": ("Shoes", "Sneakers")
    }

    return mapping.get(label, ("Upper", "T-Shirts"))

# ---------- SMART RULE ENGINE ----------
def generate_attributes(category):

    if category == "Outerwear":
        season = "Winter"
    else:
        season = "Summer"

    if category in ["Dresses"]:
        occasion = "Party"
    else:
        occasion = "Casual"

    fabric = "Cotton"

    return season, occasion, fabric

# ---------- API ----------
@app.post("/analyze")
async def analyze(file: UploadFile = File(...)):

    image = Image.open(file.file).convert("RGB")

    inputs = processor(text=labels, images=image, return_tensors="pt", padding=True)
    outputs = model(**inputs)

    probs = outputs.logits_per_image.softmax(dim=1)
    idx = probs.argmax().item()

    predicted_label = labels[idx]

    category, subcategory = map_category(predicted_label)
    color = detect_color(image)
    season, occasion, fabric = generate_attributes(category)

    return {
        "category": category,
        "subcategory": subcategory,
        "color": color,
        "season": season,
        "occasion": occasion,
        "fabric": fabric,
        "size": "M"
    }
