# 🚀 QUICK START - Plant Disease Detection

## The Simplest Way to Get Started

### 1️⃣ Put Your Images in Folders

Just create a folder anywhere on your computer:

```
📁 my_plants/
   ├── 📁 healthy/
   │    ├── 🖼️ healthy_leaf1.jpg
   │    ├── 🖼️ healthy_leaf2.jpg
   │    └── 🖼️ ... (more healthy images)
   └── 📁 diseased/
        ├── 🖼️ sick_leaf1.jpg
        ├── 🖼️ sick_leaf2.jpg
        └── 🖼️ ... (more diseased images)
```

**Examples of good folder locations:**

- `C:\Users\KATHIRVEL\Desktop\my_plants`
- `C:\Users\KATHIRVEL\Documents\plant_images`
- `D:\datasets\plants`

### 2️⃣ Organize Dataset

```bash
python dataset_organizer.py
```

**When it asks for path, just:**

- **Drag & drop** your `my_plants` folder into the terminal window, OR
- **Type/paste** the path: `C:\Users\KATHIRVEL\Desktop\my_plants`

**The script will:**

- ✅ Automatically create organized folders
- ✅ Split into train/validation/test
- ✅ Tell you exactly where it saved everything
- ✅ Show you the path to use for training

### 3️⃣ Train Model

```bash
python train_model.py
```

**When it asks for dataset path:**

- **Copy-paste** the organized path from step 2
- The script already told you exactly what to use!

### 4️⃣ Use the App

```bash
python gui_interface.py
```

Upload any plant image and get instant disease detection! 🌱

---

## Example Session

```
> python dataset_organizer.py

🌱 Simple Dataset Setup
==========================================

📂 Enter your dataset path: C:\Users\KATHIRVEL\Desktop\my_plants

✅ Dataset found!
📊 Healthy images: 150
📊 Diseased images: 145
📊 Total images: 295

📁 Organized dataset will be saved to:
   C:\Users\KATHIRVEL\Desktop\my_plants_organized

Proceed with organization? (y/n): y

✅ SUCCESS! Dataset organized!
📁 Organized dataset location:
   C:\Users\KATHIRVEL\Desktop\my_plants_organized

🎯 Next step: Run training
   python train_model.py
   (When asked for dataset path, use: C:\Users\KATHIRVEL\Desktop\my_plants_organized)
```

```
> python train_model.py

🎯 Training Setup
==========================================
Enter the path to your ORGANIZED dataset

📂 Dataset path: C:\Users\KATHIRVEL\Desktop\my_plants_organized

✅ Dataset structure validated!
🚀 Starting training...
```

## That's It! 🎉

No confusing paths, no complex setup - just drag, drop, and train! The scripts guide you through everything step by step.

## Need Help?

**Common Issues:**

1. **"Path not found"** → Make sure you're using the right folder path
2. **"Missing healthy/diseased folders"** → Your images must be in `healthy/` and `diseased/` subfolders
3. **"Not enough images"** → You need at least 50-100 images in each folder for good results

**Pro Tips:**

- You can drag and drop folders directly into most terminals
- Use forward slashes `/` or double backslashes `\\` in paths
- The organized dataset will be created next to your original folder
- Keep your original images safe - the organizer copies them, doesn't move them
