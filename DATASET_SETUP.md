# Dataset Setup Guide 📊

## SUPER SIMPLE 3-STEP PROCESS

### Step 1: Prepare Your Images 📁

Create ONE folder with your images like this:

```
my_plants/                    ← Any name you want
├── healthy/                  ← Put ALL healthy plant images here
│   ├── plant1.jpg
│   ├── plant2.jpg
│   └── ...
└── diseased/                 ← Put ALL diseased plant images here
    ├── sick1.jpg
    ├── sick2.jpg
    └── ...
```

### Step 2: Run the Organizer 🔄

```bash
python dataset_organizer.py
```

- **What it asks:** "Enter your dataset path"
- **What you do:** Just drag and drop your `my_plants` folder into the terminal!
- **Or type the path:** `C:\Users\KATHIRVEL\Desktop\my_plants`

### Step 3: Train the Model 🎯

```bash
python train_model.py
```

- **What it asks:** "Dataset path"
- **What you do:** Copy-paste the organized path it shows you!

**That's it! No confusing paths to figure out!** 🎉

---

## Detailed Guide (If You Need It)

### Method 1: Use the Dataset Organizer (Easiest)

1. **Create a folder** anywhere on your computer with your images:

   ```
   my_plant_dataset/
   ├── healthy/
   │   ├── healthy_plant1.jpg
   │   ├── healthy_plant2.jpg
   │   └── ... (all healthy plant images)
   └── diseased/
       ├── diseased_plant1.jpg
       ├── diseased_plant2.jpg
       └── ... (all diseased plant images)
   ```

2. **Run the organizer**:

   ```bash
   python dataset_organizer.py
   ```

3. **Follow the prompts**:

   - Enter path to your dataset (e.g., `C:\Users\YourName\my_plant_dataset`)
   - Enter output path (e.g., `C:\Users\KATHIRVEL\Documents\VS_CODE\SIH'25\organized_dataset`)

4. **The script will create**:
   ```
   organized_dataset/
   ├── train/ (70% of images)
   ├── validation/ (20% of images)
   └── test/ (10% of images)
   ```

### Method 2: Manual Organization

Create the folder structure directly in your project directory:

```
C:\Users\KATHIRVEL\Documents\VS_CODE\SIH'25\
├── dataset/
│   ├── train/
│   │   ├── healthy/
│   │   └── diseased/
│   ├── validation/
│   │   ├── healthy/
│   │   └── diseased/
│   └── test/
│       ├── healthy/
│       └── diseased/
├── plant_disease_model.py
├── train_model.py
└── ... (other files)
```

## Supported Image Formats

- `.jpg` / `.jpeg`
- `.png`
- `.bmp`
- `.tiff`

## Dataset Requirements

### Minimum Requirements:

- **At least 100 images per class** (healthy/diseased)
- **Balanced classes** (roughly equal numbers)
- **Clear, well-lit images**

### Recommended:

- **500+ images per class** for better accuracy
- **Variety in lighting, angles, and backgrounds**
- **High resolution images** (will be resized to 224x224)

## Example Workflow

### Step 1: Prepare Your Images

```bash
# Your original dataset
C:\MyPlantImages\
├── healthy\
│   ├── IMG001.jpg
│   ├── IMG002.jpg
│   └── ... (300 images)
└── diseased\
    ├── IMG003.jpg
    ├── IMG004.jpg
    └── ... (280 images)
```

### Step 2: Run Dataset Organizer

```bash
python dataset_organizer.py
```

**Output:**

```
Enter path to your unorganized dataset: C:\MyPlantImages
Enter output path for organized dataset: C:\Users\KATHIRVEL\Documents\VS_CODE\SIH'25\plant_dataset

Organizing dataset...
Class 'healthy': 210 train, 60 val, 30 test
Class 'diseased': 196 train, 56 val, 28 test

Dataset organized successfully!
```

### Step 3: Train the Model

```bash
python train_model.py
```

**When prompted:**

```
Enter the path to your dataset: C:\Users\KATHIRVEL\Documents\VS_CODE\SIH'25\plant_dataset
```

## Common Dataset Locations

You can place your dataset anywhere, but here are common locations:

### Windows:

- `C:\Users\KATHIRVEL\Documents\plant_dataset`
- `C:\Users\KATHIRVEL\Desktop\my_dataset`
- `C:\Data\plant_images`

### In Project Directory:

- `C:\Users\KATHIRVEL\Documents\VS_CODE\SIH'25\dataset`
- `C:\Users\KATHIRVEL\Documents\VS_CODE\SIH'25\plant_data`

## Troubleshooting

### Problem: "Dataset path does not exist"

**Solution:** Check the exact path. Use forward slashes `/` or double backslashes `\\`:

```
✅ Good: C:/Users/KATHIRVEL/Documents/my_dataset
✅ Good: C:\\Users\\KATHIRVEL\\Documents\\my_dataset
❌ Bad: C:\Users\KATHIRVEL\Documents\my_dataset
```

### Problem: "No images found"

**Solution:**

- Check image file extensions (.jpg, .png, etc.)
- Ensure images are directly in healthy/diseased folders
- Check folder names are exactly "healthy" and "diseased"

### Problem: "Directory structure error"

**Solution:** Use the dataset organizer script to fix structure automatically

## Quick Commands

```bash
# 1. Setup project
python setup.py

# 2. Organize dataset
python dataset_organizer.py

# 3. Train model
python train_model.py

# 4. Use GUI
python gui_interface.py
```
