
from pathlib import Path
import shutil

from sklearn.model_selection import train_test_split

# Project paths
SOURCE_DIR = Path("data/extracted/plantvillage dataset/color")
OUTPUT_DIR = Path("data/tomato_dataset")

# Reproducible split
RANDOM_STATE = 42
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}

# Check source folder
if not SOURCE_DIR.exists():
    raise FileNotFoundError(f"Dataset not found: {SOURCE_DIR}")

# Find tomato categories
class_folders = sorted(
    folder for folder in SOURCE_DIR.glob("Tomato___*")
    if folder.is_dir()
)

if len(class_folders) != 10:
    raise ValueError(
        f"Expected 10 tomato categories, found {len(class_folders)}"
    )

total_images = 0

for class_folder in class_folders:
    class_name = class_folder.name

    images = sorted(
        file for file in class_folder.iterdir()
        if file.is_file() and file.suffix.lower() in IMAGE_EXTENSIONS
    )

    if len(images) < 3:
        raise ValueError(f"Not enough images in {class_name}")

    # 70% training, 30% temporary
    train_images, temporary_images = train_test_split(
        images,
        test_size=0.30,
        random_state=RANDOM_STATE,
    )

    # 15% validation, 15% testing
    val_images, test_images = train_test_split(
        temporary_images,
        test_size=0.50,
        random_state=RANDOM_STATE,
    )

    splits = {
        "train": train_images,
        "val": val_images,
        "test": test_images,
    }

    for split_name, split_images in splits.items():
        destination = OUTPUT_DIR / split_name / class_name
        destination.mkdir(parents=True, exist_ok=True)

        for image_path in split_images:
            shutil.copy2(image_path, destination / image_path.name)

    total_images += len(images)

    print(
        f"{class_name}: "
        f"train={len(train_images)}, "
        f"val={len(val_images)}, "
        f"test={len(test_images)}"
    )

print("\nDataset preparation completed!")
print(f"Total original images processed: {total_images}")
print(f"Output location: {OUTPUT_DIR}")
