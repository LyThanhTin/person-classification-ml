import matplotlib.pyplot as plt
import numpy as np

def plot_dataset_statistics(dataset):
    PERSON_ID = 0

    # Class distribution
    person_count = 0
    no_person_count = 0

    # Image dimensions
    widths_person = []
    heights_person = []
    widths_no_person = []
    heights_no_person = []

    # Brightness & Contrast
    brightness_person = []
    brightness_no_person = []
    contrast_person = []
    contrast_no_person = []

    for split in dataset:
        for sample in dataset[split]:
            categories = sample["objects"]["category"]
            is_person = PERSON_ID in categories

            img = sample["image"]

            # Class distribution
            if is_person:
                person_count += 1
            else:
                no_person_count += 1

            # Image dimensions
            width, height = img.size

            if is_person:
                widths_person.append(width)
                heights_person.append(height)
            else:
                widths_no_person.append(width)
                heights_no_person.append(height)

            # Brightness & Contrast
            if img.mode != "RGB":
                img = img.convert("RGB")

            img_np = np.asarray(img)

            gray = (0.299 * img_np[:, :, 0] + 0.587 * img_np[:, :, 1] + 0.114 * img_np[:, :, 2])

            brightness = gray.mean()
            contrast_val = gray.std()

            if is_person:
                brightness_person.append(brightness)
                contrast_person.append(contrast_val)
            else:
                brightness_no_person.append(brightness)
                contrast_no_person.append(contrast_val)

    total = person_count + no_person_count

    # 1. Class Distribution
    print("1. Class Distribution:")
    labels = ["person", "no person"]
    counts = [person_count, no_person_count]
    plt.figure(figsize=(6, 6))
    plt.pie(counts, autopct="%1.1f%%", startangle=90)
    plt.title("Class Distribution", fontsize=14)
    plt.suptitle(f"Total number of images: {total}", fontsize=10, y=0.89)
    plt.legend(labels, loc="lower center", bbox_to_anchor=(0.5, -0.05), ncol=2)
    plt.tight_layout()
    plt.show()

    # 2. Image Dimensions
    print("2. Image Dimensions:")
    plt.figure(figsize=(8, 6))
    plt.scatter(widths_person, heights_person, alpha=0.6, label="Person")
    plt.scatter(widths_no_person, heights_no_person, alpha=0.6, label="No person")
    plt.xlim(0, 700)
    plt.ylim(0, 700)
    plt.xlabel("Width")
    plt.ylabel("Height")
    plt.title("Image Dimensions")
    plt.legend()
    plt.show()

    # 3. Aspect Ratio
    print("3. Aspect Ratio:")
    aspect_ratio_person = [w / h for w, h in zip(widths_person, heights_person) if h != 0]
    aspect_ratio_no_person = [w / h for w, h in zip(widths_no_person, heights_no_person) if h != 0]
    plt.figure(figsize=(8, 5))
    plt.hist(aspect_ratio_person, bins=30, alpha=0.5, label="Person")
    plt.hist(aspect_ratio_no_person, bins=30, alpha=0.5, label="No person")
    plt.xlabel("Aspect ratio W/H")
    plt.ylabel("Number of Images")
    plt.title("Aspect Ratio Distribution")
    plt.legend()
    plt.tight_layout()
    plt.show()

    # 4. Brightness
    print("4. Brightness:")
    plt.figure(figsize=(10, 5))
    plt.hist(brightness_person, bins=40, edgecolor='black', alpha=0.7,label='Person')
    plt.hist(brightness_no_person, bins=40, edgecolor='black', alpha=0.7,label='No person')
    plt.xlabel("Average Pixel Brightness (0 = Black, 255 = White)")
    plt.ylabel("Number of Images")
    plt.title("Distribution of Average Pixel Brightness")
    plt.grid(axis="y", linestyle="--", alpha=0.7)
    plt.legend()
    plt.tight_layout()
    plt.show()

    # 5. Contrast
    print("5. Contrast:")
    plt.figure(figsize=(10, 5))
    plt.hist(contrast_person, bins=40, edgecolor='black', alpha=0.6, label='Person')
    plt.hist(contrast_no_person, bins=40, edgecolor='black', alpha=0.6, label='No Person')
    plt.xlabel("Image Contrast (Standard Deviation of Luma)")
    plt.ylabel("Number of Images")
    plt.title("Distribution of Image Contrast")
    plt.legend()
    plt.grid(axis="y", linestyle="--", alpha=0.7)
    plt.tight_layout()
    plt.show()

def plot_class_distribution(dataset):
    PERSON_ID = 0
    person_count = 0
    no_person_count = 0

    for split in dataset:
        for sample in dataset[split]:
            categories = sample["objects"]["category"]

            if PERSON_ID in categories:
                person_count += 1
            else:
                no_person_count += 1

    total = person_count + no_person_count

    labels= ['person', 'no person']
    counts = [person_count, no_person_count]
    
    plt.figure(figsize=(6, 6))
    plt.pie(counts, autopct="%1.1f%%", startangle=90)
    plt.title("Class Distribution", fontsize=14)
    plt.suptitle(f"Total number of images: {total}", fontsize=10, y=0.89)
    plt.legend(labels, loc="lower center", bbox_to_anchor=(0.5, -0.05), ncol=2)
    plt.tight_layout()
    plt.show()

def plot_image_dimensions(dataset):
    PERSON_ID=0
    widths_person = []
    heights_person = []
    widths_no_person = []
    heights_no_person = []

    for split in dataset:
        for sample in dataset[split]:
            if PERSON_ID in sample["objects"]["category"]:
                widths_person.append(sample["image"].width)
                heights_person.append(sample["image"].height)
            else:
                widths_no_person.append(sample["image"].width)
                heights_no_person.append(sample["image"].height)

    # Width & Height
    plt.figure(figsize=(8, 6))
    plt.scatter(widths_person, heights_person, alpha=0.6, label='Person')
    plt.scatter(widths_no_person, heights_no_person, alpha=0.6, label='No person')
    plt.xlim(0, 700)
    plt.ylim(0, 700)
    plt.xlabel("Width")
    plt.ylabel("Height")
    plt.title("Image Dimensions")
    plt.legend()
    plt.show()

    # Aspect Ratio
    aspect_ratio_person = [w / h for w, h in zip(widths_person, heights_person)]
    aspect_ratio_no_person = [w / h for w, h in zip(widths_no_person, heights_no_person)]
    plt.hist(aspect_ratio_person, bins=30, alpha=0.5, label='Person')
    plt.hist(aspect_ratio_no_person, bins=30, alpha=0.5, label='No person')
    plt.xlabel("Aspect ratio W/H")
    plt.ylabel("Number of Images")
    plt.title("Aspect ratio Distribution")
    plt.legend()
    plt.tight_layout()
    plt.show()


def plot_brightness_contrast(dataset):
    PERSON_ID=0

    brightness_person = []
    brightness_no_person = []

    contrast_person = []
    contrast_no_person = []

    for split in dataset:
        for sample in dataset[split]:
            img = sample["image"]
            if img.mode != "RGB":
                img = img.convert("RGB")

            img_np = np.asarray(img)

            gray = (0.299 * img_np[:, :, 0] + 0.587 * img_np[:, :, 1] + 0.114 * img_np[:, :, 2])
            brightness = gray.mean()
            contrast_val = gray.std()

            if PERSON_ID in sample["objects"]["category"]:
                brightness_person.append(brightness)
                contrast_person.append(contrast_val)
            else:
                brightness_no_person.append(brightness)
                contrast_no_person.append(contrast_val)

    # Brightness
    plt.figure(figsize=(10, 5))
    plt.hist(brightness_person, bins=40, edgecolor='black', alpha=0.7,label='Person')
    plt.hist(brightness_no_person, bins=40, edgecolor='black', alpha=0.7,label='No person')
    plt.xlabel("Average Pixel Brightness (0 = Black, 255 = White)")
    plt.ylabel("Number of Images")
    plt.title("Distribution of Average Pixel Brightness")
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    plt.legend()
    plt.tight_layout()
    plt.show()

    # Contrast
    plt.figure(figsize=(10, 5))
    plt.hist(contrast_person, bins=40, edgecolor='black', alpha=0.6, label='Person')
    plt.hist(contrast_no_person, bins=40, edgecolor='black', alpha=0.6, label='No Person')
    plt.xlabel("Image Contrast (Standard Deviation of Luma)")
    plt.ylabel("Number of Images")
    plt.title("Distribution of Image Contrast")
    plt.legend()
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    plt.tight_layout()
    plt.show()