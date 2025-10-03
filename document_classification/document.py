import os
import shutil
import zipfile
from PIL import Image
from transformers import AutoImageProcessor, AutoModelForImageClassification
import torch
from google.colab import files  # For download

# Load processor & model
processor = AutoImageProcessor.from_pretrained("microsoft/dit-base-finetuned-rvlcdip")
model = AutoModelForImageClassification.from_pretrained("microsoft/dit-base-finetuned-rvlcdip")

def classify_and_organize(input_zip="/content/newone.zip", output_folder="/content/classified_docs", zip_name="/content/classified_docs.zip"):
    # Step 1: Extract uploaded ZIP
    extracted_folder = "/content/extracted_docs"
    if os.path.exists(extracted_folder):
        shutil.rmtree(extracted_folder)
    os.makedirs(extracted_folder, exist_ok=True)

    with zipfile.ZipFile(input_zip, 'r') as zip_ref:
        zip_ref.extractall(extracted_folder)

    # Step 2: Create output folder
    if os.path.exists(output_folder):
        shutil.rmtree(output_folder)
    os.makedirs(output_folder, exist_ok=True)

    # Step 3: Process each extracted file
    for root, _, filenames in os.walk(extracted_folder):   # ✅ changed 'files' → 'filenames'
        for file in filenames:
            file_path = os.path.join(root, file)

            try:
                # Open image
                image = Image.open(file_path).convert("RGB")
                inputs = processor(images=image, return_tensors="pt")

                with torch.no_grad():
                    outputs = model(**inputs)
                    predicted_class_id = outputs.logits.argmax(-1).item()
                    predicted_label = model.config.id2label[predicted_class_id]

                # Create folder for predicted label
                class_folder = os.path.join(output_folder, predicted_label)
                os.makedirs(class_folder, exist_ok=True)

                # Copy file into the label folder
                shutil.copy(file_path, os.path.join(class_folder, file))

                print(f"{file} → {predicted_label}")

            except Exception as e:
                print(f"Skipping {file}: {e}")

    # Step 4: Create a zip of the organized folders
    with zipfile.ZipFile(zip_name, 'w') as zipf:
        for root, _, filenames in os.walk(output_folder):   # ✅ changed here also
            for f in filenames:
                zipf.write(os.path.join(root, f),
                           os.path.relpath(os.path.join(root, f), output_folder))

    print(f"\n✅ All files classified and zipped → {zip_name}")

    # Step 5: Provide download link
    files.download(zip_name)   # ✅ Now this refers to google.colab.files

# Run function
classify_and_organize()
