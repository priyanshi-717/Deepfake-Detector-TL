import os

dataset_path = "data/downloaded_dataset"

for folder in ["real", "fake"]:
    folder_path = os.path.join(dataset_path, folder)

    files = os.listdir(folder_path)

    print(f"\n{folder.upper()} IMAGES")
    print("Total files:", len(files))
    print("First 5 filenames:")

    for filename in files[:5]:
        print(filename)