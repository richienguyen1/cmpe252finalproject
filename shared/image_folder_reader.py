from pathlib import Path
import numpy as np
from PIL import Image

class FolderReader:

    folderPath: str
    imageDataArray: list

    def __init__(self, folderPath: str):
        self.folderPath = folderPath
        self.imageDataArray = []
    
    def read_folder(self) -> list:
        try:
            print(f"folder {self.folderPath}")
            inputFolder = Path(self.folderPath)
            imageFiletypes = {".png", ".jpg", ".jpeg", ".bmp", ".tiff"}
            for imagePaths in inputFolder.iterdir():
                if imagePaths.suffix.lower() in imageFiletypes:
                    with Image.open(imagePaths) as image:
                        rgbImage = image.convert("RGB")
                        flattenedImage = np.asarray(rgbImage).reshape(-1, 3)
                        self.imageDataArray.append(flattenedImage)
            return self.imageDataArray
        except Exception as e:
            print(f"error in reading folder: {e}")


if __name__ == "__main__":
    print("this is to be used as a module for the kmeans and mean shift programs")