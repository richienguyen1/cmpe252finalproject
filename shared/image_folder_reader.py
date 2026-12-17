from pathlib import Path
import numpy as np
from PIL import Image

class FolderReader:

    folderPath: str
    imageDataArray: list
    augmentDataArray: list
    augmentation: str | None

    def __init__(self, folderPath: str, augmentation: str | None = None):
        self.folderPath = folderPath
        self.imageDataArray = []
        self.augmentDataArray = []
        self.augmentation = augmentation
    
    def read_folder(self) -> None:
        try:
            print(f"folder {self.folderPath}")
            inputFolder = Path(self.folderPath)
            imageFiletypes = {".png", ".jpg", ".jpeg", ".bmp", ".tiff"}
            for imagePaths in inputFolder.iterdir():
                if imagePaths.suffix.lower() in imageFiletypes:
                    with Image.open(imagePaths) as image:
                        rgbImage = image.convert("RGB")
                        if (self.augmentation is not None):
                            if (self.augmentation == "horizontal_flip"):
                                rgbAug = rgbImage.transpose(Image.FLIP_LEFT_RIGHT)
                            elif (self.augmentation == "vertical_flip"):
                                rgbAug = rgbImage.transpose(Image.FLIP_TOP_BOTTOM)
                            elif (self.augmentation == "both"):
                                rgbAug = rgbImage.transpose(Image.FLIP_LEFT_RIGHT)
                                rgbAug = rgbAug.transpose(Image.FLIP_TOP_BOTTOM)
                            flattenedAug = np.asarray(rgbAug).reshape(-1, 3)
                            self.augmentDataArray.append(flattenedAug)
                        flattenedImage = np.asarray(rgbImage).reshape(-1, 3)
                        self.imageDataArray.append(flattenedImage)
                        
        except Exception as e:
            print(f"error in reading folder: {e}")


if __name__ == "__main__":
    print("this is to be used as a module for the kmeans and mean shift programs")