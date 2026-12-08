
from shared.image_folder_reader import FolderReader as FolderReaderClass
from sklearn.cluster import KMeans, MeanShift, estimate_bandwidth
from sklearn.metrics import silhouette_score
import time


class BaseClustering:
    dataset: list #set of images
    scoreSampleSize = 0 #sample size for silhouette scores
    

    def __init__(self):
        self.scoreSampleSize = 1000

    def __init__(self, dataset: list):
        self.scoreSampleSize = 1000
        self.dataset = dataset

    def calculate_silhouette(self, originalData, fitLabel) -> None: #calculate and add silhouette score to list
        self.silhouetteList.append(silhouette_score(originalData, fitLabel, sample_size=self.scoreSampleSize))

    def calculate_avg_silhouette(self) -> float:
        if len(self.silhouetteList) == 0:
            return 0.0
        return sum(self.silhouetteList) / len(self.silhouetteList)

    def calculate_avg_process_time(self) -> float:
        if len(self.processTimeList) == 0:
            return 0.0
        return sum(self.processTimeList) / len(self.processTimeList)

    def evaluate_clustering(self):
        pass
        
class KMeansClustering(BaseClustering):
    k: int
    silhouetteList = [] #list containing all silhouette scores for each dataset image
    processTimeList = [] #list containing all process times (ms) for each dataset image

    def __init__(self, dataset: list, k: int):
        self.scoreSampleSize = 1000
        self.dataset = dataset
        self.k = k
    
    def evaluate_clustering(self):
        try:
            for image in self.dataset:
                startTimeKMeans = time.perf_counter()
                kmeans = KMeans(n_clusters=self.k, random_state=0)
                outputLabels = kmeans.fit_predict(image)
                #print(outputLabels)
                self.calculate_silhouette(image, outputLabels)
                endTimeKMeans = time.perf_counter()
                elapsedTimeKMeans = endTimeKMeans - startTimeKMeans
                self.processTimeList.append(elapsedTimeKMeans * 1000)
                print(f"finished processing kmeans image in {elapsedTimeKMeans * 1000}ms")
            print(self.silhouetteList)
            print(self.processTimeList)
        except Exception as e:
            print(f"error in kmeans: {e}")

class MeanShiftClustering(BaseClustering):
    silhouetteList = [] #list containing all silhouette scores for each dataset image
    processTimeList = [] #list containing all process times (ms) for each dataset image

    def __init__(self, dataset: list):
        self.scoreSampleSize = 1000
        self.dataset = dataset

    def evaluate_clustering(self):
        try:
            for image in self.dataset:
                startTimeMeanShift = time.perf_counter()
                bandwidth = estimate_bandwidth(image, quantile=0.2, n_samples=1000, random_state = 0)
                #print(bandwidth)
                meanshift = MeanShift(bandwidth=bandwidth, bin_seeding=True)
                outputLabels = meanshift.fit_predict(image)
                #print(outputLabels)
                self.calculate_silhouette(image, outputLabels)
                endTimeMeanShift = time.perf_counter()
                elapsedTimeMeanShift = endTimeMeanShift - startTimeMeanShift
                self.processTimeList.append(elapsedTimeMeanShift * 1000)
                print(f"finished processing meanshift image in {elapsedTimeMeanShift * 1000}ms")
            print(self.silhouetteList)
            print(self.processTimeList)
        except Exception as e:
            print(f"error in meanshift: {e}")

def main():

    imageDatasetReader = FolderReaderClass("./image_dataset/")
    imageDataset = imageDatasetReader.read_folder()

    print("kmeans")
    KMeansHandler = KMeansClustering(dataset=imageDataset, k=8)
    KMeansHandler.evaluate_clustering()
    
    
    print("mean shift")
    MeanShiftHandler = MeanShiftClustering(dataset=imageDataset)
    MeanShiftHandler.evaluate_clustering()    

    print(f"average kmeans silhouette score: {KMeansHandler.calculate_avg_silhouette()}")
    print(f"average kmeans process time: {KMeansHandler.calculate_avg_process_time()}ms")
    print(f"average mean shift silhouette score: {MeanShiftHandler.calculate_avg_silhouette()}")
    print(f"average mean shift process time: {MeanShiftHandler.calculate_avg_process_time()}ms")


if __name__ == "__main__":
    main()
