
from shared.image_folder_reader import FolderReader as FolderReaderClass
from sklearn.cluster import KMeans, MeanShift, estimate_bandwidth
from sklearn.metrics import silhouette_score, adjusted_rand_score
from sklearn.preprocessing import StandardScaler
import time
import argparse
import numpy as np

class BaseClustering:
    dataset: list #set of images
    augmentDataset : list #augmented dataset for clustering
    scoreSampleSize = 0 #sample size for silhouette scores
    
    def __init__(self):
        self.scoreSampleSize = 500

    def __init__(self, dataset: list):
        self.scoreSampleSize = 500
        self.dataset = dataset

    def calculate_silhouette(self, originalData, fitLabel) -> None: #calculate and add silhouette score to list
        self.silhouetteList.append(silhouette_score(originalData, fitLabel, sample_size=self.scoreSampleSize))

    def calculate_ars(self, trueData, augData) -> None: #calculate and add adjusted rand score to list
        self.adjustedRandList.append(adjusted_rand_score(augData, trueData))

    def calculate_avg_silhouette(self) -> float:
        if len(self.silhouetteList) == 0:
            return 0.0
        return sum(self.silhouetteList) / len(self.silhouetteList)

    def calculate_avg_ars(self) -> float:
        if len(self.adjustedRandList) == 0:
            return 0.0
        return sum(self.adjustedRandList) / len(self.adjustedRandList)

    def calculate_avg_process_time(self, processTimes: list) -> float:
        if len(processTimes) == 0:
            return 0.0
        return sum(processTimes) / len(processTimes)

    def evaluate_clustering(self):
        pass
    def evaluate_augment(self):
        pass
        
class KMeansClustering(BaseClustering):
    k: int
    silhouetteList = [] #list containing all silhouette scores for each dataset image
    adjustedRandList = [] #list containing all adjusted rand scores for each dataset image
    processTimeList = [] #list containing all process times (ms) for each dataset image

    def __init__(self, dataset: list, augment: list, k: int):
        self.scoreSampleSize = 500
        self.dataset = dataset
        self.augmentDataset = augment
        self.k = k
    
    def evaluate_clustering(self):
        try:
            for i in range(len(self.dataset)):
                startTimeKMeans = time.perf_counter()#processing time for clustering fit prediction
                kmeans = KMeans(n_clusters=self.k, random_state=0)
                outputLabels = kmeans.fit_predict(self.dataset[i])
                self.calculate_silhouette(self.dataset[i], outputLabels)
                endTimeKMeans = time.perf_counter()
                self.processTimeList.append((endTimeKMeans - startTimeKMeans) * 1000)

                if len(self.augmentDataset) > 0:
                    startTimeKMeans = time.perf_counter()#processing time for clustering fit prediction
                    augmentLabels = kmeans.fit_predict(self.augmentDataset[i])
                    self.calculate_ars(outputLabels, augmentLabels)
                    endTimeKMeans = time.perf_counter()
                    self.processTimeList.append((endTimeKMeans - startTimeKMeans) * 1000)
            print(f"kmeans | total time: {sum(self.processTimeList)}ms | avg time: {self.calculate_avg_process_time(self.processTimeList)}ms | standard deviation: {np.std(self.processTimeList)}ms")
            print(f"kmeans | avg score: {self.calculate_avg_silhouette()} | standard deviation: {np.std(self.silhouetteList)}")   
            if (len(self.augmentDataset) > 0):
                print(f"kmeans | avg adjusted rand score: {self.calculate_avg_ars()} | standard deviation: {np.std(self.adjustedRandList)}")
        except Exception as e:
            print(f"error in kmeans: {e}")

class MeanShiftClustering(BaseClustering):
    silhouetteList = [] #list containing all silhouette scores for each dataset image
    adjustedRandList = [] #list containing all adjusted rand scores for each dataset image
    processTimeList = [] #list containing all process times (ms) for each dataset image

    def __init__(self, dataset: list, augment: list):
        self.scoreSampleSize = 500
        self.dataset = dataset
        self.augmentDataset = augment

    def evaluate_clustering(self):
        try:
            for i in range(len(self.dataset)):
                startTimeMeanShift = time.perf_counter()
                bandwidth = estimate_bandwidth(self.dataset[i], quantile=0.1, n_samples=500, random_state = 0)
                meanshift = MeanShift(bandwidth=bandwidth, bin_seeding=True, n_jobs=-1)
                outputLabels = meanshift.fit_predict(self.dataset[i])
                self.calculate_silhouette(self.dataset[i], outputLabels)
                endTimeMeanShift = time.perf_counter()
                self.processTimeList.append((endTimeMeanShift - startTimeMeanShift) * 1000)

                if len(self.augmentDataset) > 0:
                    startTimeMeanShift = time.perf_counter()
                    bandwidth = estimate_bandwidth(self.augmentDataset[i], quantile=0.1, n_samples=500, random_state = 0)
                    meanshift = MeanShift(bandwidth=bandwidth, bin_seeding=True, n_jobs=-1)
                    augmentLabels = meanshift.fit_predict(self.augmentDataset[i])
                    self.calculate_ars(outputLabels, augmentLabels)
                    endTimeMeanShift = time.perf_counter()
                    self.processTimeList.append((endTimeMeanShift - startTimeMeanShift) * 1000)
            print(f"meanshift | total time: {sum(self.processTimeList)}ms | avg time: {self.calculate_avg_process_time(self.processTimeList)}ms | standard deviation: {np.std(self.processTimeList)}ms")
            print(f"meanshift | avg score: {self.calculate_avg_silhouette()} | standard deviation: {np.std(self.silhouetteList)}")
            if (len(self.augmentDataset) > 0):
                print(f"meanshift | avg adjusted rand score: {self.calculate_avg_ars()} | standard deviation: {np.std(self.adjustedRandList)}")
        
        except Exception as e:
            print(f"error in meanshift: {e}")

def main():
    args = parser.parse_args()
    imageDatasetReader = FolderReaderClass(args.image_folder, args.augmentation)
    imageDatasetReader.read_folder()
    imageDataset = imageDatasetReader.imageDataArray
    augmentDataset = imageDatasetReader.augmentDataArray

    if args.algorithm == "kmeans":
        print(f"running kmeans algorithm with k = {args.k}")
        KMeansHandler = KMeansClustering(dataset=imageDataset, augment=augmentDataset, k=args.k)
        KMeansHandler.evaluate_clustering()
    elif args.algorithm == "mean_shift":
        print("running mean shift algorithm")
        MeanShiftHandler = MeanShiftClustering(dataset=imageDataset, augment=augmentDataset)
        MeanShiftHandler.evaluate_clustering()    
        
    

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="")
    parser.add_argument("--image_folder", help="folder containing image dataset", required=True)
    parser.add_argument("--algorithm", help="kmeans or mean shift clustering algorithm to use", choices=["kmeans", "mean_shift"], required=True)
    parser.add_argument("--k", help="k value to use for kmeans algorithm", type=int, default=8)
    parser.add_argument("--augmentation", help="transformation method to use for augmentation", choices=["horizontal_flip", "vertical_flip", "both"])
    main()
