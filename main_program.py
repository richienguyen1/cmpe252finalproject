
from shared.image_folder_reader import FolderReader as FolderReaderClass
from sklearn.cluster import KMeans, MeanShift, estimate_bandwidth
from sklearn.metrics import silhouette_score, adjusted_rand_score
from sklearn.preprocessing import StandardScaler
import time
import argparse


class BaseClustering:
    dataset: list #set of images
    augmentDataset : list #augmented dataset for clustering
    scoreSampleSize = 0 #sample size for silhouette scores
    
    def __init__(self):
        self.scoreSampleSize = 1000

    def __init__(self, dataset: list):
        self.scoreSampleSize = 1000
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
    processTimeListAug = [] #list containing all process times (ms) for each dataset image

    def __init__(self, dataset: list, augment: list, k: int):
        self.scoreSampleSize = 1000
        self.dataset = dataset
        self.augmentDataset = augment
        self.k = k
    
    def evaluate_clustering(self):
        try:
            for i in range(len(self.dataset)):
                startTimeKMeans = time.perf_counter()
                kmeans = KMeans(n_clusters=self.k, random_state=0)
                outputLabels = kmeans.fit_predict(self.dataset[i])
                augmentLabels = kmeans.fit_predict(self.augmentDataset[i])
                #print(outputLabels)
                self.calculate_silhouette(self.dataset[i], outputLabels)
                self.calculate_ars(outputLabels, augmentLabels)
                endTimeKMeans = time.perf_counter()
                elapsedTimeKMeans = endTimeKMeans - startTimeKMeans
                self.processTimeList.append(elapsedTimeKMeans * 1000)
                print(f"finished processing kmeans image in {elapsedTimeKMeans * 1000}ms")
            print(self.silhouetteList)
            print(self.adjustedRandList)
            print(self.processTimeList)
        except Exception as e:
            print(f"error in kmeans: {e}")


class MeanShiftClustering(BaseClustering):
    silhouetteList = [] #list containing all silhouette scores for each dataset image
    adjustedRandList = [] #list containing all adjusted rand scores for each dataset image
    processTimeList = [] #list containing all process times (ms) for each dataset image
    processTimeListAug = [] #list containing all process times (ms) for each dataset image

    def __init__(self, dataset: list, augment: list):
        self.scoreSampleSize = 1000
        self.dataset = dataset
        self.augmentDataset = augment

    def evaluate_clustering(self):
        try:
            for i in range(len(self.dataset)):
                startTimeMeanShift = time.perf_counter()
                bandwidth = estimate_bandwidth(self.dataset[i], quantile=0.1, n_samples=1000, random_state = 0)
                #print(bandwidth)
                meanshift = MeanShift(bandwidth=bandwidth, bin_seeding=True, n_jobs=-1)
                outputLabels = meanshift.fit_predict(self.dataset[i])
                augmentLabels = meanshift.fit_predict(self.augmentDataset[i])
                #print(outputLabels)
                self.calculate_silhouette(self.dataset[i], outputLabels)
                self.calculate_ars(outputLabels, augmentLabels)
                endTimeMeanShift = time.perf_counter()
                elapsedTimeMeanShift = endTimeMeanShift - startTimeMeanShift
                self.processTimeList.append(elapsedTimeMeanShift * 1000)
                print(f"finished processing meanshift image in {elapsedTimeMeanShift * 1000}ms")
            print(self.silhouetteList)
            print(self.adjustedRandList)
            print(self.processTimeList)
        except Exception as e:
            print(f"error in meanshift: {e}")

def main():

    args = parser.parse_args()
    imageDatasetReader = FolderReaderClass(args.image_folder)
    imageDatasetReader.read_folder()
    imageDataset = imageDatasetReader.imageDataArray
    augmentDataset = imageDatasetReader.augmentDataArray

    if args.algorithm == "kmeans":
        print(f"running kmeans algorithm with k = {args.k}")
        KMeansHandler = KMeansClustering(dataset=imageDataset, augment=augmentDataset, k=args.k)
        KMeansHandler.evaluate_clustering()
        print(f"average kmeans silhouette score: {KMeansHandler.calculate_avg_silhouette()}")
        print(f"average kmeans adjusted rand score: {KMeansHandler.calculate_avg_ars()}")
        print(f"average kmeans process time: {KMeansHandler.calculate_avg_process_time(KMeansHandler.processTimeList)}ms")
    elif args.algorithm == "mean_shift":
        print("running mean shift algorithm")
        MeanShiftHandler = MeanShiftClustering(dataset=imageDataset, augment=augmentDataset)
        MeanShiftHandler.evaluate_clustering()    
        print(f"average mean shift silhouette score: {MeanShiftHandler.calculate_avg_silhouette()}")
        print(f"average mean shift adjusted rand score: {MeanShiftHandler.calculate_avg_ars()}")
        print(f"average mean shift process time: {MeanShiftHandler.calculate_avg_process_time(MeanShiftHandler.processTimeList)}ms")
    

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="")
    parser.add_argument("--image_folder", help="folder containing image dataset", required=True)
    parser.add_argument("--algorithm", help="kmeans or mean shift clustering algorithm to use", choices=["kmeans", "mean_shift"], required=True)
    parser.add_argument("--k", help="k value to use for kmeans algorithm", type=int, default=8)
    main()
