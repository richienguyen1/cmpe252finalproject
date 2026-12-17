# CMPE252 Final Project Code Repo
final project for cmpe252 involving comparing performance and accuracy between the kmeans and mean shift clustering algorithms

## Installation Instructions
1. Open a command terminal
2. Run `pip install -r requirements.txt` in the terminal to install all dependencies

## Running Instructions After Installation
1. Open a command terminal
2. Run `python main_program.py --image_folder [folder] ' --algorithm [kmeans | mean_shift] <--k [k]> <--augment [horizontal_flip | vertical_flip | both]>` in the terminal to run and calculate processing times, silhouette scores, and adjusted rand indexes (if augments are included) for the specified image folder