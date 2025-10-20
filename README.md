# Comparative Machine Learning Analysis
This repository contains a compilation of projects completed for the Soft Computing course at Lodz University of Technology (TUL). The primary goal was to explore, implement, and compare various machine learning techniques on practical classification and clustering tasks.

## Project Structure
This work is divided into three main experimental parts:

#### Part 1: Classical Algorithm Evaluation
**Objective:** To evaluate the performance of classical machine learning algorithms on fundamental classification and clustering tasks.

**Methods:** We analyzed how different scoring metrics for algorithms like K-means, DBSCAN, K-Nearest Neighbors (KNN), Support Vector Machines (SVM) and MLP networks influence the ability to recognize underlying data structures and separability. 

#### Part 2: Manual Feature Extraction for Image Classification with MLPs
**Objective:** To build and tune a Multi-Layer Perceptron (MLP) for image classification, focusing on the impact of manual feature engineering.

**Methods:** We manually extracted features from the MNIST and Imagenette datasets and used them to train flexible MLP models in PyTorch. This part involved extensive experimentation with data augmentation and hyperparameter tuning to understand their influence on model training and performance.

#### Part 3: Automated Feature Extraction with CNNs
**Objective:** To compare the performance of the MLP from Part 2 against a Convolutional Neural Network (CNN), which automates the feature extraction process.

**Methods:** We designed, trained, and evaluated CNN architectures in PyTorch on the same datasets. This allowed for a direct comparison, highlighting the significant performance gains achieved when features are learned automatically by the network.

## Results

### Collaboration
This project was developed collaboratively by a team of two. The workload was evenly distributed, with both members actively participating in designing the experiments, writing and adjusting the code, and analyzing the results.
