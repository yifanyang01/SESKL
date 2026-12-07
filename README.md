# SESKL

## Requirements

MATLAB with Image Processing Toolbox and Statistics and Machine Learning Toolbox.

## Data Preparation

Place the following files in the project's `Dataset` folder:

- `Indian_pines_corrected.mat`, containing `indian_pines_corrected`.
- `Indian_pines_gt.mat`, containing `indian_pines_gt`.

## Running the Model

Open the project directory in MATLAB. If LIBSVM has not been compiled, configure a C/C++ compiler and run:

```matlab
mex -setup C
mex -setup C++
cd third_party/libsvm/matlab
make
cd ../../..
```

Run with the default random seeds `[0 1 2 3 4]`:

```matlab
Demo
```

To customize the seeds or data directory and save the returned results:

```matlab
results = Demo([], [0 1 2 3 4]);
% results = Demo('D:/your/dataset', [0 1 2]);
```

The program reports OA, AA, Kappa, per-class accuracy, and total, training, and testing times for each run, together with means and standard deviations across runs. Accuracy is evaluated on held-out labeled samples. OA, AA, and per-class accuracy are percentages; times are in seconds. Training time includes feature extraction and SVM training.
