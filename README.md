# Deep learning assignment 3: dataset bias and small CNNs

Coursework. One notebook, `PA3_deeeplearning_25280095.ipynb`, in two parts.

**Part 1, by-hand gradients.** Small worked examples of a convolution, ReLU, max pooling and layer norm, with the gradients checked against PyTorch autograd (for example the printed `dL/dV` and `dL/dW` for a 2x2 kernel).

**Part 2, colour-biased image classification.** The training set is 60,000 RGB images of 28x28 (10,000 in the test set) in which the class label correlates with colour, so a model can score well by learning the colour instead of the shape. The test set is "unbiased", with that correlation removed. The notebook compares three models on it:

| Model | Size | Unbiased test accuracy (as printed in the notebook) |
| --- | --- | --- |
| Small CNN with a 50,000-parameter limit | 47,514 params | 95.11% |
| A second, smaller encoder (`NeuralNexus`) | 23,402 weights | about 88 to 90% over the last epochs |
| ImageNet-pretrained ResNet-18, only the head trained | 5,130 trainable of 11.2M | 75.51% |

The same notebook has plots of the input colour distributions that show where the shortcut comes from, and per-class accuracy on the unbiased set.

## Running it

The datasets are loaded from local `.pt` tensor files that are not in this repository, so the notebook cannot be re-run from a clean clone. It needs PyTorch, torchvision, NumPy, scikit-learn and matplotlib, and was run on GPUs (the ResNet run used `DataParallel` on two).
