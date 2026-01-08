# MNIST Handwritten Digit Recognition with PyTorch

My first dive into neural networks! After spending time understanding the math behind neural networks, I wanted to actually code one from scratch using PyTorch. To make it more interesting (and honestly more fun), I built an interactive drawing app where you can draw digits and watch the neural network try to recognize them in real-time.

## The Journey

I started by implementing everything using numpy arrays to really understand what was happening under the hood. Once I had that working, I converted it to PyTorch. There's definitely a lot of abstraction in PyTorch (which is both good and bad), so I wrote really detailed comments throughout the code, both for myself and anyone else who's learning neural networks for the first time.

## What It Does

1. **Trains a 4-layer neural network** on the MNIST dataset (60,000 handwritten digits)
2. **Tests the model** on 10,000 unseen images (achieves ~97% accuracy)
3. **Opens a drawing window** where you can draw your own digits
4. **Processes your drawing** to match the MNIST format (this was the hardest part!)
5. **Predicts what digit you drew** using the trained model

## How to Run

### Install Dependencies

```bash
pip install -r requirements.txt
```

### Run the Program

```bash
python digits.py
```

The program will:
1. Train the neural network for 20 epochs (takes a few minutes)
2. Print the test accuracy
3. Open a drawing window

### Using the Drawing Window

- **Draw**: Click and drag to draw a digit
- **Get Prediction**: Release the mouse to see what the model thinks you drew
- **Clear**: Press 'C' to clear the screen and draw again

## The Challenge: `process_drawing()`

The toughest part was the `process_drawing()` function. Your messy mouse drawing needs to be converted into a clean 28×28 pixel image that looks like the MNIST training data. I had to:

1. Convert the colorful pygame canvas to grayscale
2. Find where you actually drew (crop out empty space)
3. Center the digit and make it square (so it doesn't get stretched)
4. Smooth it out to reduce pixelation
5. Resize to 28×28 pixels
6. Normalize the pixel values to match MNIST's format

Even with all this preprocessing, there's still a gap between what you draw and what MNIST looks like. I think this function could be improved further to get closer to that 97% accuracy the model achieves on real MNIST data. Right now it's probably around 80-90% accurate on user hand-drawn digits.

## What I Learned

- **The math behind neural networks**: Forward propagation, backpropagation, gradient descent, loss functions
- **Why ReLU matters**: Without activation functions, your 4-layer network just collapses into a single linear transformation
- **PyTorch basics**: Tensors, dataloaders, optimizers, loss functions
- **Computer vision preprocessing**: How much work goes into making images consistent for ML models
- **The gap between theory and practice**: A model that's 97% accurate on test data can still struggle with real-world inputs if preprocessing isn't perfect

## Neural Network Architecture

```
Input Layer:    784 neurons (28×28 pixels)
Hidden Layer 1: 256 neurons + ReLU
Hidden Layer 2: 256 neurons + ReLU  
Hidden Layer 3: 128 neurons + ReLU
Output Layer:   10 neurons (digits 0-9)

Optimizer: Adam (lr=0.001)
Loss: CrossEntropyLoss
Training: 20 epochs, batch size 64
```

## Future Improvements

- **Better preprocessing**: Make the drawing-to-MNIST conversion more accurate
- **Data augmentation**: Train on slightly rotated/shifted digits to handle messy drawings better
- **Thicker brush option**: Let users adjust the drawing thickness
- **Save the model**: Don't retrain every time you run the program
- **Show confidence**: Display the model's confidence percentage for each prediction

## Files

- `digits.py` - Main program (neural network + drawing interface)
- `requirements.txt` - Python dependencies
- `README.md` - This file
- `data/` - MNIST dataset (included so you don't have to download it)

## Acknowledgments

Thanks to the MNIST dataset creators and the PyTorch team for making this learning experience possible!