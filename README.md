# PilotNet.js

TensorFlow.js implementation of NVIDIA's PilotNet - An End-to-End Deep Learning model for autonomous driving.

## Overview

PilotNet is a convolutional neural network that learns to output steering angles directly from raw road images. This is a JavaScript/Node.js implementation of the original PilotNet architecture using TensorFlow.js.

**Reference:** [End to End Learning for Self-Driving Cars (NVIDIA, 2016)](https://arxiv.org/abs/1604.07316)

## Architecture

The network consists of:

- **5 Convolutional Layers:**
  - Conv1: 24 filters, 5x5 kernel, stride 2
  - Conv2: 36 filters, 5x5 kernel, stride 2
  - Conv3: 48 filters, 5x5 kernel, stride 2
  - Conv4: 64 filters, 3x3 kernel, stride 1
  - Conv5: 64 filters, 3x3 kernel, stride 1

- **5 Fully Connected Layers:**
  - FC1: 1164 units
  - FC2: 100 units
  - FC3: 50 units
  - FC4: 10 units
  - FC5: 1 unit (steering angle output)

- **Regularization:**
  - Dropout (rate=0.2) after each fully connected layer

- **Output Activation:**
  - `steering = atan(x) * 2` - Maps output to bounded range suitable for steering angles

## Installation

```bash
npm install
```

## Usage

### Basic Usage

```javascript
const tf = require('@tensorflow/tfjs-node');
const PilotNet = require('./src/pilotnet');

// Create and build model
const pilotnet = new PilotNet();
pilotnet.buildModel([66, 200, 3]); // Input shape: 66x200 RGB images

// Compile model
pilotnet.compile({
  optimizer: tf.train.adam(0.001),
  loss: 'meanSquaredError',
  metrics: ['mae']
});

// Make prediction
const image = tf.randomNormal([1, 66, 200, 3]); // Your road image here
const steeringAngle = await pilotnet.predictSteering(image);

console.log(`Predicted steering angle: ${steeringAngle} radians`);

// Clean up
image.dispose();
pilotnet.dispose();
```

### Training

```javascript
// Prepare your training data
const xTrain = tf.tensor4d(images); // Shape: [numSamples, 66, 200, 3]
const yTrain = tf.tensor2d(steeringAngles); // Shape: [numSamples, 1]

// Train the model
await pilotnet.train(xTrain, yTrain, {
  epochs: 50,
  batchSize: 32,
  validationSplit: 0.2
});

// Save trained model
await pilotnet.save('file://./my_model');
```

### Loading a Saved Model

```javascript
const pilotnet = new PilotNet();
await pilotnet.load('file://./my_model/model.json');

// Use the loaded model
const prediction = await pilotnet.predictSteering(image);
```

## Network Visualization

This project includes an interactive web-based visualization tool to explore the PilotNet architecture and visualize feature maps from each convolutional layer.

### How to Use the Visualization

1. Open `visualize.html` in a web browser (Chrome, Firefox, or Safari recommended)
2. The page will automatically display the complete network architecture
3. Upload your own image or click "使用随机示例图片" to generate a sample road image
4. View the feature maps from all 5 convolutional layers

### Features

- **Network Architecture Visualization**: Interactive display of all layers with detailed information about each layer's configuration and shape
- **Feature Map Visualization**: View activation maps from all convolutional layers (conv1 through conv5)
- **Interactive Interface**: Click on any feature map to view it in full size
- **Model Statistics**: See total layers, parameters, and architecture details at a glance

### Browser API Methods

The browser version (`src/pilotnet-browser.js`) includes additional methods for visualization:

- `getLayerActivations(imageInput)` - Get activation tensors from all convolutional layers
  - Returns: Promise<Object> with layer names as keys and activation tensors as values

- `getArchitectureInfo()` - Get detailed information about each layer
  - Returns: Array of layer information objects including name, type, shapes, and configuration

## Examples

Run the included examples:

```bash
# Basic usage example
node examples/basic_usage.js

# Training example with synthetic data
node examples/training_example.js

# Run tests
npm test
```

For network visualization, simply open `visualize.html` in your web browser - no server required!

## API Reference

### `PilotNet`

#### Methods

- `buildModel(inputShape)` - Build the model architecture
  - `inputShape`: Array [height, width, channels] (default: [66, 200, 3])
  - Returns: tf.LayersModel

- `compile(options)` - Compile the model
  - `options.optimizer`: Optimizer (default: Adam with lr=0.001)
  - `options.loss`: Loss function (default: 'meanSquaredError')
  - `options.metrics`: Metrics to track (default: ['mae'])

- `train(xTrain, yTrain, options)` - Train the model
  - `xTrain`: Training images (tf.Tensor)
  - `yTrain`: Training labels (tf.Tensor)
  - `options.epochs`: Number of epochs (default: 50)
  - `options.batchSize`: Batch size (default: 32)
  - `options.validationSplit`: Validation split (default: 0.2)
  - Returns: Promise with training history

- `predict(imageInput)` - Predict steering angle(s)
  - `imageInput`: Image tensor [batch, height, width, channels]
  - Returns: tf.Tensor with predictions

- `predictSteering(imageInput)` - Predict single steering angle
  - `imageInput`: Single image tensor [1, height, width, channels]
  - Returns: Promise<number> - Steering angle in radians

- `summary()` - Display model architecture summary

- `save(path)` - Save the model
  - `path`: Save path (e.g., 'file://./model')
  - Returns: Promise

- `load(path)` - Load a saved model
  - `path`: Model path (e.g., 'file://./model/model.json')
  - Returns: Promise

- `getLayerActivations(imageInput)` - Get activations from all convolutional layers
  - `imageInput`: Input image tensor [1, height, width, channels]
  - Returns: Promise<Object> - Object with layer names as keys and activation tensors as values

- `getArchitectureInfo()` - Get detailed model architecture information
  - Returns: Array of layer information objects

- `dispose()` - Free model memory

## Input Image Preprocessing

PilotNet expects input images with shape `[66, 200, 3]` (height=66, width=200, RGB channels).

Before feeding images to the model:

1. Resize images to 200x66 pixels
2. Normalize pixel values to [0, 1] or [-1, 1] range
3. Ensure RGB channel ordering

Example preprocessing:

```javascript
const preprocessImage = (imageData) => {
  return tf.tidy(() => {
    // Assuming imageData is a tensor with shape [height, width, 3]
    let processed = tf.image.resizeBilinear(imageData, [66, 200]);
    // Normalize to [0, 1]
    processed = processed.div(255.0);
    // Add batch dimension
    processed = processed.expandDims(0);
    return processed;
  });
};
```

## Output Format

The model outputs steering angles in radians. The output activation `atan(x) * 2` bounds the output to approximately `[-π, π]` radians.

To convert to degrees:
```javascript
const degrees = radians * (180 / Math.PI);
```

## Project Structure

```
pilotnet-js/
├── src/
│   ├── pilotnet.js          # Main PilotNet implementation (Node.js)
│   └── pilotnet-browser.js  # Browser version for visualization
├── examples/
│   ├── basic_usage.js       # Basic usage example
│   ├── training_example.js  # Training example
│   └── test.js             # Test suite
├── visualize.html           # Interactive network visualization tool
├── package.json
└── README.md
```

## Requirements

- Node.js >= 14.x
- @tensorflow/tfjs >= 4.15.0
- @tensorflow/tfjs-node >= 4.15.0

## License

MIT

## Credits

Based on NVIDIA's End-to-End Deep Learning for Self-Driving Cars:
- Paper: https://arxiv.org/abs/1604.07316
- Blog: https://developer.nvidia.com/blog/deep-learning-self-driving-cars/

## Notes

- This implementation uses the same architecture as the original PilotNet
- All layer initializers match the original implementation (truncated normal with stddev=0.1)
- The model is designed for educational and research purposes
- For production use, proper training data and validation are essential
