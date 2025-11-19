const tf = require('@tensorflow/tfjs-node');

/**
 * PilotNet - An End-to-End learning model for autonomous driving
 *
 * This model takes an image of the road ahead and outputs a steering angle.
 * Based on NVIDIA's End-to-End Deep Learning for Self-Driving Cars architecture.
 *
 * Architecture:
 * - 5 Convolutional layers
 * - 5 Fully connected layers
 * - Dropout for regularization
 * - Output: steering angle (scaled by atan * 2)
 */
class PilotNet {
  constructor() {
    this.model = null;
  }

  /**
   * Build the PilotNet model architecture
   * @param {Array} inputShape - Shape of input images [height, width, channels]
   * @returns {tf.LayersModel} The compiled model
   */
  buildModel(inputShape = [66, 200, 3]) {
    // Truncated normal initializer with stddev=0.1
    const kernelInitializer = tf.initializers.truncatedNormal({ stddev: 0.1 });
    // Constant initializer with value=0.1
    const biasInitializer = tf.initializers.constant({ value: 0.1 });

    // Input layer
    const input = tf.input({ shape: inputShape });

    // Convolutional layer 1: 24 filters, 5x5 kernel, stride 2
    let x = tf.layers.conv2d({
      filters: 24,
      kernelSize: 5,
      strides: 2,
      padding: 'valid',
      activation: 'relu',
      kernelInitializer: kernelInitializer,
      biasInitializer: biasInitializer,
      name: 'conv1'
    }).apply(input);

    // Convolutional layer 2: 36 filters, 5x5 kernel, stride 2
    x = tf.layers.conv2d({
      filters: 36,
      kernelSize: 5,
      strides: 2,
      padding: 'valid',
      activation: 'relu',
      kernelInitializer: kernelInitializer,
      biasInitializer: biasInitializer,
      name: 'conv2'
    }).apply(x);

    // Convolutional layer 3: 48 filters, 5x5 kernel, stride 2
    x = tf.layers.conv2d({
      filters: 48,
      kernelSize: 5,
      strides: 2,
      padding: 'valid',
      activation: 'relu',
      kernelInitializer: kernelInitializer,
      biasInitializer: biasInitializer,
      name: 'conv3'
    }).apply(x);

    // Convolutional layer 4: 64 filters, 3x3 kernel, stride 1
    x = tf.layers.conv2d({
      filters: 64,
      kernelSize: 3,
      strides: 1,
      padding: 'valid',
      activation: 'relu',
      kernelInitializer: kernelInitializer,
      biasInitializer: biasInitializer,
      name: 'conv4'
    }).apply(x);

    // Convolutional layer 5: 64 filters, 3x3 kernel, stride 1
    x = tf.layers.conv2d({
      filters: 64,
      kernelSize: 3,
      strides: 1,
      padding: 'valid',
      activation: 'relu',
      kernelInitializer: kernelInitializer,
      biasInitializer: biasInitializer,
      name: 'conv5'
    }).apply(x);

    // Flatten layer
    x = tf.layers.flatten({ name: 'flatten' }).apply(x);

    // Fully connected layer 1: 1164 units
    x = tf.layers.dense({
      units: 1164,
      activation: 'relu',
      kernelInitializer: kernelInitializer,
      biasInitializer: biasInitializer,
      name: 'fc1'
    }).apply(x);
    x = tf.layers.dropout({ rate: 0.2, name: 'dropout1' }).apply(x);

    // Fully connected layer 2: 100 units
    x = tf.layers.dense({
      units: 100,
      activation: 'relu',
      kernelInitializer: kernelInitializer,
      biasInitializer: biasInitializer,
      name: 'fc2'
    }).apply(x);
    x = tf.layers.dropout({ rate: 0.2, name: 'dropout2' }).apply(x);

    // Fully connected layer 3: 50 units
    x = tf.layers.dense({
      units: 50,
      activation: 'relu',
      kernelInitializer: kernelInitializer,
      biasInitializer: biasInitializer,
      name: 'fc3'
    }).apply(x);
    x = tf.layers.dropout({ rate: 0.2, name: 'dropout3' }).apply(x);

    // Fully connected layer 4: 10 units
    x = tf.layers.dense({
      units: 10,
      activation: 'relu',
      kernelInitializer: kernelInitializer,
      biasInitializer: biasInitializer,
      name: 'fc4'
    }).apply(x);
    x = tf.layers.dropout({ rate: 0.2, name: 'dropout4' }).apply(x);

    // Fully connected layer 5: 1 unit (output)
    x = tf.layers.dense({
      units: 1,
      kernelInitializer: kernelInitializer,
      biasInitializer: biasInitializer,
      name: 'fc5'
    }).apply(x);

    // Apply atan and scale by 2.0 (custom activation)
    // This maps the output to a bounded range suitable for steering angles
    const output = tf.layers.activation({
      activation: (x) => tf.mul(tf.atan(x), 2.0),
      name: 'steering_output'
    }).apply(x);

    // Create and compile model
    this.model = tf.model({ inputs: input, outputs: output, name: 'PilotNet' });

    return this.model;
  }

  /**
   * Compile the model with optimizer and loss function
   * @param {Object} options - Compilation options
   */
  compile(options = {}) {
    const {
      optimizer = tf.train.adam(0.001),
      loss = 'meanSquaredError',
      metrics = ['mae']
    } = options;

    if (!this.model) {
      throw new Error('Model must be built before compilation. Call buildModel() first.');
    }

    this.model.compile({
      optimizer: optimizer,
      loss: loss,
      metrics: metrics
    });
  }

  /**
   * Train the model
   * @param {tf.Tensor} xTrain - Training images
   * @param {tf.Tensor} yTrain - Training labels (steering angles)
   * @param {Object} options - Training options
   * @returns {Promise} Training history
   */
  async train(xTrain, yTrain, options = {}) {
    if (!this.model) {
      throw new Error('Model must be built and compiled before training.');
    }

    const {
      epochs = 50,
      batchSize = 32,
      validationSplit = 0.2,
      callbacks = []
    } = options;

    return await this.model.fit(xTrain, yTrain, {
      epochs,
      batchSize,
      validationSplit,
      callbacks
    });
  }

  /**
   * Predict steering angle for a single image or batch of images
   * @param {tf.Tensor} imageInput - Input image(s) with shape [batch, height, width, channels]
   * @returns {tf.Tensor} Predicted steering angle(s)
   */
  predict(imageInput) {
    if (!this.model) {
      throw new Error('Model must be built before prediction. Call buildModel() first.');
    }

    return this.model.predict(imageInput);
  }

  /**
   * Predict steering angle and return as a number (for single image)
   * @param {tf.Tensor} imageInput - Input image with shape [1, height, width, channels]
   * @returns {Promise<number>} Predicted steering angle
   */
  async predictSteering(imageInput) {
    const prediction = this.predict(imageInput);
    const value = await prediction.data();
    prediction.dispose();
    return value[0];
  }

  /**
   * Get model summary
   */
  summary() {
    if (!this.model) {
      throw new Error('Model must be built before getting summary. Call buildModel() first.');
    }
    this.model.summary();
  }

  /**
   * Save the model
   * @param {string} path - Path to save the model
   * @returns {Promise} Save result
   */
  async save(path) {
    if (!this.model) {
      throw new Error('Model must be built before saving.');
    }
    return await this.model.save(path);
  }

  /**
   * Load a saved model
   * @param {string} path - Path to load the model from
   * @returns {Promise} Load result
   */
  async load(path) {
    this.model = await tf.loadLayersModel(path);
    return this.model;
  }

  /**
   * Get activations from all convolutional layers
   * @param {tf.Tensor} imageInput - Input image with shape [1, height, width, channels]
   * @returns {Promise<Object>} Object containing layer names and their activation tensors
   */
  async getLayerActivations(imageInput) {
    if (!this.model) {
      throw new Error('Model must be built before getting activations. Call buildModel() first.');
    }

    const layerNames = ['conv1', 'conv2', 'conv3', 'conv4', 'conv5'];
    const activations = {};

    for (const layerName of layerNames) {
      const layer = this.model.getLayer(layerName);
      const tempModel = tf.model({
        inputs: this.model.input,
        outputs: layer.output
      });

      const activation = tempModel.predict(imageInput);
      activations[layerName] = activation;

      tempModel.dispose();
    }

    return activations;
  }

  /**
   * Get model architecture information
   * @returns {Array} Array of layer information objects
   */
  getArchitectureInfo() {
    if (!this.model) {
      throw new Error('Model must be built before getting architecture info. Call buildModel() first.');
    }

    return this.model.layers.map(layer => ({
      name: layer.name,
      className: layer.getClassName(),
      outputShape: layer.outputShape,
      inputShape: layer.inputShape,
      config: layer.getConfig()
    }));
  }

  /**
   * Dispose of the model and free memory
   */
  dispose() {
    if (this.model) {
      this.model.dispose();
      this.model = null;
    }
  }
}

module.exports = PilotNet;
