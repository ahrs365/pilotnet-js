const tf = require('@tensorflow/tfjs-node');
const PilotNet = require('../src/pilotnet');

/**
 * Training example for PilotNet
 * This demonstrates how to train the model with synthetic data
 */

async function main() {
  console.log('=== PilotNet Training Example ===\n');

  // Create and build model
  const pilotnet = new PilotNet();
  pilotnet.buildModel([66, 200, 3]);
  console.log('1. Model built');

  // Compile model
  pilotnet.compile({
    optimizer: tf.train.adam(0.0001),
    loss: 'meanSquaredError',
    metrics: ['mae']
  });
  console.log('2. Model compiled\n');

  // Create synthetic training data
  // In real usage, this would be actual road images and corresponding steering angles
  const numSamples = 1000;
  console.log(`3. Generating ${numSamples} synthetic training samples...`);

  const xTrain = tf.randomNormal([numSamples, 66, 200, 3]);
  // Generate random steering angles between -1 and 1 radians
  const yTrain = tf.randomUniform([numSamples, 1], -1, 1);

  console.log('   Training data shape:', xTrain.shape);
  console.log('   Training labels shape:', yTrain.shape);

  // Set up callbacks
  const callbacks = {
    onEpochEnd: async (epoch, logs) => {
      console.log(
        `Epoch ${epoch + 1}: ` +
        `loss = ${logs.loss.toFixed(4)}, ` +
        `mae = ${logs.mae.toFixed(4)}, ` +
        `val_loss = ${logs.val_loss.toFixed(4)}, ` +
        `val_mae = ${logs.val_mae.toFixed(4)}`
      );
    }
  };

  // Train the model
  console.log('\n4. Starting training...\n');
  const history = await pilotnet.train(xTrain, yTrain, {
    epochs: 5,
    batchSize: 32,
    validationSplit: 0.2,
    callbacks: [callbacks]
  });

  console.log('\n5. Training complete!');

  // Test prediction on a new sample
  console.log('\n6. Testing prediction on a new sample...');
  const testImage = tf.randomNormal([1, 66, 200, 3]);
  const predictedAngle = await pilotnet.predictSteering(testImage);

  console.log(`   Predicted steering angle: ${predictedAngle.toFixed(4)} radians`);
  console.log(`   Predicted steering angle: ${(predictedAngle * 180 / Math.PI).toFixed(2)} degrees`);

  // Save the model (optional)
  console.log('\n7. Saving model...');
  await pilotnet.save('file://./trained_model');
  console.log('   Model saved to ./trained_model');

  // Clean up
  xTrain.dispose();
  yTrain.dispose();
  testImage.dispose();
  pilotnet.dispose();

  console.log('\n8. Cleaned up resources');
  console.log('\n=== Training Example Complete ===');
}

// Run the example
main().catch(console.error);
