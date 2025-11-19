const tf = require('@tensorflow/tfjs-node');
const PilotNet = require('../src/pilotnet');

/**
 * Basic usage example of PilotNet
 * This demonstrates how to create, build, and use the PilotNet model
 */

async function main() {
  console.log('=== PilotNet Basic Usage Example ===\n');

  // Create PilotNet instance
  const pilotnet = new PilotNet();
  console.log('1. Created PilotNet instance');

  // Build the model with default input shape [66, 200, 3]
  // This is the standard input size for PilotNet (66x200 RGB images)
  pilotnet.buildModel([66, 200, 3]);
  console.log('2. Built model with input shape [66, 200, 3]');

  // Display model summary
  console.log('\n3. Model Architecture:');
  pilotnet.summary();

  // Compile the model
  pilotnet.compile({
    optimizer: tf.train.adam(0.001),
    loss: 'meanSquaredError',
    metrics: ['mae']
  });
  console.log('\n4. Compiled model with Adam optimizer and MSE loss');

  // Create a dummy input image (batch_size=1, height=66, width=200, channels=3)
  // In real usage, this would be an actual road image
  const dummyImage = tf.randomNormal([1, 66, 200, 3]);
  console.log('\n5. Created dummy input image with shape:', dummyImage.shape);

  // Make a prediction
  console.log('\n6. Making prediction...');
  const prediction = pilotnet.predict(dummyImage);
  const steeringAngle = await prediction.data();

  console.log(`   Predicted steering angle: ${steeringAngle[0].toFixed(4)} radians`);
  console.log(`   Predicted steering angle: ${(steeringAngle[0] * 180 / Math.PI).toFixed(2)} degrees`);

  // Alternative: Use predictSteering for convenience
  const angle = await pilotnet.predictSteering(dummyImage);
  console.log(`   Using predictSteering(): ${angle.toFixed(4)} radians`);

  // Clean up
  prediction.dispose();
  dummyImage.dispose();
  pilotnet.dispose();

  console.log('\n7. Cleaned up tensors and model');
  console.log('\n=== Example Complete ===');
}

// Run the example
main().catch(console.error);
