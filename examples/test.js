const tf = require('@tensorflow/tfjs-node');
const PilotNet = require('../src/pilotnet');

/**
 * Simple test to verify PilotNet implementation
 */

async function test() {
  console.log('Running PilotNet tests...\n');

  let passed = 0;
  let failed = 0;

  // Test 1: Model creation
  try {
    const pilotnet = new PilotNet();
    console.log('✓ Test 1: Model instance created');
    passed++;
    pilotnet.dispose();
  } catch (error) {
    console.error('✗ Test 1 Failed:', error.message);
    failed++;
  }

  // Test 2: Model building
  try {
    const pilotnet = new PilotNet();
    const model = pilotnet.buildModel([66, 200, 3]);
    if (model && model.inputs.length > 0) {
      console.log('✓ Test 2: Model built successfully');
      passed++;
    } else {
      throw new Error('Model not built properly');
    }
    pilotnet.dispose();
  } catch (error) {
    console.error('✗ Test 2 Failed:', error.message);
    failed++;
  }

  // Test 3: Model compilation
  try {
    const pilotnet = new PilotNet();
    pilotnet.buildModel([66, 200, 3]);
    pilotnet.compile();
    console.log('✓ Test 3: Model compiled successfully');
    passed++;
    pilotnet.dispose();
  } catch (error) {
    console.error('✗ Test 3 Failed:', error.message);
    failed++;
  }

  // Test 4: Prediction
  try {
    const pilotnet = new PilotNet();
    pilotnet.buildModel([66, 200, 3]);
    const testImage = tf.randomNormal([1, 66, 200, 3]);
    const prediction = pilotnet.predict(testImage);
    const shape = prediction.shape;

    if (shape[0] === 1 && shape[1] === 1) {
      console.log('✓ Test 4: Prediction works correctly');
      passed++;
    } else {
      throw new Error(`Unexpected prediction shape: ${shape}`);
    }

    testImage.dispose();
    prediction.dispose();
    pilotnet.dispose();
  } catch (error) {
    console.error('✗ Test 4 Failed:', error.message);
    failed++;
  }

  // Test 5: Batch prediction
  try {
    const pilotnet = new PilotNet();
    pilotnet.buildModel([66, 200, 3]);
    const batchSize = 5;
    const testBatch = tf.randomNormal([batchSize, 66, 200, 3]);
    const predictions = pilotnet.predict(testBatch);
    const shape = predictions.shape;

    if (shape[0] === batchSize && shape[1] === 1) {
      console.log('✓ Test 5: Batch prediction works correctly');
      passed++;
    } else {
      throw new Error(`Unexpected batch prediction shape: ${shape}`);
    }

    testBatch.dispose();
    predictions.dispose();
    pilotnet.dispose();
  } catch (error) {
    console.error('✗ Test 5 Failed:', error.message);
    failed++;
  }

  // Test 6: Output range (atan * 2 should be in range [-π, π])
  try {
    const pilotnet = new PilotNet();
    pilotnet.buildModel([66, 200, 3]);
    const testImage = tf.randomNormal([1, 66, 200, 3]);
    const angle = await pilotnet.predictSteering(testImage);

    // atan output is in range [-π/2, π/2], multiplied by 2 gives [-π, π]
    if (angle >= -Math.PI && angle <= Math.PI) {
      console.log('✓ Test 6: Output range is correct (within [-π, π])');
      passed++;
    } else {
      throw new Error(`Output ${angle} is outside expected range [-π, π]`);
    }

    testImage.dispose();
    pilotnet.dispose();
  } catch (error) {
    console.error('✗ Test 6 Failed:', error.message);
    failed++;
  }

  // Summary
  console.log(`\n${'='.repeat(50)}`);
  console.log(`Tests passed: ${passed}`);
  console.log(`Tests failed: ${failed}`);
  console.log(`Total: ${passed + failed}`);
  console.log('='.repeat(50));

  if (failed === 0) {
    console.log('\nAll tests passed!');
    process.exit(0);
  } else {
    console.log('\nSome tests failed!');
    process.exit(1);
  }
}

test().catch(error => {
  console.error('Test suite error:', error);
  process.exit(1);
});
