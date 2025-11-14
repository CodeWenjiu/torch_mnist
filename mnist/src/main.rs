use std::fs::File;
use std::io::{Read, Result};

// Fixed-point arithmetic (Q16 format)
const Q16_SHIFT: u32 = 16;

/// Read binary weight file with shape and scale information
///
/// File format:
/// - 4 bytes: rows (i32)
/// - 4 bytes: cols (i32)
/// - 4 bytes: scale (f32)
/// - rows * cols bytes: i8 weights
fn read_weight_binary(filename: &str) -> Result<(Vec<Vec<i8>>, f32)> {
    let mut file = File::open(filename)?;
    let mut buffer = Vec::new();
    file.read_to_end(&mut buffer)?;

    if buffer.len() < 12 {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "File too small",
        ));
    }

    // Read shape (rows, cols)
    let rows = i32::from_le_bytes(buffer[0..4].try_into().unwrap()) as usize;
    let cols = i32::from_le_bytes(buffer[4..8].try_into().unwrap()) as usize;

    // Read scale
    let scale = f32::from_le_bytes(buffer[8..12].try_into().unwrap());

    // Read weights
    let expected_size = 12 + rows * cols;
    if buffer.len() != expected_size {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!("Expected {} bytes, got {}", expected_size, buffer.len()),
        ));
    }

    let mut weights = Vec::with_capacity(rows);
    for i in 0..rows {
        let start = 12 + i * cols;
        let end = start + cols;
        let row_weights: Vec<i8> = buffer[start..end].iter().map(|&b| b as i8).collect();
        weights.push(row_weights);
    }

    Ok((weights, scale))
}

/// Read binary image file with label
///
/// File format:
/// - 4 bytes: width (u32)
/// - 4 bytes: height (u32)
/// - 1 byte: true label (u8)
/// - 28x28 bytes: image data (row-major order)
fn read_image_binary(filename: &str) -> Result<(Vec<u8>, u8)> {
    let mut file = File::open(filename)?;
    let mut buffer = Vec::new();
    file.read_to_end(&mut buffer)?;

    if buffer.len() != 8 + 1 + 784 {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!("Expected 793 bytes, got {}", buffer.len()),
        ));
    }

    // Read dimensions (width, height)
    let _width = u32::from_le_bytes(buffer[0..4].try_into().unwrap());
    let _height = u32::from_le_bytes(buffer[4..8].try_into().unwrap());

    // Read true label
    let true_label = buffer[8];

    // Read image data
    let image_data: Vec<u8> = buffer[9..].to_vec();

    Ok((image_data, true_label))
}

/// Normalize input from UINT8 [0,255] to INT8 [-128,127] range
///
/// Normalization formula: normalized = (pixel/255 * 2) - 1
/// Fixed-point implementation: output = (input * 257 - 32768) >> 8
fn normalize_input_pure_int8(input: &[u8]) -> Vec<i8> {
    const SCALE_Q16: i32 = 257; // 2/255 * 32768 ≈ 257
    const OFFSET_Q16: i32 = 32768; // 1 * 32768

    input
        .iter()
        .map(|&pixel| {
            let temp = ((pixel as i32 * SCALE_Q16 - OFFSET_Q16) >> 8) as i32;

            // Clamp to INT8 range
            if temp < -128 {
                -128
            } else if temp > 127 {
                127
            } else {
                temp as i8
            }
        })
        .collect()
}

/// Pure INT8 matrix multiplication with symmetric scaling
///
/// Operation: output = (weights * input) * scale
/// All operations in integer arithmetic
fn int8_matmul_symmetric(weights: &[Vec<i8>], input: &[i8], scale_q16: i32) -> Vec<i32> {
    let rows = weights.len();
    let cols = weights[0].len();

    let mut output = Vec::with_capacity(rows);

    for i in 0..rows {
        // Matrix multiplication in i32
        let mut sum: i32 = 0;
        for j in 0..cols {
            sum += weights[i][j] as i32 * input[j] as i32;
        }

        // Apply scaling: sum * scale (in Q16 format)
        let scaled = (sum as i64 * scale_q16 as i64) >> Q16_SHIFT;

        output.push(scaled as i32);
    }

    output
}

/// ReLU6 activation for INT8 (clamp to [0,6] range)
///
/// ReLU6 provides better quantization behavior than standard ReLU
/// by limiting the activation range
fn relu6_int8(data: &mut [i8]) {
    for val in data.iter_mut() {
        if *val < 0 {
            *val = 0;
        }
        if *val > 6 {
            *val = 6;
        }
    }
}

/// Convert INT32 to INT8 with dynamic scaling
///
/// Automatically determines the optimal shift to preserve
/// as much precision as possible while fitting into INT8 range
fn int32_to_int8_with_scaling(input: &[i32]) -> Vec<i8> {
    // Find the maximum absolute value to determine scaling
    let max_abs = input.iter().map(|&x| x.abs()).max().unwrap_or(0);

    // If all values are zero, return zeros
    if max_abs == 0 {
        return vec![0; input.len()];
    }

    // Calculate shift needed to fit into INT8 range [-127, 127]
    let mut shift = 0;
    let mut max_val = max_abs;
    while max_val > 127 && shift < 31 {
        max_val >>= 1;
        shift += 1;
    }

    // Apply scaling and clamp
    input
        .iter()
        .map(|&x| {
            let scaled = x >> shift;
            if scaled < -127 {
                -127
            } else if scaled > 127 {
                127
            } else {
                scaled as i8
            }
        })
        .collect()
}

/// Simple argmax for classification
fn argmax_int32(data: &[i32]) -> usize {
    data.iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.cmp(b))
        .map(|(idx, _)| idx)
        .unwrap_or(0)
}

/// True pure INT8 MNIST inference (no floating point operations)
///
/// Complete inference pipeline using only integer arithmetic:
/// 1. Input normalization (UINT8 → INT8)
/// 2. FC1 layer with ReLU6 activation
/// 3. FC2 layer with ReLU6 activation
/// 4. FC3 layer (output)
/// 5. Classification (argmax)
fn mnist_inference_pure_int8(
    fc1_weights: &[Vec<i8>],
    fc2_weights: &[Vec<i8>],
    fc3_weights: &[Vec<i8>],
    input_image: &[u8],
    fc1_scale_q16: i32,
    fc2_scale_q16: i32,
    fc3_scale_q16: i32,
) -> usize {
    // Step 1: Normalize input from UINT8 to INT8 [-128, 127] range
    let normalized_input = normalize_input_pure_int8(input_image);

    // Step 2: Layer 1 - fc1
    let fc1_output = int8_matmul_symmetric(fc1_weights, &normalized_input, fc1_scale_q16);

    // Convert to INT8 for activation
    let mut fc1_activations = int32_to_int8_with_scaling(&fc1_output);

    // Apply ReLU6
    relu6_int8(&mut fc1_activations);

    // Step 3: Layer 2 - fc2
    let fc2_output = int8_matmul_symmetric(fc2_weights, &fc1_activations, fc2_scale_q16);

    // Convert to INT8 for activation
    let mut fc2_activations = int32_to_int8_with_scaling(&fc2_output);

    // Apply ReLU6
    relu6_int8(&mut fc2_activations);

    // Step 4: Layer 3 - fc3 (output layer)
    let final_output = int8_matmul_symmetric(fc3_weights, &fc2_activations, fc3_scale_q16);

    // Find predicted digit (argmax)
    argmax_int32(&final_output)
}

/// Macro to convert float scale to Q16 fixed-point
macro_rules! scale_to_q16 {
    ($scale:expr) => {
        (($scale * (1 << Q16_SHIFT) as f32) as i32)
    };
}

fn main() -> Result<()> {
    println!("MNIST Pure INT8 Implementation - Rust Version");
    println!("=============================================\n");

    // Print quantization information
    println!("Quantization Configuration:");
    println!("  Fixed-point format: Q{}\n", Q16_SHIFT);

    // Load weights
    println!("Loading model weights...");

    let (fc1_weights, fc1_scale) = read_weight_binary("../result/model/fc1_weight.bin")?;
    let (fc2_weights, fc2_scale) = read_weight_binary("../result/model/fc2_weight.bin")?;
    let (fc3_weights, fc3_scale) = read_weight_binary("../result/model/fc3_weight.bin")?;

    println!("Model weights loaded successfully!");
    println!(
        "FC1: {}x{}, scale: {:.6}",
        fc1_weights.len(),
        fc1_weights[0].len(),
        fc1_scale
    );
    println!(
        "FC2: {}x{}, scale: {:.6}",
        fc2_weights.len(),
        fc2_weights[0].len(),
        fc2_scale
    );
    println!(
        "FC3: {}x{}, scale: {:.6}\n",
        fc3_weights.len(),
        fc3_weights[0].len(),
        fc3_scale
    );

    // Convert scales to Q16 fixed-point format
    let fc1_scale_q16 = scale_to_q16!(fc1_scale);
    let fc2_scale_q16 = scale_to_q16!(fc2_scale);
    let fc3_scale_q16 = scale_to_q16!(fc3_scale);

    // Print quantization information
    println!("Quantization Scales (Fixed Point):");
    println!("  FC1_SCALE: {:.6} -> Q16: {}", fc1_scale, fc1_scale_q16);
    println!("  FC2_SCALE: {:.6} -> Q16: {}", fc2_scale, fc2_scale_q16);
    println!("  FC3_SCALE: {:.6} -> Q16: {}", fc3_scale, fc3_scale_q16);
    println!();

    // Test images
    let test_images = [
        "../result/comprehensive_test_images/test_image_00001.bin",
        "../result/comprehensive_test_images/test_image_00002.bin",
        "../result/comprehensive_test_images/test_image_00003.bin",
        "../result/comprehensive_test_images/test_image_00004.bin",
        "../result/comprehensive_test_images/test_image_00005.bin",
        "../result/comprehensive_test_images/test_image_00006.bin",
        "../result/comprehensive_test_images/test_image_00007.bin",
        "../result/comprehensive_test_images/test_image_00008.bin",
        "../result/comprehensive_test_images/test_image_00009.bin",
    ];

    let total_images = test_images.len();
    let mut correct_predictions = 0;

    println!("Testing with {} images...\n", total_images);

    for (img_idx, image_path) in test_images.iter().enumerate() {
        println!("=== Test Image {} ===", img_idx + 1);
        println!("Image: {}", image_path);

        let (image_data, true_label) = read_image_binary(image_path)?;
        println!("True label: {}", true_label);

        // Run pure INT8 inference
        let predicted_digit = mnist_inference_pure_int8(
            &fc1_weights,
            &fc2_weights,
            &fc3_weights,
            &image_data,
            fc1_scale_q16,
            fc2_scale_q16,
            fc3_scale_q16,
        );

        println!("Predicted:  {}", predicted_digit);

        if predicted_digit == true_label as usize {
            println!("✅ CORRECT PREDICTION!");
            correct_predictions += 1;
        } else {
            println!("❌ WRONG PREDICTION!");
        }

        println!();
    }

    // Summary
    println!("=== FINAL RESULTS ===");
    println!("Total images: {}", total_images);
    println!("Correct predictions: {}", correct_predictions);
    println!(
        "Accuracy: {:.2}%",
        (correct_predictions as f32 / total_images as f32) * 100.0
    );

    Ok(())
}
