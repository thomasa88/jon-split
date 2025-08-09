use opencv::{
    core::{Mat, Rect, Size},
    imgproc,
    prelude::*,
    videoio::{
        CAP_PROP_FPS, CAP_PROP_FRAME_COUNT, CAP_PROP_FRAME_HEIGHT, CAP_PROP_FRAME_WIDTH,
        VideoCapture, VideoWriter,
    },
};
use std::env;
use std::time::Instant;

#[derive(Debug, Clone, Copy, PartialEq)]
enum ContentType {
    Code,
    Other,
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = env::args().collect();

    if args.len() != 3 {
        println!("Usage: {} <input_video> <output_video>", args[0]);
        return Ok(());
    }

    let input_path = &args[1];
    let output_path = &args[2];

    process_video_side_by_side(input_path, output_path)?;

    Ok(())
}

fn process_video_side_by_side(
    input_path: &str,
    output_path: &str,
) -> Result<(), Box<dyn std::error::Error>> {
    let mut cap = VideoCapture::from_file(input_path, opencv::videoio::CAP_ANY)?;
    if !cap.is_opened()? {
        return Err("Could not open input video".into());
    }

    let fps = cap.get(CAP_PROP_FPS)?;
    let original_width = cap.get(CAP_PROP_FRAME_WIDTH)? as i32;
    let original_height = cap.get(CAP_PROP_FRAME_HEIGHT)? as i32;
    let total_frames = cap.get(CAP_PROP_FRAME_COUNT)? as i32;

    let output_width = original_width;
    let output_height = original_height;

    println!("Input video: {original_width}x{original_height}, {fps} FPS, {total_frames} frames");
    println!("Output video: {output_width}x{output_height} (side-by-side)");

    // Create output video writer
    let fourcc = VideoWriter::fourcc('H', '2', '6', '4')?;
    let mut writer = VideoWriter::new(
        output_path,
        fourcc,
        fps,
        Size::new(output_width, output_height),
        true,
    )?;

    if !writer.is_opened()? {
        return Err("Could not open output video writer".into());
    }

    let mut current_frame = Mat::default();
    let mut combined_frame =
        Mat::zeros(output_height, output_width, opencv::core::CV_8UC3)?.to_mat()?;

    let mut frame_count = 0;
    let mut last_type = ContentType::Other;

    println!("Processing frames...");

    let start = Instant::now();
    loop {
        let success = cap.read(&mut current_frame)?;

        if !success || current_frame.empty() {
            break;
        }

        frame_count += 1;

        create_side_by_side_frame(&current_frame, &mut combined_frame, &mut last_type)?;

        writer.write(&combined_frame)?;

        if frame_count % 100 == 0 {
            println!(
                "Processed {frame_count}/{total_frames} frames = {:.0} seconds ({:.2} %). {:.2} frames/sec.",
                frame_count as f64 / fps,
                frame_count as f64 / total_frames as f64,
                frame_count as f64 / (Instant::now() - start).as_secs_f64()
            );
        }
    }

    cap.release()?;
    writer.release()?;

    println!("Processing complete!");
    println!("Total frames processed: {frame_count}");
    println!("Output saved to: {output_path}");

    Ok(())
}

fn create_side_by_side_frame(
    current_frame: &Mat,
    output_frame: &mut Mat,
    last_type: &mut ContentType,
) -> Result<(), Box<dyn std::error::Error>> {
    let height = current_frame.rows();
    let width = current_frame.cols();

    if is_code(current_frame)? {
        if *last_type != ContentType::Code {
            // Squish "other" to the right half, so the content is still visible
            // (but smaller)
            println!("Squish doc right");
            let prev_doc_roi = Rect::new(width * 33 / 100, 0, width * 67 / 100, height);
            let prev_doc = Mat::roi(output_frame, prev_doc_roi)?;

            let mut squished_doc = Mat::default();
            imgproc::resize(
                &prev_doc,
                &mut squished_doc,
                Size::new(width / 2, height),
                0.0,
                0.0,
                imgproc::INTER_LINEAR,
            )?;

            let mut right_half =
                Mat::roi_mut(output_frame, Rect::new(width / 2, 0, width / 2, height))?;
            squished_doc.copy_to(&mut right_half)?;

            *last_type = ContentType::Code;
        }

        let source_roi = Rect::new(0, 0, (width * 67) / 100, height);
        let target_roi = Rect::new(0, 0, width / 2, height);
        let code_cropped = Mat::roi(current_frame, source_roi)?;

        let mut code_scaled = Mat::default();
        imgproc::resize(
            &code_cropped,
            &mut code_scaled,
            Size::new(width / 2, height),
            0.0,
            0.0,
            imgproc::INTER_LINEAR,
        )?;

        let mut target_region = Mat::roi_mut(output_frame, target_roi)?;
        code_scaled.copy_to(&mut target_region)?;
    } else {
        // The right-most part of "other" usually does not contain any information
        let source_roi = Rect::new(0, 0, width * 75 / 100, height);
        // Let the frame stretch in a bit onto the code, as the text otherwise gets
        // very small
        let target_roi = Rect::new(width * 33 / 100, 0, width * 67 / 100, height);
        let other_cropped = Mat::roi(current_frame, source_roi)?;

        let mut other_scaled = Mat::default();
        imgproc::resize(
            &other_cropped,
            &mut other_scaled,
            Size::new(width * 67 / 100, height),
            0.0,
            0.0,
            imgproc::INTER_LINEAR,
        )?;

        let mut target_region = Mat::roi_mut(output_frame, target_roi)?;
        other_scaled.copy_to(&mut target_region)?;

        *last_type = ContentType::Other;
    };
    // TODO: Store and squeeze doc side when code is shown

    // Grab Jon
    let jon_roi = Rect::new(width - 400, 0, 400, 200);
    let jon_in_region = Mat::roi(current_frame, jon_roi)?;
    let mut jon_out_region = Mat::roi_mut(output_frame, jon_roi)?;
    jon_in_region.copy_to(&mut jon_out_region)?;

    // Add text labels (optional)
    // let font = imgproc::FONT_HERSHEY_SIMPLEX;
    // let font_scale = 1.0;
    // let text_color = opencv::core::Scalar::new(255.0, 255.0, 255.0, 0.0); // White text
    // let thickness = 2;

    // Label for left side
    // imgproc::put_text(
    //     output_frame,
    //     "CODE",
    //     opencv::core::Point::new(10, 30),
    //     font,
    //     font_scale,
    //     text_color,
    //     thickness,
    //     imgproc::LINE_8,
    //     false,
    // )?;

    // Label for right side
    // imgproc::put_text(
    //     output_frame,
    //     "OTHER",
    //     opencv::core::Point::new(width + 10, 30),
    //     font,
    //     font_scale,
    //     text_color,
    //     thickness,
    //     imgproc::LINE_8,
    //     false,
    // )?;

    Ok(())
}

fn is_code(frame: &Mat) -> Result<bool, Box<dyn std::error::Error>> {
    let pixel = frame.at_2d::<opencv::core::Point3_<u8>>(5, 5)?;

    // OpenCV uses BGR format by default
    let b = pixel.x;
    let g = pixel.y;
    let r = pixel.z;

    // dbg!(b, g, r);
    // dåligt: 29, 31, 31, bra:52, 52, 52
    Ok(r.abs_diff(57) <= 3 && g.abs_diff(55) <= 3 && b.abs_diff(51) <= 3)
}
