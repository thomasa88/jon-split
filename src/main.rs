use clap::Parser;
use opencv::{
    core::{Mat, Point3_, Rect, Scalar, Size},
    imgproc,
    prelude::*,
    videoio::{
        CAP_PROP_FPS, CAP_PROP_FRAME_COUNT, CAP_PROP_FRAME_HEIGHT, CAP_PROP_FRAME_WIDTH,
        VideoCapture, VideoWriter,
    },
};
use std::{cmp::max, time::Instant};

// Given as part of screen size
const DETECT_PIXEL_X: f64 = 40.0 / 1920.;
const DETECT_PIXEL_Y: f64 = 5. / 1080.;
const JON_W: f64 = 350. / 1920.;
const JON_H: f64 = 200. / 1080.;

/// Divide the number of frames by the given value in debug mode, to speed up
/// conversion
const DEBUG_FRAME_DIV: u32 = 10;

/// Holds a BGR pixel
struct Pixel(Point3_<u8>);

impl Pixel {
    fn r(&self) -> u8 {
        self.0.z
    }

    fn g(&self) -> u8 {
        self.0.y
    }

    fn b(&self) -> u8 {
        self.0.x
    }
}

impl From<Point3_<u8>> for Pixel {
    fn from(value: Point3_<u8>) -> Self {
        Self(value)
    }
}

#[derive(Debug, Parser)]
struct Args {
    input: String,
    output: String,
    #[clap(long)]
    debug: bool,
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum ContentType {
    Code,
    Other,
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args = Args::parse();
    process_video_side_by_side(&args.input, &args.output, args.debug)?;

    Ok(())
}

fn process_video_side_by_side(
    input_path: &str,
    output_path: &str,
    debug: bool,
) -> Result<(), Box<dyn std::error::Error>> {
    let mut cap = VideoCapture::from_file(input_path, opencv::videoio::CAP_ANY)?;
    if !cap.is_opened()? {
        return Err("Could not open input video".into());
    }

    let input_fps = cap.get(CAP_PROP_FPS)?;
    let width = cap.get(CAP_PROP_FRAME_WIDTH)? as i32;
    let height = cap.get(CAP_PROP_FRAME_HEIGHT)? as i32;
    let total_frames = cap.get(CAP_PROP_FRAME_COUNT)? as i32;

    println!("Input video: {width}x{height}, {input_fps} FPS, {total_frames} frames");
    println!("Output video: {width}x{height} (side-by-side)");

    let output_fps = if !debug {
        input_fps
    } else {
        input_fps / DEBUG_FRAME_DIV as f64
    };

    let fourcc = VideoWriter::fourcc('H', '2', '6', '4')?;
    let mut writer = VideoWriter::new(
        output_path,
        fourcc,
        output_fps,
        Size::new(width, height),
        true,
    )?;

    if !writer.is_opened()? {
        return Err("Could not open output video writer".into());
    }

    let mut current_frame = Mat::default();
    let mut combined_frame = Mat::zeros(height, width, opencv::core::CV_8UC3)?.to_mat()?;

    let mut frame_count = 0;
    let mut last_type = ContentType::Other;

    println!("Processing frames...");

    let mut last_time = Instant::now();
    let frames_per_print = 100;
    loop {
        frame_count += 1;

        if debug && frame_count % DEBUG_FRAME_DIV != 0 {
            cap.grab()?;
            continue;
        }
        let success = cap.read(&mut current_frame)?;

        if !success || current_frame.empty() {
            break;
        }

        create_side_by_side_frame(
            &mut current_frame,
            &mut combined_frame,
            &mut last_type,
            debug,
        )?;

        writer.write(&combined_frame)?;

        if frame_count % frames_per_print == 0 {
            println!(
                "Processed {frame_count}/{total_frames} frames = {:.0} seconds ({:.1} %). {:.2} frames/sec.",
                frame_count as f64 / input_fps,
                (frame_count as f64 / total_frames as f64) * 100.,
                frames_per_print as f64 / (Instant::now() - last_time).as_secs_f64()
            );
            last_time = Instant::now();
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
    current_frame: &mut Mat,
    output_frame: &mut Mat,
    last_type: &mut ContentType,
    debug: bool,
) -> Result<(), Box<dyn std::error::Error>> {
    let height = current_frame.rows();
    let width = current_frame.cols();

    let pixel = get_detect_pixel(current_frame)?;
    let jon_w = (JON_W * width as f64) as i32;
    let jon_h = (JON_H * height as f64) as i32;
    if !debug {
        if is_code(&pixel)? {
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

        // Grab Jon
        let jon_roi = Rect::new(width - jon_w, 0, jon_w, jon_h);
        let jon_in_region = Mat::roi(current_frame, jon_roi)?;
        let mut jon_out_region = Mat::roi_mut(output_frame, jon_roi)?;
        jon_in_region.copy_to(&mut jon_out_region)?;
    } else {
        // Changing from copy_to() to swap() made frame rate go from 97/sec to 103/sec.
        std::mem::swap(current_frame, output_frame);

        let pixel_x = (DETECT_PIXEL_X * width as f64) as i32;
        let pixel_y = (DETECT_PIXEL_Y * height as f64) as i32;
        // Highlight sampled pixel
        imgproc::rectangle(
            output_frame,
            Rect::new(pixel_x - 2, pixel_y - 2, 5, 5),
            Scalar::new(0., 255., 0., 0.),
            1,
            imgproc::LINE_4,
            0,
        )?;

        let pixel_area = Rect::new(
            max(0, pixel_x - 5),
            max(0, pixel_y - 5),
            10,
            10,
        );
        let pixel_region = Mat::roi(output_frame, pixel_area)?;
        let mut zoom_pixel = Mat::default();
        imgproc::resize(
            &pixel_region,
            &mut zoom_pixel,
            Size::new(100, 100),
            0.,
            0.,
            imgproc::INTER_LINEAR,
        )?;

        let mut zoom_pixel_dest = Mat::roi_mut(output_frame, Rect::new(100, 0, 100, 100))?;
        zoom_pixel.copy_to(&mut zoom_pixel_dest)?;

        // Information box
        let info_box_area = Rect::new(200, 0, 500, 100);

        // Background
        imgproc::rectangle(
            output_frame,
            info_box_area,
            if is_code(&pixel)? {
                Scalar::new(200., 0., 0., 0.)
            } else {
                Scalar::new(0., 0., 200., 0.)
            },
            imgproc::FILLED,
            imgproc::LINE_4,
            0,
        )?;

        // Color of sampled pixel
        imgproc::rectangle(
            output_frame,
            Rect::new(
                info_box_area.x + 10,
                info_box_area.y + (info_box_area.height - 10) / 2,
                10,
                10,
            ),
            Scalar::new(pixel.b() as f64, pixel.g() as f64, pixel.r() as f64, 0.),
            imgproc::FILLED,
            imgproc::LINE_4,
            0,
        )?;

        // Value of sampled pixel
        let font = imgproc::FONT_HERSHEY_SIMPLEX;
        let font_scale = 1.0;
        let text_color = Scalar::new(255.0, 255.0, 255.0, 0.0);
        let thickness = 2;

        imgproc::put_text(
            output_frame,
            &format!("Pixel: bgr=({}, {}, {})", pixel.b(), pixel.g(), pixel.r()),
            opencv::core::Point::new(
                info_box_area.x + 30,
                info_box_area.y + info_box_area.height / 2,
            ),
            font,
            font_scale,
            text_color,
            thickness,
            imgproc::LINE_8,
            false,
        )?;

        // Mark Jon picture
        imgproc::rectangle(
            output_frame,
            Rect::new(width - jon_w, 0, jon_w, jon_h),
            Scalar::new(0., 0., 255.0, 0.),
            1,
            imgproc::LINE_4,
            0,
        )?;
    }

    Ok(())
}

fn get_detect_pixel(frame: &Mat) -> Result<Pixel, Box<dyn std::error::Error>> {
    Ok(Pixel(*frame.at_2d::<Point3_<u8>>(
        (DETECT_PIXEL_Y * frame.rows() as f64) as i32,
        (DETECT_PIXEL_X * frame.cols() as f64) as i32,
    )?))
}

fn is_code(pixel: &Pixel) -> Result<bool, Box<dyn std::error::Error>> {
    // Some sampled BGR values:
    // 55, 54, 56
    // 54, 53, 55
    // 54, 57, 57
    // 52, 55, 53
    // 57, 55, 60
    // 50, 53, 58
    // 54, 54, 61
    Ok(pixel.b().abs_diff(54) <= 5 && pixel.g().abs_diff(55) <= 5 && pixel.r().abs_diff(55) <= 6)
}
