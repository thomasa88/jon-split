OpenCV dependencies installation for Ubuntu:

    sudo apt install libopencv-dev clang libclang-dev
    
Grabbing 3 seconds from a video as test input:
    
    ffmpeg -ss 06:35 -i input.mkv -t 5 test_input_5s.mkv

Converting video:

    cargo run -- test_input_5s.mkv output.mkv

Add `--feature conv_debug` to `run` to overlay debug info on the outputted video.

Restoring audio:

    ffmpeg -i output.mkv -i test_input_5s.mkv -c:v copy -c:a copy -map 0:v -map 1:a combined.mkv
