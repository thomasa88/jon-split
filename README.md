OpenCV dependencies installation for Ubuntu:

    sudo apt install libopencv-dev clang libclang-dev
    
Grabbing 3 seconds from a video as test input:
    
    ffmpeg -ss 06:35 -i input.mkv -t 3 test_input_3s.mkv
