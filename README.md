This is a simple program that compensates for window switching in Jon Gjengset videos by splitting the screen into a code and an "other" view.

# Features

Splits the video into a left and right view. The left view always contains code/VIM. The right view contains everything else.

When code is shown:

```
+---------------------------------+
|                |                |
| CODE           | OTHER (frozen) |
|                |                |
+---------------------------------+

```

When anything else is shown:

```
+---------------------------------+
|            |                    |
| CODE (froz)|     OTHER          |
|            |                    |
+---------------------------------+

```


# Commands

OpenCV dependencies installation for Ubuntu:

    sudo apt install libopencv-dev clang libclang-dev
    
Grabbing 3 seconds from a video as test input:
    
    ffmpeg -ss 06:35 -i input.mkv -t 5 test_input_5s.mkv

Converting video:

    cargo run -- test_input_5s.mkv output.mkv

Add `--debug` to `run` to render a video with debug info.

Restoring audio:

    ffmpeg -i output.mkv -i test_input_5s.mkv -c:v copy -c:a copy -map 0:v -map 1:a combined.mkv
