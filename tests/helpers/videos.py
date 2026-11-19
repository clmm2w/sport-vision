import hashlib
import av
import numpy as np


def make_video(path):
    with av.open(str(path), "w") as output:
        stream = output.add_stream("libx264", rate=50)
        stream.width, stream.height, stream.pix_fmt = 160, 96, "yuv420p"
        stream.options = {"crf": "20", "preset": "fast"}
        stream.codec_context.max_b_frames = 2
        stream.codec_context.gop_size = 10
        for index in range(32):
            image = np.full((96, 160, 3), index * 7, np.uint8)
            image[:, index : index + 20] = 255
            frame = av.VideoFrame.from_ndarray(image, format="bgr24")
            for packet in stream.encode(frame):
                output.mux(packet)
        for packet in stream.encode():
            output.mux(packet)


def decoded(path):
    with av.open(str(path)) as video:
        return [
            hashlib.sha256(frame.to_ndarray(format="bgr24").tobytes()).hexdigest()
            for frame in video.decode(video=0)
        ]
