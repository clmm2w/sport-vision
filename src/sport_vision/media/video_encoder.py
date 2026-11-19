"""H.264 recording with hardware acceleration and a software fallback."""

from fractions import Fraction

import av


class VideoEncoder:
    def __init__(self, path, fps, size):
        self.container = None
        self.stream = None
        self.index = 0
        self.backend = ""
        self._last_image = None
        self._last_frame = None
        failures = []
        for codec, options in (
            ("h264_nvenc", {"preset": "p2", "tune": "ull", "rc": "vbr", "cq": "20"}),
            ("h264_qsv", {"preset": "veryfast", "look_ahead": "0"}),
            ("libx264", {"preset": "ultrafast", "tune": "zerolatency", "crf": "18"}),
        ):
            container = None
            try:
                container = av.open(str(path), mode="w", format="mp4")
                stream = container.add_stream(
                    codec, rate=Fraction(str(fps)).limit_denominator(10000)
                )
                stream.width, stream.height = size
                stream.pix_fmt = "yuv420p" if codec == "libx264" else "nv12"
                stream.options = options
                stream.codec_context.thread_count = 2
                stream.codec_context.max_b_frames = 0
                stream.codec_context.gop_size = max(1, round(fps))
                if codec != "libx264":
                    stream.bit_rate = max(4_000_000, round(size[0] * size[1] * fps * 0.08))
                container.start_encoding()
                self.container, self.stream, self.backend = container, stream, codec
                return
            except Exception as error:
                failures.append(str(error))
                if container is not None:
                    try:
                        container.close()
                    except Exception:
                        pass
        raise OSError("无法启动 H.264 录像编码器：" + "; ".join(failures))

    def isOpened(self):
        return self.container is not None

    def write(self, image):
        try:
            if image is not self._last_image:
                self._last_frame = av.VideoFrame.from_ndarray(image, format="bgr24").reformat(
                    format=self.stream.pix_fmt
                )
                self._last_image = image
            frame = self._last_frame
            frame.pts = self.index
            frame.time_base = 1 / self.stream.average_rate
            self.index += 1
            for packet in self.stream.encode(frame):
                self.container.mux(packet)
        except Exception as error:
            raise OSError(f"H.264 录像编码失败：{error}") from error

    def release(self):
        container, self.container = self.container, None
        if container is None:
            return
        try:
            try:
                for packet in self.stream.encode():
                    container.mux(packet)
            finally:
                container.close()
        except Exception as error:
            raise OSError(f"H.264 录像收尾失败：{error}") from error
