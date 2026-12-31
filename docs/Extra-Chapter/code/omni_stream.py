"""Qwen2.5-Omni 单请求实验。Talker 还在生成时就把可播放的 PCM 交给调用者。"""

import hashlib
import time

RATE = 24000
SAMPLES_PER_CODE = 480  # 该快照每码 2 帧，每帧 240 个采样点
EOS = (8292, 8294)      # 与传给 Talker 的停止符保持一致


def pcm16(samples):
    import numpy as np

    values = np.asarray(samples, dtype=np.float32).reshape(-1)
    if not values.size or not np.isfinite(values).all():
        raise ValueError("波形为空或有非有限值")
    return np.rint(np.clip(values, -1, 1) * 32767).astype("<i2").tobytes()


def decode_prefix(model, speaker, device, wave_steps):
    """保持官方声码器参数。额外的前缀解码不能改变下一枚语音码的随机采样。"""
    import torch

    decoder = model.token2wav.float()
    params = model.speaker_map[speaker]
    cond = params["cond"].to(device).float()
    mel = params["ref_mel"].to(device).float()
    devices = [torch.cuda.current_device()] if device == "cuda" else []

    def decode(codes):
        with torch.random.fork_rng(devices=devices):
            audio = decoder(torch.tensor([codes], device=device),
                            conditioning=cond, reference_mel=mel, num_steps=wave_steps)
            return pcm16(audio.float().cpu().numpy())

    return decode


class Tokens:
    """适配 Transformers 4.57.6 generate 的单样本回调，跳过首次传入的提示。"""

    def __init__(self, start):
        self.start = start
        self.prompt_seen = False
        self.first_s = self.end_s = None

    def elapsed(self):
        return round(time.perf_counter() - self.start, 6)

    def put(self, value):
        if not self.prompt_seen:
            self.prompt_seen = True
            return
        if self.first_s is None:
            self.first_s = self.elapsed()
        self.on_token(int(value.item()))

    def on_token(self, token):
        pass

    def end(self):
        self.end_s = self.elapsed()


def playback_gaps(packets):
    """第一包到达即播放，零网络和设备开销。晚到的下一包会造成多长的停顿？"""
    if not packets:
        raise ValueError("需要至少一个音频包")
    ready = packets[0]["ready_s"]
    stall = 0.0
    played = 0
    for packet in packets:
        late = packet["ready_s"] - ready - played / RATE
        stall = max(stall, late)
        played += packet["samples"]
    return round(stall, 6)


class SpeechStream(Tokens):
    """每收齐一块就解码当前前缀，留出右侧上下文，只发送之前没发过的采样。"""

    def __init__(self, start, decode, sink, block=12, lookahead=12):
        super().__init__(start)
        if block < 1 or lookahead < 1:
            raise ValueError("分块与右侧上下文必须为正")
        self.block, self.lookahead = block, lookahead
        self.decode, self.sink = decode, sink
        self.codes, self.packets = [], []
        self.sent = bytearray()
        self.stopped = False

    def on_token(self, token):
        if self.stopped or self.end_s is not None:
            raise ValueError("Talker 结束后又收到语音码")
        if token in EOS:
            self.stopped = True
            return
        self.codes.append(token)
        n = len(self.codes) - self.lookahead
        if n > 0 and n % self.block == 0:
            prefix = self.decode(self.codes)
            if len(prefix) != len(self.codes) * SAMPLES_PER_CODE * 2:
                raise ValueError("前缀长度与语音码数不符")
            self.emit(prefix[len(self.sent):n * SAMPLES_PER_CODE * 2], final=False)

    def emit(self, data, final):
        if not data or len(data) % 2:
            raise ValueError("无效的 PCM 块")
        if self.sink.write(data) != len(data):
            raise OSError("PCM 块写入不完整")
        self.sink.flush()
        ready = self.elapsed()
        self.sent.extend(data)
        self.packets.append(dict(codes_seen=len(self.codes), samples=len(data) // 2,
                                 ready_s=ready, final=final, sha256=hashlib.sha256(data).hexdigest()))

    def finish(self, full):
        import numpy as np

        # 4.57.6 的外层 generate 会无条件去掉最后一个码。未遇到 EOS 时不可当作完整回答。
        if self.end_s is None or not self.stopped:
            raise ValueError("Talker 未正常结束，请丢弃已发送的前缀")
        if len(full) != len(self.codes) * SAMPLES_PER_CODE * 2 or len(full) <= len(self.sent):
            raise ValueError("完整解码长度与已发送区间不符")
        self.emit(full[len(self.sent):], final=True)
        pcm = bytes(self.sent)
        values = np.frombuffer(pcm, dtype="<i2").astype(np.float32)
        reference = np.frombuffer(full, dtype="<i2").astype(np.float32)
        # 记录达到 -40 dBFS 的首个 20 ms 窗口所属包。纯静音不能算出声。
        frames = values.reshape(-1, SAMPLES_PER_CODE) / 32768
        active = np.flatnonzero(np.mean(frames ** 2, axis=1) >= 1e-4)
        audible = None
        if active.size:
            offset = int(active[0]) * SAMPLES_PER_CODE
            for packet in self.packets:
                offset -= packet["samples"]
                if offset < 0:
                    audible = packet["ready_s"]
                    break
        return pcm, dict(first_code_s=self.first_s, talker_end_s=self.end_s,
                         first_pcm_s=self.packets[0]["ready_s"], first_active_packet_s=audible,
                         last_pcm_s=self.packets[-1]["ready_s"], packets=self.packets,
                         stall_s=playback_gaps(self.packets), full_pcm_sha256=hashlib.sha256(full).hexdigest(),
                         pcm_rmse=round(float(np.sqrt(np.mean((values - reference) ** 2)) / 32768), 8))
