"""Independent identity agreement, sharing the same 60 ms output timeline."""

import torch
from torch.nn import functional as F
from .voice_mask import VoiceMask
from .voice_solo import VoiceID


class VoiceMaskPlus(VoiceMask):
    def __init__(self, cfg):
        super().__init__(cfg)
        self.guard = VoiceID()

    def forward_full(self, x, emb):
        y, r, i, m, z = self.separate(x)
        g = (
            F.pad(self.detector.gain(z), (4, 0))
            .unfold(1, 5, 1)
            .mean(-1)
            .repeat_interleave(64, 1)
        )
        return y * torch.minimum(g, self.guard.envelope(x)), r, i, m, z

    def init_state_specs(self):
        return super().init_state_specs() + [
            ("guard_hist", (1, 448)),
            ("guard_h", (1, 2, 128)),
            ("guard_c", (1, 2, 128)),
            ("guard_gain", (1, 4)),
        ]

    def step(self, x, emb, states):
        y, st = super().step(x, emb, states)
        frame = torch.cat((states["guard_hist"], x), 1)
        z, (h, c) = self.guard.classify(
            frame[:, None],
            tuple(
                states[k].transpose(0, 1).contiguous() for k in ("guard_h", "guard_c")
            ),
        )
        g = torch.cat((states["guard_gain"], self.guard.gain(z)), 1)
        own = (states["smooth"].sum(1, keepdim=True) + st["smooth"][:, -1:]) / 5
        gain = torch.minimum(own, g.mean(1, keepdim=True)) / own.clamp_min(0.0001)
        st.update(
            guard_hist=frame[:, 64:],
            guard_h=h.transpose(0, 1),
            guard_c=c.transpose(0, 1),
            guard_gain=g[:, 1:],
        )
        return y * gain, st


class VoiceMaskLong(VoiceMaskPlus):
    """100 ms mask context + 28 ms OLA. Both classifiers predict 120 ms back."""

    look = 25
    output_delay = 32 * 64

    def __init__(self, cfg):
        super().__init__(cfg)
        self.detector.offset = self.guard.offset = self.output_delay // 64 - 2
        self.detector.delay = self.guard.delay = self.output_delay
        # Fuse the old and extended lookahead instead of discarding the local cue.
        self.future = torch.nn.Sequential(
            torch.nn.Linear(768, 384), torch.nn.SiLU(), torch.nn.Linear(384, 384)
        )
        torch.nn.init.zeros_(self.future[-1].weight)
        torch.nn.init.zeros_(self.future[-1].bias)

    def fuse(self, short, long):
        return short + self.future(torch.cat((short, long), -1))

    def masks(self, x):
        re, im = self.basis.analysis_frames(x)
        past, now, z, *_ = self.features(re, im)
        k = self.look
        c = self.fuse(now[:, 8 : 8 - k], now[:, k:])
        m = self.decode(torch.cat((past[:, :-k], c), -1)).sigmoid()
        return re[:, :-k], im[:, :-k], m, z

    def init_state_specs(self):
        return super().init_state_specs() + [("near", (1, self.look - 8, 384))]

    def step(self, x, emb, states):
        def recurrent(prefix):
            return tuple(
                states[prefix + k].transpose(0, 1).contiguous() for k in ("_h", "_c")
            )

        r, i, hist = self.basis.step_analysis(x + emb[:, :1] * 0, states["hist"])
        p, c, z, (h, s), (dh, ds) = self.features(
            r[:, None], i[:, None], recurrent("sep"), recurrent("id")
        )
        fifo = torch.cat(
            (states["past"], torch.cat((p, r[:, None], i[:, None]), -1)), 1
        )
        skip, re, im = fifo[:, 0].split((512, 257, 257), -1)
        near = torch.cat((states["near"], c), 1)
        ctx = self.fuse(near[:, 0], c[:, 0])
        mask = self.decode(torch.cat((skip, ctx), -1)).sigmoid().pow(self.mask_power)
        y, carry = self.basis.step_synthesis(re * mask, im * mask, states["carry"])
        g = torch.cat((states["smooth"], self.detector.gain(z)), 1)
        frame = torch.cat((states["guard_hist"], x), 1)
        gz, (gh, gc) = self.guard.classify(frame[:, None], recurrent("guard"))
        gg = torch.cat((states["guard_gain"], self.guard.gain(gz)), 1)
        gain = torch.minimum(g.mean(-1, keepdim=True), gg.mean(-1, keepdim=True))
        return y * gain, dict(
            hist=hist,
            carry=carry,
            past=fifo[:, 1:],
            near=near[:, 1:],
            sep_h=h.transpose(0, 1),
            sep_c=s.transpose(0, 1),
            id_h=dh.transpose(0, 1),
            id_c=ds.transpose(0, 1),
            smooth=g[:, 1:],
            guard_hist=frame[:, 64:],
            guard_h=gh.transpose(0, 1),
            guard_c=gc.transpose(0, 1),
            guard_gain=gg[:, 1:],
        )
