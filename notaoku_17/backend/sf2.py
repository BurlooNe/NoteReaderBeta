"""Küçük, bağımlılıksız bir SoundFont 2 (SF2) okuyucusu ve çevrimdışı (offline) çalıcı. Yalnız numpy kullanır.

Neden var: tercih edilen motor `tinysoundfont`tur (MIT; tam SF2 sentezi). Ancak onun hazır paketi yalnız Python 3.7–3.12
için yayımlanmış; daha yeni Python'da veya derleyici olmayan makinede kurulamayabiliyor. O durumda bu modül aynı SoundFont'u
kullanarak gerçek örneklenmiş sesleri çalar.

Desteklenen SF2 özellikleri (alt küme):
  preset/instrument bölgeleri (keyRange, velRange), örnek seçimi, kök nota, ince/kaba ayar, scaleTuning,
  döngü (sampleModes 1/3), başlangıç/bitiş/döngü adres ofsetleri, ses zarfı (delay/attack/hold/decay/sustain/release,
  keynumToVolEnvHold/Decay), initialAttenuation, pan, initialFilterFc/Q (2. dereceden alçak geçiren, frekans uzayında),
  varsayılan hız (velocity) modülatörleri (ses düzeyi ve süzgeç).
Desteklenmeyenler: modülasyon zarfı, LFO'lar (vibrato/tremolo), koro/yankı gönderimi, özel modülatörler.
Bu yüzden ses tinysoundfont/FluidSynth kadar ayrıntılı değildir; ama sentetik sinüs sesinden farklı olarak gerçek kayıtlardır."""
import struct
import numpy as np

GEN = dict(startAddrsOffset=0, endAddrsOffset=1, startloopAddrsOffset=2, endloopAddrsOffset=3, startAddrsCoarseOffset=4,
           initialFilterFc=8, initialFilterQ=9, endAddrsCoarseOffset=12, pan=17, delayVolEnv=33, attackVolEnv=34, holdVolEnv=35,
           decayVolEnv=36, sustainVolEnv=37, releaseVolEnv=38, keynumToVolEnvHold=39, keynumToVolEnvDecay=40, instrument=41,
           keyRange=43, velRange=44, startloopAddrsCoarseOffset=45, initialAttenuation=48, endloopAddrsCoarseOffset=50,
           coarseTune=51, fineTune=52, sampleID=53, sampleModes=54, scaleTuning=56, overridingRootKey=58)
DEFAULTS = {8: 13500, 9: 0, 17: 0, 33: -12000, 34: -12000, 35: -12000, 36: -12000, 37: 0, 38: -12000, 39: 0, 40: 0,
            48: 0, 51: 0, 52: 0, 54: 0, 56: 100, 58: -1}
RANGES = (43, 44)


def _chunks(buf, off, end):
    while off + 8 <= end:
        cid, size = buf[off:off + 4], struct.unpack_from("<I", buf, off + 4)[0]
        yield cid, off + 8, size
        off += 8 + size + (size & 1)


class SoundFont:
    def __init__(self, path):
        buf = open(path, "rb").read()
        if buf[:4] != b"RIFF" or buf[8:12] != b"sfbk": raise ValueError("SF2 dosyası değil")
        pd = {}
        for cid, off, size in _chunks(buf, 12, len(buf)):
            if cid != b"LIST": continue
            kind = buf[off:off + 4]
            for c2, o2, s2 in _chunks(buf, off + 4, off + size):
                if kind == b"sdta" and c2 == b"smpl": self.smpl = np.frombuffer(buf, "<i2", s2 // 2, o2)
                elif kind == b"pdta": pd[c2.decode()] = (o2, s2)

        def recs(name, fmt):
            o, s = pd[name]; n = struct.calcsize(fmt)
            return [struct.unpack_from(fmt, buf, o + i * n) for i in range(s // n)]
        self.phdr = recs("phdr", "<20sHHHIII"); self.pbag = recs("pbag", "<HH"); self.pgen = recs("pgen", "<HH")
        self.inst = recs("inst", "<20sH"); self.ibag = recs("ibag", "<HH"); self.igen = recs("igen", "<HH")
        self.shdr = recs("shdr", "<20sIIIIIBbHH")
        self._zones_cache = {}

    @staticmethod
    def _amount(oper, raw):
        if oper in RANGES: return (raw & 0xFF, raw >> 8)
        return struct.unpack("<h", struct.pack("<H", raw))[0]

    def _zones(self, hdr, bags, gens, i, terminal):
        """-> (global_gens, [zone_gens...]); zone_gens bir sözlük {oper: değer}."""
        b0, b1 = hdr[i][-1] if len(hdr[i]) == 2 else hdr[i][3], hdr[i + 1][-1] if len(hdr[i + 1]) == 2 else hdr[i + 1][3]
        glob, zones = {}, []
        for b in range(b0, b1):
            g0, g1 = bags[b][0], bags[b + 1][0]; z = {}
            for g in range(g0, g1):
                oper, raw = gens[g]; z[oper] = self._amount(oper, raw)
            if terminal in z: zones.append(z)
            elif b == b0: glob = z
        return glob, zones

    def presets(self):
        return {(h[2], h[1]): h[0].split(b"\0")[0].decode("latin-1") for h in self.phdr[:-1]}   # (banka, program) -> ad

    def regions(self, bank, program):
        """Bir preset'in bütün (instrument bölgesi + preset bölgesi) birleşimleri."""
        key = (bank, program)
        if key in self._zones_cache: return self._zones_cache[key]
        idx = next((i for i, h in enumerate(self.phdr[:-1]) if h[1] == program and h[2] == bank), None)
        if idx is None: idx = next(i for i, h in enumerate(self.phdr[:-1]) if h[1] == program)
        pglob, pzones = self._zones(self.phdr, self.pbag, self.pgen, idx, 41)
        out = []
        for pz in pzones:
            pg = dict(pglob); pg.update(pz)
            iglob, izones = self._zones(self.inst, self.ibag, self.igen, pg[41], 53)
            for iz in izones:
                ig = dict(DEFAULTS); ig.update(iglob); ig.update(iz)
                r = dict(ig)
                for k, v in pg.items():          # preset üreteçleri enstrümanınkine EKLENİR (aralıklar kesişir)
                    if k in (41, 53): continue
                    if k in RANGES:
                        a = r.get(k, (0, 127)); r[k] = (max(a[0], v[0]), min(a[1], v[1]))
                    elif k in (0, 1, 2, 3, 4, 12, 45, 50, 54, 58): continue
                    else: r[k] = r.get(k, DEFAULTS.get(k, 0)) + v
                out.append(r)
        self._zones_cache[key] = out
        return out

    # ------------------------------------------------------------------ çalma
    def render_note(self, bank, program, key, vel, dur, sr=44100):
        """Bir notayı stereo float32 dizi olarak üretir: dur saniye basılı, ardından release kuyruğu."""
        outs = []
        for r in self.regions(bank, program):
            kr, vr = r.get(43, (0, 127)), r.get(44, (0, 127))
            if not (kr[0] <= key <= kr[1] and vr[0] <= vel <= vr[1]): continue
            outs.append(self._render_region(r, key, vel, dur, sr))
        if not outs: return np.zeros((1, 2), np.float32)
        n = max(len(o) for o in outs); y = np.zeros((n, 2), np.float32)
        for o in outs: y[:len(o)] += o
        return y

    def _render_region(self, r, key, vel, dur, sr):
        name, start, end, sl, el, ssr, opitch, pcorr, _link, _stype = self.shdr[r[53]]
        start += r.get(0, 0) + 32768 * r.get(4, 0); end += r.get(1, 0) + 32768 * r.get(12, 0)
        sl += r.get(2, 0) + 32768 * r.get(45, 0); el += r.get(3, 0) + 32768 * r.get(50, 0)
        root = r[58] if r[58] >= 0 else opitch
        cents = (key - root) * r[56] + r[51] * 100 + r[52] + pcorr
        step = 2 ** (cents / 1200) * ssr / sr
        tc = lambda v: 2 ** (v / 1200)
        delay, attack = tc(r[33]), tc(r[34])
        hold = tc(r[35] + (60 - key) * r[39]); decay = tc(r[36] + (60 - key) * r[40])
        sus = 10 ** (-min(max(r[37], 0), 1440) / 200); release = min(tc(r[38]), 6.0)
        loop = r[54] in (1, 3) and el > sl + 8
        tail = release if loop else 0
        n_on = int(dur * sr); n = n_on + int(min(release, 3.0) * sr) + 1
        pos = np.arange(n, dtype=np.float64) * step
        if loop:
            L0, L1 = sl - start, el - start
            over = pos >= L1
            pos[over] = L0 + np.mod(pos[over] - L0, L1 - L0)
        else:
            n_max = int((end - start - 1) / step); n = min(n, max(n_max, 1)); pos = pos[:n]
        i0 = np.floor(pos).astype(np.int64); fr = (pos - i0).astype(np.float32)
        data = self.smpl[start:end].astype(np.float32) / 32768.0
        i1 = np.minimum(i0 + 1, len(data) - 1); i0 = np.minimum(i0, len(data) - 1)
        y = data[i0] * (1 - fr) + data[i1] * fr
        # ses zarfı (doğrusal genlik; decay üstel)
        t = np.arange(len(y)) / sr
        env = np.ones(len(y), np.float32)
        a0, a1, h1 = delay, delay + attack, delay + attack + hold
        env[t < a0] = 0
        m = (t >= a0) & (t < a1); env[m] = (t[m] - a0) / max(attack, 1e-4)
        m = t >= h1; env[m] = sus + (1 - sus) * np.exp(-(t[m] - h1) * 11.05 / max(decay, 1e-3))   # SF2: decay süresi -96 dB.ye iniş süresidir
        off = n_on
        if off < len(y):
            lvl = env[off - 1] if off > 0 else 0.0
            env[off:] = lvl * np.exp(-(t[off:] - t[off]) * 11.05 / max(release, 1e-3))
        y = y * env
        # süzgeç: initialFilterFc + varsayılan hız modülatörü (-2400 sent, düşük hızda daha koyu)
        fc_c = r[8] - 2400 * (1 - vel / 127.0)
        if fc_c < 13400 and len(y) > 64:
            fc = 8.176 * 2 ** (fc_c / 1200); q = 10 ** (max(r[9], 0) / 200)
            Y = np.fft.rfft(y); f = np.fft.rfftfreq(len(y), 1 / sr); w = f / max(fc, 1.0)
            H = 1 / np.sqrt((1 - w ** 2) ** 2 + (w / (0.7071 * q)) ** 2)
            y = np.fft.irfft(Y * H, len(y)).astype(np.float32)
        # düzey: initialAttenuation (FluidSynth gibi 0,4 katsayısı) + hız (içbükey ~ (v/127)^2)
        gain = 10 ** (-(0.4 * r[48]) / 200) * (vel / 127.0) ** 2
        pan = max(-500, min(500, r[17])) / 1000 + 0.5
        lr = np.stack([y * np.cos(pan * np.pi / 2), y * np.sin(pan * np.pi / 2)], 1) * gain
        return lr.astype(np.float32)
